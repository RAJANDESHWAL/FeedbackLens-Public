"""Streamlit workspace for sentiment, star ratings, and review topics."""

import json
import os
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from app.streamlit_app import table, topics_page, upload_page
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.schema import ValidationFailure
from feedbacklens.report import get_report, list_reports
from feedbacklens.review_demo import WEEK, import_review_demo
from feedbacklens.review_predictor import load_review_model
from feedbacklens.review_report import KIND, create_review_report
from feedbacklens.sentiment import LABELS
from feedbacklens.store.review_analytics import (
    review_evidence,
    review_summary,
    score_reviews,
    versions,
)
from feedbacklens.store.sqlite import initialize, list_datasets
from feedbacklens.store.topic_runs import list_topic_runs

MODEL_PATH = "artifacts/review-analytics-models-v2/review-models.json"


def product_filter(products):
    choices = [row["product_id"] for row in products if row["product_id"] is not None]
    return st.selectbox("Product", [None, *choices], format_func=lambda key: key or "All products")


def date_filter():
    if st.checkbox("Filter by UTC date"):
        left, right = st.columns(2)
        return left.date_input("Start date"), right.date_input("End date")
    return None, None


def pretty_evidence(rows):
    names = {
        "source_row": "Source row",
        "text_clean": "Review",
        "timestamp": "Submitted (UTC)",
        "product_id": "Product ID",
        "product_name": "Product name",
        "observed_stars": "Observed stars",
        "predicted_stars": "Predicted stars",
        "sentiment": "Predicted sentiment",
        "sentiment_confidence": "Model score",
        "sentiment_rating_agree": "Sentiment agrees with predicted stars",
    }
    return [{names[key]: row[key] for key in names} for row in rows]


def star_average(value):
    return "—" if value is None else f"{value:.2f}/5"


def overview_page(db, dataset, version, products):
    st.header("Review overview")
    product = product_filter(products)
    start, end = date_filter()
    data = review_summary(db, dataset, version, product_id=product, start=start, end=end)
    summary = data["summary"]
    left, middle, right = st.columns(3)
    left.metric("Reviews", summary["reviews"])
    middle.metric(
        "Observed star average",
        star_average(summary["observed_rating_mean"]),
        help=f"{summary['observed_rating_count']} customer ratings",
    )
    right.metric(
        "Predicted star average",
        star_average(summary["predicted_rating_mean"]),
        help=f"{summary['predicted_rating_count']} unrated reviews scored",
    )
    st.caption(
        f"{summary['scored']} scored · {summary['unscored']} unscored · "
        f"{summary['undated']} undated in view"
    )
    st.caption(
        "Predicted stars are estimates for unrated reviews. The two averages use separate groups."
    )
    st.subheader("Sentiment by date")
    daily = data["daily"]
    if daily:
        frame = pd.DataFrame(daily)
        st.bar_chart(
            frame,
            x="date",
            y=[*LABELS, "unscored"],
            x_label="Date (UTC)",
            y_label="Reviews",
            color=["#B44D45", "#69809A", "#137C70", "#B9C2CC"],
        )
        table(
            frame[["date", "reviews", "scored", *LABELS, "unscored", "negative_share"]].to_dict(
                "records"
            )
        )
        st.caption(
            "Negative share is negative predictions divided by scored reviews. "
            "Blank means no scored reviews."
        )
        day = st.selectbox(
            "Inspect a date",
            [None, *frame["date"]],
            format_func=lambda value: value or "Choose a date",
        )
        if day is not None:
            sentiment = st.selectbox(
                "Sentiment for this date",
                [None, *LABELS],
                format_func=lambda value: value or "All reviews",
            )
            selected = date.fromisoformat(day)
            rows = review_evidence(
                db,
                dataset,
                version,
                product_id=product,
                start=selected,
                end=selected,
                sentiment=sentiment,
                limit=20,
            )
            st.caption(
                f"Showing up to 20 of {rows['total']} reviews. Use Reviews to browse all pages."
            )
            table(pretty_evidence(rows["feedback"]))
    else:
        st.info("There are no dated reviews in this view.")
    st.subheader("Review counts by product")
    table(data["products"])


def evidence_page(db, dataset, version, products):
    st.header("Inspect reviews")
    product = product_filter(products)
    start, end = date_filter()
    sentiment = st.selectbox(
        "Sentiment", [None, *LABELS], format_func=lambda value: value or "All reviews"
    )
    disagreement = st.checkbox("Only show when sentiment and predicted stars disagree")
    page = st.number_input("Page", min_value=1, value=1)
    result = review_evidence(
        db,
        dataset,
        version,
        product_id=product,
        start=start,
        end=end,
        sentiment=sentiment,
        disagreements=disagreement,
        offset=(int(page) - 1) * 25,
        limit=25,
    )
    st.caption(f"{result['total']} matching reviews · 25 per page")
    table(pretty_evidence(result["feedback"]))


def reports_page(db, dataset, version, products, default_week):
    st.header("Weekly review reports")
    product = product_filter(products)
    week = st.date_input("Week starting (UTC)", value=default_week)
    runs = {
        row["id"]: row
        for row in list_topic_runs(db, dataset)
        if row["settings"].get("complaint_model_version") is None
    }
    run = st.selectbox(
        "Include topic run",
        [None, *runs],
        format_func=lambda key: f"{runs[key]['method']} · {key[:8]}" if key else "No topics",
    )
    if st.button("Generate weekly report", type="primary"):
        report = create_review_report(db, dataset, week, version, product_id=product, topic_run=run)
        st.session_state["review_report"] = report["id"]
    saved = list_reports(db, dataset, kind=KIND)
    if not saved:
        st.info("Generate a report to save the metrics and supporting review references.")
        return
    ids = {
        row["id"]: f"{row['period_start']} to {row['period_end']} · {row['id'][:8]}"
        for row in saved
    }
    current = st.session_state.get("review_report")
    report_id = st.selectbox(
        "Saved report",
        list(ids),
        index=list(ids).index(current) if current in ids else 0,
        format_func=ids.__getitem__,
    )
    report = get_report(db, report_id)
    st.text(report["report_text"])
    with st.expander("Supporting reviews"):
        table(pretty_evidence(report["metrics_json"]["negative_examples"]))
        for topic in report["metrics_json"]["topics"]:
            st.write(topic["name"])
            table(pretty_evidence(topic["evidence"]))
    left, right = st.columns(2)
    left.download_button(
        "Download report", report["report_text"], "weekly-reviews.md", "text/markdown"
    )
    right.download_button(
        "Download metrics and evidence",
        json.dumps(report["metrics_json"], indent=2),
        "weekly-review-metrics.json",
        "application/json",
    )


def main():
    st.set_page_config(page_title="FeedbackLens Reviews", page_icon="🔎", layout="wide")
    st.title("FeedbackLens")
    st.caption("Review sentiment, star ratings, and recurring topics")
    db = Path(
        st.sidebar.text_input(
            "Local database", os.environ.get("FEEDBACKLENS_DB", "feedbacklens.sqlite3")
        )
    )
    initialize(db)
    section = st.sidebar.radio(
        "Workspace", ["Overview", "Import", "Score", "Reviews", "Topics", "Reports"]
    )
    if section == "Import":
        if st.button("Load scored synthetic demo"):
            scores = import_review_demo(db)
            st.success(f"Imported and scored {scores['scored_count']} synthetic reviews.")
        upload_page(db)
        return
    datasets = {row["id"]: row for row in list_datasets(db)}
    if not datasets:
        st.info("Open Import to add a file or load the scored synthetic demo.")
        return
    dataset = st.sidebar.selectbox(
        "Dataset", list(datasets), format_func=lambda key: f"{datasets[key]['name']} · {key[:8]}"
    )
    model_versions = versions(db, dataset)
    if section == "Score":
        st.header("Score reviews locally")
        model = Path(
            st.text_input(
                "Review model JSON", os.environ.get("FEEDBACKLENS_REVIEW_MODEL", MODEL_PATH)
            )
        )
        if st.button("Score reviews", type="primary"):
            with st.spinner("Scoring reviews locally…"):
                result = score_reviews(db, dataset, load_review_model(model))
            st.session_state["latest_review_version"] = result["model_version"]
            st.success(
                f"Scored {result['scored_count']} new reviews. "
                f"{result['skipped_count']} had no usable text."
            )
        return
    choices = [None, *model_versions]
    preferred = st.session_state.get("latest_review_version")
    if preferred not in model_versions:
        preferred = next(
            (key for key in model_versions if key.startswith("research:")), choices[-1]
        )
    version = st.sidebar.selectbox(
        "Review model",
        choices,
        index=choices.index(preferred),
        format_func=lambda key: (
            f"{model_versions[key]} · {key.split(':')[1][:8]}" if key else "No scores"
        ),
    )
    if version and version.startswith("demo:"):
        st.info("Synthetic demo scores illustrate the workflow.")
    if section == "Topics":
        topics_page(db, dataset, review_mode=True)
        return
    unfiltered = review_summary(db, dataset)
    products = unfiltered["products"]
    if section == "Overview":
        overview_page(db, dataset, version, products)
    elif section == "Reviews":
        evidence_page(db, dataset, version, products)
    else:
        last_day = (
            date.fromisoformat(unfiltered["daily"][-1]["date"])
            if unfiltered["daily"]
            else date.today()
        )
        week = (
            WEEK
            if datasets[dataset]["name"] == "Synthetic review analytics demo"
            else (last_day - timedelta(days=last_day.weekday()))
        )
        reports_page(db, dataset, version, products, week)


if __name__ == "__main__":
    try:
        main()
    except ValidationFailure as error:
        st.error(str(error))
        table([asdict(issue) for issue in error.issues])
    except FeedbackLensError as error:
        st.error(str(error))
    except OSError:
        st.error("Could not access a local file. Check its path and permissions.")
