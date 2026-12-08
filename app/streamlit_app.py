"""Local dashboard. All analysis and persistence live in feedbacklens core."""

import json
import os
from dataclasses import asdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

from feedbacklens.complaints import KeywordModel, load_complaint_model
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.pipeline import import_file
from feedbacklens.ingest.readers import read_table
from feedbacklens.ingest.schema import ColumnMapping, ImportConfig, ValidationFailure
from feedbacklens.report import create_report, get_report, list_reports
from feedbacklens.sentiment import load_model
from feedbacklens.store.analytics import model_versions, overview, review_page
from feedbacklens.store.sqlite import (
    View,
    correct_complaints,
    initialize,
    inspect_dataset,
    list_datasets,
    score_complaints,
    score_dataset,
)
from feedbacklens.store.topic_runs import (
    approve_topic,
    inspect_topic_run,
    list_topic_runs,
    run_topics,
)
from feedbacklens.store.trend_runs import (
    TrendRequest,
    create_trend_run,
    import_order_volumes,
    inspect_trend_run,
    list_trend_runs,
)
from feedbacklens.taxonomy import COMPLAINT_LABELS, ComplaintStatus
from feedbacklens.topics import TopicMethod
from feedbacklens.trends import Counting, Detector, Measure, SpikeConfig

ROOT = Path(__file__).resolve().parents[1]


def table(rows):
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No matching records yet.")


def upload_page(db):
    st.header("Import feedback")
    st.write(
        "Bring in a CSV, XLSX worksheet, or flat JSON array. Map the columns before importing."
    )
    st.caption(
        "Text is cleaned and email/phone patterns are masked. Masking is imperfect. "
        "Original uploads are temporarily staged locally and removed after processing."
    )
    if st.button("Import synthetic sample", key="sample"):
        result = import_file(
            ROOT / "data/samples/feedback.csv",
            db,
            ColumnMapping(
                {
                    "text": "Review",
                    "timestamp": "Submitted",
                    "product_id": "SKU",
                }
            ),
            name="Synthetic sample",
        )
        st.success(f"Imported {result.imported_count} synthetic reviews.")
        st.json(result.as_dict())
    uploaded = st.file_uploader("Feedback file", type=["csv", "xlsx", "json"])
    if uploaded is None:
        return
    sheet = st.text_input("Excel sheet name (blank uses the first)")
    with TemporaryDirectory(prefix="feedbacklens-upload-") as temp:
        path = Path(temp) / ("upload" + Path(uploaded.name).suffix.lower())
        path.write_bytes(uploaded.getvalue())
        source = read_table(path, ImportConfig(sheet=sheet or None))
        st.caption(
            f"{len(source.rows):,} source rows. Map text; dates are optional for basic import."
        )
        mapping = {}
        with st.form("import_mapping"):
            name = st.text_input("Dataset name", value="Feedback import")
            for field in ("text", "timestamp", "product_id", "product_name", "rating", "source"):
                selected = st.selectbox(
                    field.replace("_", " ").capitalize(),
                    [None, *source.headers],
                    format_func=lambda x: x or "Not mapped",
                    key="map_" + field,
                )
                if selected:
                    mapping[field] = selected
            timezone = st.text_input("Timezone for dates without offsets", value="UTC")
            date_format = st.text_input(
                "Explicit date format (blank uses ISO)", placeholder="%d/%m/%Y"
            )
            invalid = st.selectbox("Invalid rows", ["reject", "skip"])
            duplicates = st.selectbox("Duplicate identification", ["near", "exact"])
            st.caption("Ratings must use the 1–5 scale. Duplicates are marked and retained.")
            submitted = st.form_submit_button("Validate and import", type="primary")
        if submitted:
            result = import_file(
                path,
                db,
                ColumnMapping(mapping),
                name=name,
                config=ImportConfig(
                    sheet=sheet or None,
                    timezone=timezone,
                    date_format=date_format or None,
                    on_invalid=invalid,
                    duplicate_mode=duplicates,
                ),
            )
            st.success(
                f"Imported {result.imported_count} reviews; rejected {result.rejected_count}."
            )
            st.json(result.as_dict())


def analysis_page(db, dataset):
    st.header("Run local analysis")
    st.write(
        "Choose saved model artifacts on this computer. Models are loaded only when you run them."
    )
    with st.form("sentiment_model"):
        sentiment_path = st.text_input("Sentiment artifact", "artifacts/sentiment/sentiment.json")
        if st.form_submit_button("Run sentiment"):
            with st.spinner("Scoring sentiment locally…"):
                count = score_dataset(db, dataset, load_model(Path(sentiment_path)))
            st.success(
                f"Saved {count} new sentiment predictions. Existing predictions were reused."
            )
    with st.form("complaint_model"):
        mode = st.selectbox("Complaint method", ["Saved model", "Keyword baseline (demo)"])
        complaint_path = st.text_input(
            "Complaint artifact", "artifacts/complaints-cleaning-v2/complaints.json"
        )
        st.caption(
            "The saved classifier uses limited AI-labelled training data. Review its decisions, "
            "especially rare categories. The keyword baseline is a demonstration, "
            "not a trained model."
        )
        if st.form_submit_button("Run complaints"):
            with st.spinner("Scoring complaints locally…"):
                model = (
                    KeywordModel()
                    if mode.startswith("Keyword")
                    else load_complaint_model(Path(complaint_path))
                )
                count = score_complaints(db, dataset, model)
            st.success(f"Saved {count} new complaint predictions. Model: {model.version}")


def overview_page(db, dataset, complaint, sentiment):
    st.header("Feedback overview")
    product = st.text_input("Product ID (blank includes all)", key="overview_product") or None
    use_dates = st.checkbox("Filter by UTC dates")
    start = st.date_input("From", key="overview_start") if use_dates else None
    end = st.date_input("Through", key="overview_end") if use_dates else None
    result = overview(db, dataset, complaint, sentiment, start=start, end=end, product_id=product)
    summary = result["summary"]
    for column, title, field in zip(
        st.columns(4),
        ("Reviews", "Eligible decisions", "Sentiment scored", "Undated in view"),
        ("observed", "eligible", "sentiment_scored", "undated"),
        strict=True,
    ):
        column.metric(title, summary[field])
    st.caption(
        "All operational records count. Latest complaint corrections take precedence. "
        "Uncertain, unusable, and unscored reviews are excluded from complaint shares. "
        "Multi-label shares can total more than 100%."
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Complaint categories")
        st.bar_chart(pd.DataFrame(result["categories"]), x="label", y="count", color="#137C70")
        table(result["categories"])
    with right:
        st.subheader("Sentiment over time" if sentiment else "Feedback volume (sentiment unscored)")
        daily = pd.DataFrame(result["sentiment_daily"])
        if not daily.empty:
            daily["sentiment"] = daily["sentiment"].fillna("unscored")
            pivot = daily.pivot(index="day", columns="sentiment", values="count").fillna(0)
            # Fill absent classes on observed days, but preserve missing observation days as gaps.
            pivot.index = pd.to_datetime(pivot.index, format="%Y-%m-%d", errors="coerce")
            if pivot.index.isna().any():
                st.warning(
                    "Some dates are outside the chart's supported range; totals retain them."
                )
                pivot = pivot.loc[pivot.index.notna()]
            if not pivot.empty:
                if (pivot.index.max().date() - pivot.index.min().date()).days > 3660:
                    st.info("Choose a date range of at most 3,660 days to draw the daily chart.")
                else:
                    pivot = pivot.reindex(pd.date_range(pivot.index.min(), pivot.index.max()))
                    st.line_chart(pivot)
        else:
            st.info("Dated feedback is needed for a trend chart.")
        table(result["sentiment"])
    st.subheader("Categories by product")
    table(result["products"])
    with st.expander("Decision coverage"):
        table(result["statuses"])


def reviews_page(db, dataset, complaint, sentiment):
    st.header("Review evidence and correct labels")
    label = st.selectbox(
        "Category filter", [None, *COMPLAINT_LABELS], format_func=lambda x: x or "All"
    )
    status = st.selectbox(
        "Decision filter",
        [None, "unscored", *list(ComplaintStatus)],
        format_func=lambda x: x or "All",
    )
    text = st.text_input("Search cleaned text")
    product = st.text_input("Product ID (blank includes all)", key="review_product") or None
    page = st.number_input("Page", min_value=1, value=1, step=1, key="reviews_page")
    rows = review_page(
        db,
        dataset,
        complaint,
        sentiment,
        label=label,
        status=status,
        text=text,
        product_id=product,
        offset=(page - 1) * 50,
    )
    table(rows)
    if rows:
        chosen = st.selectbox("Source row to correct", [row["source_row"] for row in rows])
        row = next(row for row in rows if row["source_row"] == chosen)
        st.text(row["text_clean"])
        with st.form("correction"):
            decision = st.selectbox("Reviewed decision", list(ComplaintStatus))
            labels = st.multiselect("Complaint labels (classified only)", COMPLAINT_LABELS)
            note = st.text_input("Reason (optional)")
            st.caption(
                "Choose none only for no complaint. Use out_of_taxonomy for unsupported complaints."
            )
            if st.form_submit_button("Save correction"):
                selected = ["none"] if decision == ComplaintStatus.NONE else labels
                correct_complaints(db, dataset, chosen, decision, selected, note=note)
                st.success("Correction saved. Refresh the view; existing reports stay unchanged.")
    with st.expander("Import issues and correction history"):
        table(inspect_dataset(db, dataset, View.ISSUES, limit=100))
        table(inspect_dataset(db, dataset, View.COMPLAINT_CORRECTIONS, limit=100))


def topics_page(db, dataset, complaint=None, *, review_mode=False):
    st.header("Discover and approve topics")
    with st.form("topics"):
        method = st.selectbox("Topic method", list(TopicMethod))
        clusters = st.number_input("KMeans clusters", min_value=2, max_value=50, value=8)
        minimum = st.number_input("Minimum BERTopic cluster size", min_value=3, value=5)
        checkpoint = st.text_input("Local MiniLM checkpoint", "artifacts/pretrained/topic-minilm")
        complaints_only = False
        if not review_mode:
            complaints_only = st.checkbox(
                "Use classified complaints from selected model and corrections",
                value=complaint is not None,
                disabled=complaint is None,
            )
        st.caption(
            "Up to 5,000 eligible reviews. All sentiment groups are included by default. "
            "BERTopic requires the topics extra and a downloaded local checkpoint."
        )
        if st.form_submit_button("Discover topics"):
            with st.spinner("Discovering topics locally…"):
                result = run_topics(
                    db,
                    dataset,
                    method,
                    clusters=int(clusters),
                    min_cluster_size=int(minimum),
                    checkpoint=Path(checkpoint),
                    complaint_model_version=complaint if complaints_only else None,
                )
            st.success(result["summary"]["note"] or "Topic run saved.")
    runs = list_topic_runs(db, dataset)
    if review_mode:
        runs = [row for row in runs if row["settings"].get("complaint_model_version") is None]
    if not runs:
        st.info("No saved topic runs.")
        return
    labels = {
        row["id"]: f"{row['method']} · {row['summary']['topics']} topics · {row['id'][:8]}"
        for row in runs
    }
    run = st.selectbox("Topic run", list(labels), format_func=labels.__getitem__)
    detail = inspect_topic_run(db, run)
    st.json(detail["run"]["summary"])
    for topic in detail["topics"]:
        name = topic["approved_name"] or topic["suggested_name"]
        with st.expander(f"{name} · {topic['row_count']} reviews"):
            st.caption(
                "Approved" if topic["approved_name"] else "Suggested name — awaiting approval"
            )
            st.write(", ".join(topic["keywords"]))
            table(topic["examples"])
            approved = st.text_input(
                "Topic name", value=name, key=f"topic_name_{run}_{topic['number']}"
            )
            if st.button("Approve name", key=f"approve_{run}_{topic['number']}"):
                approve_topic(db, run, topic["number"], approved)
                st.success("Topic name approved.")
            topic_page = st.number_input(
                "Evidence page", min_value=1, value=1, key=f"tp_{run}_{topic['number']}"
            )
            table(
                inspect_topic_run(db, run, topic=topic["number"], offset=(topic_page - 1) * 20)[
                    "feedback"
                ]
            )
    with st.expander("Unclustered feedback"):
        table(inspect_topic_run(db, run, unclustered=True)["feedback"])


def trends_page(db, dataset, complaint):
    st.header("Trends and spike alerts")
    st.caption("Alerts are prompts to investigate; they do not establish a cause.")
    orders = st.file_uploader("Optional daily order volumes (CSV)", type=["csv"], key="orders")
    if orders and st.button("Import order volumes"):
        with TemporaryDirectory(prefix="feedbacklens-orders-") as temp:
            path = Path(temp) / "orders.csv"
            path.write_bytes(orders.getvalue())
            st.json(import_order_volumes(db, dataset, path))
    with st.form("trends"):
        measure = st.selectbox("Rate measure", list(Measure))
        counting = st.selectbox("Counting policy", list(Counting))
        product = st.text_input("Product ID (blank includes all)", key="trend_product") or None
        method = st.selectbox("Spike detector", list(Detector))
        st.caption(
            "Default safeguards: 28-day window, 14 usable historical days, denominator ≥30, "
            "and at least 80% decision coverage. Missing days stay missing. "
            "No model selected means corrections only."
        )
        if st.form_submit_button("Compute trends", type="primary"):
            result = create_trend_run(
                db,
                dataset,
                TrendRequest(
                    model_version=complaint,
                    measure=measure,
                    counting=counting,
                    product_id=product,
                    spike=SpikeConfig(method=method),
                ),
            )
            st.success(f"Saved snapshot with {result['summary']['alert_count']} alerts.")
    runs = list_trend_runs(db, dataset)
    if not runs:
        st.info("No trend snapshots yet. Dated feedback is required.")
        return
    run = st.selectbox("Trend snapshot", [row["id"] for row in runs])
    category = st.selectbox("Chart category", COMPLAINT_LABELS)
    page = st.number_input("Trend page (365 days)", min_value=1, value=1)
    result = inspect_trend_run(
        db, run, show_alerts=False, label=category, limit=365, offset=(page - 1) * 365
    )
    with st.expander("Snapshot scope and settings"):
        st.json(result["run"])
    if result["metrics"]:
        frame = pd.DataFrame(result["metrics"])
        st.line_chart(frame, x="day", y=["rate", "baseline"])
        table(result["metrics"])
    alert_page = st.number_input("Alert page", min_value=1, value=1)
    found = inspect_trend_run(
        db,
        run,
        show_alerts=True,
        label=None,
        limit=20,
        offset=(alert_page - 1) * 20,
        include_evidence=True,
    )["alerts"]
    if not found:
        st.info(
            "No alerts on this page. Low coverage or insufficient history can suppress detection."
        )
    for alert in found:
        with st.expander(f"{alert['label']} · {alert['start_date']} to {alert['end_date']}"):
            st.write(f"Peak {alert['peak_rate']:.4f}; baseline {alert['baseline']:.4f}.")
            table(alert["affected_products"])
            table(alert["evidence"])


def reports_page(db, dataset, complaint, sentiment):
    st.header("Weekly reports")
    st.write(
        "A saved seven-day report includes SQL totals, prior-week comparison, "
        "and supporting reviews."
    )
    with st.form("report"):
        start = st.date_input("Week starting (UTC)", value=date.today())
        product = st.text_input("Product ID (blank includes all)", key="report_product") or None
        use_ollama = st.checkbox("Use optional local Ollama narration")
        model = st.text_input(
            "Installed local Ollama model", placeholder="Model name from ollama list"
        )
        st.caption(
            "Optional narration sends only computed facts and row references to 127.0.0.1:11434. "
            "It selects verified wording; arbitrary generated claims are rejected. "
            "No model is downloaded. Reports remain useful if Ollama is unavailable."
        )
        if st.form_submit_button("Generate weekly report", type="primary"):
            if use_ollama and not model.strip():
                raise FeedbackLensError(
                    "Enter an installed local Ollama model or disable narration."
                )
            with st.spinner("Building report…"):
                result = create_report(
                    db,
                    dataset,
                    start,
                    complaint_version=complaint,
                    sentiment_version=sentiment,
                    product_id=product,
                    ollama_model=model if use_ollama else None,
                )
            st.success("Report saved. " + result["narration_status"])
    saved = list_reports(db, dataset)
    if not saved:
        st.info("No saved reports yet.")
        return
    selected = st.selectbox(
        "Saved report",
        [row["id"] for row in saved],
        format_func=lambda identity: next(
            f"{r['period_start']} · {r['created_at']}" for r in saved if r["id"] == identity
        ),
    )
    report = get_report(db, selected)
    st.caption(report["narration_status"])
    # Plain text prevents feedback snippets from becoming active links/images in Markdown.
    st.text(report["report_text"])
    st.download_button(
        "Download report",
        report["report_text"],
        file_name=f"feedbacklens-{selected}.txt",
        mime="text/plain",
    )
    st.download_button(
        "Download metrics and evidence",
        json.dumps(report, indent=2),
        file_name=f"feedbacklens-{selected}.json",
        mime="application/json",
    )


def main():
    st.set_page_config(page_title="FeedbackLens", page_icon="🔎", layout="wide")
    st.title("FeedbackLens")
    st.caption("Understand complaints. Follow changes. Inspect the evidence.")
    st.sidebar.title("Your workspace")
    db = Path(
        st.sidebar.text_input(
            "Local database", os.environ.get("FEEDBACKLENS_DB", "feedbacklens.sqlite3")
        )
    )
    st.sidebar.caption(
        "Local processing. No automatic feedback uploads. Use this app on a trusted local computer."
    )
    initialize(db)
    section = st.sidebar.radio(
        "Workspace", ["Overview", "Import", "Analysis", "Reviews", "Topics", "Trends", "Reports"]
    )
    if section == "Import":
        upload_page(db)
        return
    datasets = list_datasets(db)
    if not datasets:
        st.info("Start with Import to add your feedback or try the synthetic sample.")
        return
    names = {row["id"]: row["name"] for row in datasets}
    dataset = st.sidebar.selectbox(
        "Dataset", list(names), format_func=lambda key: f"{names[key]} · {key[:8]}"
    )
    versions = model_versions(db, dataset)
    complaint = st.sidebar.selectbox(
        "Complaint decisions",
        [None, *versions["complaints"]],
        index=len(versions["complaints"]),
        format_func=lambda x: x or "Corrections only",
    )
    sentiment = st.sidebar.selectbox(
        "Sentiment version",
        [None, *versions["sentiment"]],
        index=len(versions["sentiment"]),
        format_func=lambda x: x or "None selected",
    )
    if section == "Overview":
        overview_page(db, dataset, complaint, sentiment)
    elif section == "Analysis":
        analysis_page(db, dataset)
    elif section == "Reviews":
        reviews_page(db, dataset, complaint, sentiment)
    elif section == "Topics":
        topics_page(db, dataset, complaint)
    elif section == "Trends":
        trends_page(db, dataset, complaint)
    elif section == "Reports":
        reports_page(db, dataset, complaint, sentiment)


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
