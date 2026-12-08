"""Deterministic UTC weekly reports for the review analytics workspace."""

from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import Connection, select

from feedbacklens.errors import FeedbackLensError
from feedbacklens.store.review_analytics import records, summarize
from feedbacklens.store.schema import datasets, feedback_topics, reports, topic_runs, topics
from feedbacklens.store.sqlite import _connection

KIND = "review-analytics-v1"


def period_topics(
    conn: Connection,
    dataset: str,
    run: str,
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    stored = conn.execute(
        select(topic_runs.c.settings).where(
            topic_runs.c.id == run,
            topic_runs.c.dataset_id == dataset,
        )
    ).scalar_one_or_none()
    if stored is None or stored.get("complaint_model_version") is not None:
        raise FeedbackLensError("Choose a topic run for all feedback in this dataset.")
    by_row = {row["source_row"]: row for row in rows}
    members: dict[int, list[dict[str, Any]]] = defaultdict(list)
    unclustered = 0
    for source_row, number in conn.execute(
        select(
            feedback_topics.c.source_row,
            feedback_topics.c.topic_number,
        )
        .where(feedback_topics.c.run_id == run)
        .order_by(
            feedback_topics.c.score.desc(),
            feedback_topics.c.source_row,
        )
    ):
        if source_row not in by_row:
            continue
        if number is None:
            unclustered += 1
        else:
            members[number].append(by_row[source_row])
    details = []
    for item in conn.execute(select(topics).where(topics.c.run_id == run)).mappings():
        group = members[item["number"]]
        if group:
            details.append(
                {
                    "number": item["number"],
                    "name": item["approved_name"] or item["suggested_name"],
                    "approved": item["approved_name"] is not None,
                    "reviews": len(group),
                    "evidence": group[:3],
                }
            )
    clustered = sum(len(group) for group in members.values())
    if clustered + unclustered > len(rows):
        raise FeedbackLensError("Topic assignments are inconsistent with this report.")
    return sorted(details, key=lambda row: (-row["reviews"], row["number"])), clustered, unclustered


def render(metrics: dict[str, Any]) -> str:
    this, previous = metrics["current"], metrics["previous"]
    lines = [
        "# Weekly review report",
        "",
        f"Dataset: {metrics['dataset_name']}",
        f"UTC dates: {metrics['start']} through {metrics['end']}",
        f"Product: {metrics['product_id'] or 'All products'}",
        f"Model: {metrics['model_name'] or 'No predictions selected'}",
        "",
        f"Reviews: {this['reviews']} (previous week: {previous['reviews']})",
        f"Scored: {this['scored']} | Unscored: {this['unscored']}",
        f"Negative: {this['negative']} | Neutral: {this['neutral']} | Positive: {this['positive']}",
    ]
    share = this["negative_share"]
    if share is not None:
        lines.append(f"Negative share of scored reviews: {share:.1%}")
        if metrics["negative_share_change"] is not None:
            change = metrics["negative_share_change"] * 100
            lines.append(f"Change versus previous week: {change:+.1f} percentage points")
    else:
        lines.append("Negative share unavailable because no reviews were scored in this period.")
    for label in ("observed", "predicted"):
        mean, count = this[f"{label}_rating_mean"], this[f"{label}_rating_count"]
        mean_text = "unavailable" if mean is None else f"{mean:.2f}/5"
        lines.append(f"{label.capitalize()} star average: {mean_text} ({count} reviews)")
    lines.extend(
        [
            f"Sentiment and predicted stars disagree on {this['disagreements']} unrated reviews.",
            f"Undated reviews outside weekly totals: {metrics['undated_reviews']}",
            "",
        ]
    )
    if metrics["topic_run"]:
        lines.extend(
            [
                "## Topics in this week",
                "",
                f"Clustered: {metrics['clustered']} | Unclustered: {metrics['unclustered']} | "
                f"Outside selected topic run: {metrics['without_topic_assignment']}",
            ]
        )
        for topic in metrics["topics"]:
            refs = ", ".join(str(row["source_row"]) for row in topic["evidence"])
            title = topic["name"] if topic["approved"] else topic["name"] + " (suggested)"
            lines.append(f"- {title}: {topic['reviews']} reviews. Example rows: {refs}.")
    if metrics["negative_examples"]:
        refs = ", ".join(str(row["source_row"]) for row in metrics["negative_examples"])
        lines.extend(["", f"Example rows scored negative: {refs}."])
    return "\n".join(lines).strip() + "\n"


def create_review_report(
    path: Path,
    dataset: str,
    week: date,
    version: str | None,
    *,
    product_id: str | None = None,
    topic_run: str | None = None,
) -> dict[str, Any]:
    try:
        end = week + timedelta(days=6)
        prior_start, prior_end = week - timedelta(days=7), week - timedelta(days=1)
    except OverflowError:
        raise FeedbackLensError("Week is outside the supported date range.") from None
    with _connection(path, write=True) as conn:
        scope = records(conn, dataset, version, product_id, None, None)
        rows, previous = [], []
        for row in scope:
            if row["timestamp"] is None:
                continue
            day = date.fromisoformat(row["timestamp"][:10])
            if week <= day <= end:
                rows.append(row)
            elif prior_start <= day <= prior_end:
                previous.append(row)
        this, last = summarize(rows), summarize(previous)
        shares = this["negative_share"], last["negative_share"]
        topic_details, clustered, unclustered = (
            period_topics(conn, dataset, topic_run, rows) if topic_run else ([], 0, 0)
        )
        negative = sorted(
            (row for row in rows if row["sentiment"] == "negative"),
            key=lambda row: (-row["sentiment_confidence"], row["source_row"]),
        )[:5]
        metrics = {
            "kind": KIND,
            "dataset_name": conn.execute(
                select(datasets.c.name).where(
                    datasets.c.id == dataset,
                )
            ).scalar_one(),
            "start": week.isoformat(),
            "end": end.isoformat(),
            "product_id": product_id,
            "model_version": version,
            "model_name": (
                "Synthetic demo"
                if version and version.startswith("demo:")
                else "Local review models"
                if version
                else None
            ),
            "current": this,
            "previous": last,
            "topic_run": topic_run,
            "negative_share_change": shares[0] - shares[1] if None not in shares else None,
            "undated_reviews": sum(row["timestamp"] is None for row in scope),
            "topics": topic_details,
            "clustered": clustered,
            "unclustered": unclustered,
            "without_topic_assignment": len(rows) - clustered - unclustered,
            "negative_examples": negative,
        }
        result = {
            "id": uuid4().hex,
            "dataset_id": dataset,
            "created_at": datetime.now(UTC).isoformat(),
            "period_start": week.isoformat(),
            "period_end": end.isoformat(),
            "metrics_json": metrics,
            "report_text": render(metrics),
            "narration_status": "deterministic",
        }
        conn.execute(reports.insert(), result)
    return result
