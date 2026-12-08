"""Immutable weekly reports with SQL metrics and constrained local narration."""

import http.client
import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import func, inspect, select

from feedbacklens.errors import FeedbackLensError
from feedbacklens.store.analytics import aggregate, has_label, records, require_versions
from feedbacklens.store.schema import feedback, feedback_topics, reports, topic_runs, topics
from feedbacklens.store.sqlite import _connection, _require_dataset


def _post(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    # Fixed loopback address, no environment proxy, redirects, or model downloads.
    client = http.client.HTTPConnection("127.0.0.1", 11434, timeout=45)
    try:
        client.request("POST", endpoint, json.dumps(payload), {"Content-Type": "application/json"})
        response = client.getresponse()
        raw = response.read(262145)
        if response.status != 200 or len(raw) > 262144:
            raise ValueError("Ollama returned an unsuccessful or oversized response.")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("Ollama response must be an object.")
        return result
    finally:
        client.close()


def narrate(facts: list[dict[str, Any]], model: str) -> tuple[str, str]:
    """Let a local model order facts and choose verified sentence variants.

    Arbitrary generated prose cannot be checked reliably for factual entailment.
    Every accepted sentence is therefore rendered from a known fact template.
    """
    if not re.fullmatch(r"[A-Za-z0-9_./:-]{1,120}", model) or "cloud" in model.lower():
        return "", "fallback: choose an installed local Ollama model"
    try:
        details = _post("/api/show", {"model": model})
        if details.get("remote_host") or details.get("remote_model"):
            raise ValueError("Remote Ollama models are not supported.")
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["sentences"],
            "properties": {
                "sentences": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 6,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["fact_id", "variant", "evidence"],
                        "properties": {
                            "fact_id": {"type": "string", "enum": [f["id"] for f in facts]},
                            "variant": {"type": "integer", "enum": [0, 1]},
                            "evidence": {"type": "array", "items": {"type": "integer"}},
                        },
                    },
                }
            },
        }
        response = _post(
            "/api/generate",
            {
                "model": model,
                "stream": False,
                "format": schema,
                "options": {"temperature": 0, "num_predict": 1200},
                "prompt": "Select up to six useful facts for a weekly feedback summary. "
                "Return only the JSON schema. Choose variant 0 or 1. Copy each fact's "
                "evidence array exactly. Do not add claims or numbers. Facts: " + json.dumps(facts),
            },
        )
        value = json.loads(response["response"])
        return validate_narration(value, facts), "validated local narration"
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return "", "fallback: Ollama unavailable or its response failed validation"


def validate_narration(value: Any, facts: list[dict[str, Any]]) -> str:
    if not isinstance(value, dict) or set(value) != {"sentences"}:
        raise ValueError("Unexpected narration fields.")
    sentences = value["sentences"]
    if not isinstance(sentences, list) or not 1 <= len(sentences) <= 6:
        raise ValueError("Invalid sentence count.")
    available = {fact["id"]: fact for fact in facts}
    seen = set()
    output = []
    for item in sentences:
        if not isinstance(item, dict) or set(item) != {"fact_id", "variant", "evidence"}:
            raise ValueError("Invalid fact selection.")
        identity = item["fact_id"]
        variant = item["variant"]
        if not isinstance(identity, str) or identity not in available or identity in seen:
            raise ValueError("Unknown or repeated fact.")
        if type(variant) is not int or variant not in (0, 1):
            raise ValueError("Invalid wording variant.")
        fact = available[identity]
        if item["evidence"] != fact["evidence"] or any(
            type(number) is not int for number in item["evidence"]
        ):
            raise ValueError("Invalid evidence reference.")
        seen.add(identity)
        output.append(fact["variants"][variant])
    return "\n\n".join(output)


def _facts(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    summary = metrics["current"]["summary"]
    observed, eligible = summary["observed"], summary["eligible"]
    facts = [
        {
            "id": "coverage",
            "evidence": [],
            "variants": [
                f"The period contains {observed} dated reviews, "
                f"with {eligible} eligible complaint decisions.",
                f"Of {observed} dated reviews, {eligible} have an eligible complaint decision.",
            ],
        }
    ]
    for item in metrics["current"]["categories"]:
        label, count, share = item["label"], item["count"], item["share"]
        if share is None:
            continue
        evidence = [row["source_row"] for row in metrics["evidence"][label]]
        name = label.replace("_", " ")
        references = " Supporting rows: " + ", ".join(map(str, evidence)) + "." if evidence else ""
        facts.append(
            {
                "id": label,
                "evidence": evidence,
                "variants": [
                    f"{name.capitalize()} appears in {count} reviews "
                    f"({share:.1%} of eligible feedback)." + references,
                    f"The feedback complaint share for {name} is {share:.1%}, "
                    f"across {count} reviews." + references,
                ],
            }
        )
    return facts


def render(metrics: dict[str, Any]) -> str:
    current, previous = metrics["current"], metrics["previous"]
    summary = current["summary"]
    lines = [
        "# FeedbackLens weekly report",
        "",
        f"UTC period: {metrics['start']} to {metrics['end']} (inclusive).",
        f"Comparison: {metrics['previous_start']} to {metrics['previous_end']}.",
        f"Product scope: {metrics['product_id'] or 'all products'}. Counting: all records.",
        f"Complaint source: {metrics['complaint_version'] or 'corrections only'}.",
        f"Sentiment source: {metrics['sentiment_version'] or 'not selected'}.",
        "",
        f"Observed reviews: {summary['observed']}. Eligible decisions: {summary['eligible']}.",
        f"Undated reviews excluded from both periods: {metrics['undated_in_scope']}.",
        f"Sentiment predictions available: {summary['sentiment_scored']}.",
        "",
        "## Complaint shares",
        "",
        "| Category | Reviews | Share | Previous share | Change (percentage points) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for now, old in zip(current["categories"], previous["categories"], strict=True):
        rate, prior = now["share"], old["share"]
        change = "unavailable" if rate is None or prior is None else f"{100 * (rate - prior):+.1f}"
        shown = "unavailable" if rate is None else f"{rate:.1%}"
        before = "unavailable" if prior is None else f"{prior:.1%}"
        lines.append(f"| {now['label']} | {now['count']} | {shown} | {before} | {change} |")
    lines += ["", "## Sentiment", ""]
    for item in current["sentiment"]:
        lines.append(f"- {item['sentiment'] or 'unscored'}: {item['count']}")
    if not current["sentiment"]:
        lines.append("No reviews in this period.")
    lines += ["", "## Approved topics", ""]
    if metrics["approved_topics"]:
        lines.append(f"Topic snapshot: {metrics['topic_run_id']}. Counts cover this report period.")
        for topic in metrics["approved_topics"]:
            lines.append(
                f"- {json.dumps(topic['approved_name'], ensure_ascii=False)}: "
                f"{topic['count']} reviews"
            )
    else:
        lines.append("No approved topics with matching reviews in the latest topic run.")
    lines += [
        "",
        "## Supporting feedback",
        "",
        "Examples illustrate categories; the full eligible records support the totals.",
    ]
    for label, examples in metrics["evidence"].items():
        for example in examples:
            # JSON quoting keeps review text visibly separate from report instructions.
            lines.append(
                f"\n{label}, source row {example['source_row']}: "
                + json.dumps(example["text_clean"], ensure_ascii=False)
            )
    lines += [
        "",
        "## Interpretation and suggested next steps",
        "",
        "All operational records count, including duplicates. Latest complaint corrections "
        "override the selected model. Uncertain, unusable, and unscored records are excluded "
        "from complaint denominators. Sentiment uses all scored records independently.",
        "Category shares can sum above 100%. Missing observations are not zero. "
        "Small denominators, incomplete coverage, and classifier errors can distort changes. "
        "This report uses feedback complaint share, not complaints per order.",
        "Suggestion: inspect supporting feedback for categories with rising shares, check "
        "classification errors, and investigate operational records before deciding a cause.",
        "Saved reports are snapshots; create a new report after corrections.",
    ]
    return "\n".join(lines)


def create_report(
    path: Path,
    dataset_id: str,
    start: date,
    *,
    complaint_version: str | None = None,
    sentiment_version: str | None = None,
    product_id: str | None = None,
    ollama_model: str | None = None,
) -> dict[str, Any]:
    if start < date.min + timedelta(days=7) or start > date.max - timedelta(days=6):
        raise FeedbackLensError("Report start is outside the supported date range.")
    end, previous_start, previous_end = (
        start + timedelta(days=6),
        start - timedelta(days=7),
        start - timedelta(days=1),
    )
    with _connection(path, write=True) as connection:
        _require_dataset(connection, dataset_id)
        require_versions(connection, dataset_id, complaint_version, sentiment_version)
        current_rows = records(
            dataset_id, complaint_version, sentiment_version, start, end, product_id
        )
        old_rows = records(
            dataset_id,
            complaint_version,
            sentiment_version,
            previous_start,
            previous_end,
            product_id,
        )
        undated_query = (
            select(func.count())
            .select_from(feedback)
            .where(feedback.c.dataset_id == dataset_id, feedback.c.timestamp.is_(None))
        )
        if product_id is not None:
            undated_query = undated_query.where(feedback.c.product_id == product_id)
        metrics: dict[str, Any] = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "previous_start": previous_start.isoformat(),
            "previous_end": previous_end.isoformat(),
            "complaint_version": complaint_version,
            "sentiment_version": sentiment_version,
            "product_id": product_id,
            "counting": "all",
            "timezone": "UTC",
            "measure": "feedback_complaint_share",
            "undated_in_scope": connection.execute(undated_query).scalar_one(),
            "current": aggregate(connection, current_rows),
            "previous": aggregate(connection, old_rows),
        }
        metrics["evidence"] = {
            item["label"]: [
                dict(row)
                for row in connection.execute(
                    select(
                        current_rows.c.source_row,
                        current_rows.c.text_clean,
                        current_rows.c.product_id,
                    )
                    .where(
                        current_rows.c.status == "classified",
                        has_label(current_rows, item["label"]),
                    )
                    .order_by(current_rows.c.source_row)
                    .limit(3)
                ).mappings()
            ]
            for item in metrics["current"]["categories"]
        }
        latest_topic = connection.execute(
            select(topic_runs.c.id)
            .where(topic_runs.c.dataset_id == dataset_id)
            .order_by(topic_runs.c.created_at.desc(), topic_runs.c.id)
            .limit(1)
        ).scalar_one_or_none()
        metrics["topic_run_id"] = latest_topic
        metrics["approved_topics"] = (
            [
                dict(row)
                for row in connection.execute(
                    select(topics.c.number, topics.c.approved_name, func.count().label("count"))
                    .select_from(
                        topics.join(
                            feedback_topics,
                            (
                                (topics.c.run_id == feedback_topics.c.run_id)
                                & (topics.c.number == feedback_topics.c.topic_number)
                            ),
                        ).join(
                            current_rows, current_rows.c.source_row == feedback_topics.c.source_row
                        )
                    )
                    .where(topics.c.run_id == latest_topic, topics.c.approved_name.is_not(None))
                    .group_by(topics.c.number, topics.c.approved_name)
                    .order_by(topics.c.number)
                ).mappings()
            ]
            if latest_topic
            else []
        )
        facts = _facts(metrics)
        metrics["facts"] = facts
        result: dict[str, Any] = {
            "id": uuid4().hex,
            "dataset_id": dataset_id,
            "created_at": datetime.now(UTC).isoformat(),
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
            "metrics_json": metrics,
            "report_text": render(metrics),
            "narration_status": "disabled",
        }
        connection.execute(reports.insert(), result)
    # Do not hold a database write lock while waiting for optional narration.
    if ollama_model:
        prose, status = narrate(facts, ollama_model)
        result["narration_status"] = status
        if prose:
            result["report_text"] += "\n\n## Validated local summary\n\n" + prose
        with _connection(path, write=True) as connection:
            connection.execute(
                reports.update()
                .where(reports.c.id == result["id"])
                .values(report_text=result["report_text"], narration_status=status)
            )
    return result


def list_reports(path: Path, dataset_id: str, *, kind: str | None = None) -> list[dict[str, Any]]:
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        if not inspect(connection).has_table("reports"):
            return []
        return [
            dict(row)
            for row in connection.execute(
                select(
                    reports.c.id,
                    reports.c.period_start,
                    reports.c.period_end,
                    reports.c.created_at,
                    reports.c.narration_status,
                )
                .where(
                    reports.c.dataset_id == dataset_id,
                    reports.c.metrics_json["kind"].as_string().is_(None)
                    if kind is None
                    else reports.c.metrics_json["kind"].as_string() == kind,
                )
                .order_by(reports.c.created_at.desc())
            ).mappings()
        ]


def get_report(path: Path, report_id: str) -> dict[str, Any]:
    with _connection(path, write=False) as connection:
        if not inspect(connection).has_table("reports"):
            raise FeedbackLensError("No saved reports yet.")
        row = (
            connection.execute(select(reports).where(reports.c.id == report_id)).mappings().first()
        )
        if row is None:
            raise FeedbackLensError("Unknown report ID.")
        return dict(row)
