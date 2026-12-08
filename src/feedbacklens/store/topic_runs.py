"""Persist topic runs and retrieve their supporting feedback."""

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import select

from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.cleaning import clean_text
from feedbacklens.store.schema import (
    complaint_corrections,
    complaint_predictions,
    feedback,
    feedback_topics,
    topic_runs,
    topics,
)
from feedbacklens.store.sqlite import _connection, _require_dataset
from feedbacklens.topics import TopicMethod, discover


def run_topics(
    path: Path,
    dataset_id: str,
    method: TopicMethod,
    *,
    clusters: int,
    min_cluster_size: int,
    checkpoint: Path | None,
    complaint_model_version: str | None,
) -> dict[str, Any]:
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        query = select(feedback.c.source_row, feedback.c.text_clean).where(
            feedback.c.dataset_id == dataset_id
        )
        if complaint_model_version is not None:
            predicted = select(complaint_predictions.c.source_row).where(
                complaint_predictions.c.dataset_id == dataset_id,
                complaint_predictions.c.model_version == complaint_model_version,
                complaint_predictions.c.status == "classified",
            )
            if not connection.execute(
                select(complaint_predictions.c.source_row)
                .where(
                    complaint_predictions.c.dataset_id == dataset_id,
                    complaint_predictions.c.model_version == complaint_model_version,
                )
                .limit(1)
            ).first():
                raise FeedbackLensError("No complaint predictions match this model version.")
            correction = (
                select(complaint_corrections.c.new_status)
                .where(
                    complaint_corrections.c.dataset_id == dataset_id,
                    complaint_corrections.c.source_row == feedback.c.source_row,
                )
                .order_by(complaint_corrections.c.id.desc())
                .limit(1)
                .scalar_subquery()
            )
            query = query.where(
                (correction == "classified")
                | (correction.is_(None) & feedback.c.source_row.in_(predicted))
            )
        selected = connection.execute(query.order_by(feedback.c.source_row).limit(5001)).all()
    if len(selected) > 5000:
        raise FeedbackLensError("Topic runs support at most 5,000 eligible rows. Import a subset.")
    rows = [(item.source_row, item.text_clean) for item in selected]
    result = discover(
        rows, method, clusters=clusters, min_cluster_size=min_cluster_size, checkpoint=checkpoint
    )
    run_id = uuid4().hex
    settings = {
        "seed": 42,
        "clusters": clusters,
        "min_cluster_size": min_cluster_size,
        "complaint_model_version": complaint_model_version,
        "checkpoint": checkpoint.name if method == TopicMethod.BERTOPIC and checkpoint else None,
    }
    summary = {
        "eligible_rows": len(rows),
        "distinct_usable_texts": result.distinct_texts,
        "topics": len(result.topics),
        "seconds": round(result.seconds, 3),
        "unclustered_rows": sum(number is None for number, _ in result.assignments.values()),
        "note": result.note,
    }
    values = dict(
        id=run_id,
        dataset_id=dataset_id,
        method=method.value,
        created_at=datetime.now(UTC).isoformat(),
        settings=settings,
        summary=summary,
    )
    with _connection(path, write=True) as connection:
        connection.execute(topic_runs.insert(), values)
        if result.topics:
            connection.execute(
                topics.insert(),
                [
                    dict(
                        run_id=run_id,
                        number=t.number,
                        suggested_name=t.suggested_name,
                        keywords=t.keywords,
                        representative_rows=t.representative_rows,
                        coherence=t.coherence,
                    )
                    for t in result.topics
                ],
            )
        if result.assignments:
            connection.execute(
                feedback_topics.insert(),
                [
                    dict(
                        run_id=run_id,
                        dataset_id=dataset_id,
                        source_row=row,
                        topic_number=number,
                        score=score,
                    )
                    for row, (number, score) in result.assignments.items()
                ],
            )
    return values


def _topic_schema_ready(connection: Any) -> bool:
    return bool(connection.exec_driver_sql("PRAGMA user_version").scalar_one() >= 4)


def list_topic_runs(path: Path, dataset_id: str) -> list[dict[str, Any]]:
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        if not _topic_schema_ready(connection):
            return []
        return [
            dict(item)
            for item in connection.execute(
                select(topic_runs)
                .where(topic_runs.c.dataset_id == dataset_id)
                .order_by(topic_runs.c.created_at.desc())
            ).mappings()
        ]


def inspect_topic_run(
    path: Path,
    run_id: str,
    *,
    topic: int | None = None,
    unclustered: bool = False,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    with _connection(path, write=False) as connection:
        if not _topic_schema_ready(connection):
            raise FeedbackLensError("This database has no topic runs yet.")
        run = (
            connection.execute(select(topic_runs).where(topic_runs.c.id == run_id))
            .mappings()
            .one_or_none()
        )
        if run is None:
            raise FeedbackLensError("Unknown topic run ID.")
        stored = (
            connection.execute(
                select(topics).where(topics.c.run_id == run_id).order_by(topics.c.number)
            )
            .mappings()
            .all()
        )
        if topic is not None and topic not in {item["number"] for item in stored}:
            raise FeedbackLensError("Unknown topic number for this run.")
        counts = Counter(
            connection.execute(
                select(feedback_topics.c.topic_number).where(feedback_topics.c.run_id == run_id)
            ).scalars()
        )
        examples = {row for item in stored for row in item["representative_rows"]}
        evidence_fields = (
            feedback.c.source_row,
            feedback.c.text_clean,
            feedback.c.rating,
            feedback.c.timestamp,
            feedback.c.product_id,
        )
        evidence = (
            {
                item["source_row"]: dict(item)
                for item in connection.execute(
                    select(*evidence_fields).where(
                        feedback.c.dataset_id == run["dataset_id"],
                        feedback.c.source_row.in_(examples),
                    )
                ).mappings()
            }
            if examples
            else {}
        )
        details = [
            {
                **item,
                "row_count": counts[item["number"]],
                "examples": [evidence[row] for row in item["representative_rows"]],
            }
            for item in stored
            if topic is None or item["number"] == topic
        ]
        result: dict[str, Any] = {"run": dict(run), "topics": details}
        if unclustered or topic is not None:
            field = feedback_topics.c.topic_number
            condition = field.is_(None) if unclustered else field == topic
            query = (
                select(*evidence_fields, feedback_topics.c.score)
                .select_from(
                    feedback_topics.join(
                        feedback,
                        (
                            (feedback.c.dataset_id == feedback_topics.c.dataset_id)
                            & (feedback.c.source_row == feedback_topics.c.source_row)
                        ),
                    )
                )
                .where(feedback_topics.c.run_id == run_id, condition)
                .order_by(feedback_topics.c.score.desc(), feedback_topics.c.source_row)
                .limit(limit)
                .offset(offset)
            )
            result["feedback"] = [dict(item) for item in connection.execute(query).mappings()]
        return result


def approve_topic(path: Path, run_id: str, topic: int, name: str) -> str:
    name = clean_text(name)
    if not name or len(name) > 120:
        raise FeedbackLensError("Topic name must contain 1 to 120 characters.")
    with _connection(path, write=True) as connection:
        result = connection.execute(
            topics.update()
            .where(topics.c.run_id == run_id, topics.c.number == topic)
            .values(approved_name=name, approved_at=datetime.now(UTC).isoformat())
        )
        if not result.rowcount:
            raise FeedbackLensError("Unknown topic for this run.")
    return name
