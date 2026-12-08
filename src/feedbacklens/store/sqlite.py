"""Local SQLite connection, version checks, and atomic import persistence."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import Connection, Engine, Table, create_engine, inspect, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import SQLAlchemyError

from feedbacklens.complaints import ComplaintModel
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.cleaning import clean_text
from feedbacklens.ingest.schema import ColumnMapping, ImportResult, PreparedImport
from feedbacklens.sentiment import SentimentModel
from feedbacklens.store.schema import (
    alerts,
    complaint_corrections,
    complaint_predictions,
    daily_metrics,
    datasets,
    duplicate_links,
    feedback,
    feedback_topics,
    import_issues,
    metadata,
    order_volumes,
    predictions,
    reports,
    review_scores,
    topic_runs,
    topics,
    trend_runs,
)
from feedbacklens.taxonomy import ComplaintStatus, validate_annotation

SCHEMA_VERSION = 7
MIGRATIONS = {
    2: (predictions,),
    3: (complaint_predictions, complaint_corrections),
    4: (topic_runs, topics, feedback_topics),
    5: (order_volumes, trend_runs, daily_metrics, alerts),
    6: (reports,),
    7: (review_scores,),
}
APPLICATION_ID = 0x464C454E  # FLEN


class View(StrEnum):
    FEEDBACK = "feedback"
    DUPLICATES = "duplicates"
    ISSUES = "issues"
    SENTIMENT = "sentiment"
    COMPLAINTS = "complaints"
    COMPLAINT_CORRECTIONS = "complaint-corrections"


def _engine(path: Path, create: bool) -> Engine:
    uri = path.resolve().as_uri() + ("?mode=rwc" if create else "?mode=ro")

    def connect() -> sqlite3.Connection:
        connection = sqlite3.connect(uri, uri=True)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    return create_engine("sqlite+pysqlite://", creator=connect)


@contextmanager
def _connection(path: Path, write: bool) -> Iterator[Connection]:
    if not write and not path.is_file():
        raise FeedbackLensError("Database file does not exist. Import a file or run 'init'.")
    engine = _engine(path, create=write)
    try:
        with engine.begin() as connection:
            if write:
                # SQLite DDL participates in this explicit transaction.
                connection.exec_driver_sql("BEGIN IMMEDIATE")
            else:
                # sqlite3's legacy transaction mode does not BEGIN for SELECT statements.
                # Explicitly pin one snapshot for multi-query dashboards and inspections.
                connection.exec_driver_sql("BEGIN")
            version = connection.exec_driver_sql("PRAGMA user_version").scalar_one()
            app_id = connection.exec_driver_sql("PRAGMA application_id").scalar_one()
            if version == 0 and app_id == 0 and write:
                objects = connection.exec_driver_sql(
                    "SELECT 1 FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' LIMIT 1"
                ).first()
                if objects:
                    raise FeedbackLensError("Database already contains a different schema.")
                metadata.create_all(connection)
                connection.exec_driver_sql(f"PRAGMA application_id = {APPLICATION_ID}")
                connection.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif app_id != APPLICATION_ID:
                raise FeedbackLensError("File is not an initialized FeedbackLens database.")
            else:
                if not 1 <= version <= SCHEMA_VERSION:
                    raise FeedbackLensError(f"Unsupported FeedbackLens schema version {version}.")
                new_tables = {
                    table.name
                    for revision, tables in MIGRATIONS.items()
                    if revision > version
                    for table in tables
                }
                required = set(metadata.tables) - new_tables
                if not required.issubset(inspect(connection).get_table_names()):
                    raise FeedbackLensError("FeedbackLens database is missing required tables.")
                if write and version < SCHEMA_VERSION:
                    for revision, tables in MIGRATIONS.items():
                        if revision > version:
                            for table in tables:
                                table.create(connection)
                    connection.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
            yield connection
    except SQLAlchemyError:
        raise FeedbackLensError(
            "SQLite operation failed. Check the database path, permissions, and file integrity."
        ) from None
    finally:
        engine.dispose()


def initialize(path: Path) -> None:
    with _connection(path, write=True):
        pass


def persist_import(
    path: Path, name: str, mapping: ColumnMapping, prepared: PreparedImport
) -> ImportResult:
    result = ImportResult(
        dataset_id=uuid4().hex,
        input_count=prepared.input_count,
        imported_count=len(prepared.records),
        rejected_count=len({item.source_row for item in prepared.issues}),
        missing_date_count=sum(item.timestamp is None for item in prepared.records),
        duplicate_group_count=len(
            {item.dup_group_id for item in prepared.records if item.dup_group_id is not None}
        ),
        duplicate_link_count=len(prepared.links),
        issues=prepared.issues,
    )
    counts = result.as_dict()
    counts.pop("issues")
    counts["id"] = counts.pop("dataset_id")
    with _connection(path, write=True) as connection:
        connection.execute(
            datasets.insert().values(
                name=name,
                created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                column_mapping_json=mapping.columns,
                import_metadata_json=prepared.metadata,
                **counts,
            )
        )
        for table, items in (
            (feedback, prepared.records),
            (duplicate_links, prepared.links),
            (import_issues, prepared.issues),
        ):
            # Write in batches to avoid building a second copy of large match sets.
            for start in range(0, len(items), 1_000):
                connection.execute(
                    table.insert(),
                    [
                        {"dataset_id": result.dataset_id, **asdict(item)}
                        for item in items[start : start + 1_000]
                    ],
                )
    return result


def list_datasets(path: Path) -> list[dict[str, Any]]:
    with _connection(path, write=False) as connection:
        rows = connection.execute(
            select(datasets).order_by(datasets.c.created_at, datasets.c.id)
        ).mappings()
        return [dict(row) for row in rows]


def inspect_dataset(
    path: Path, dataset_id: str, view: View = View.FEEDBACK, *, limit: int = 20, offset: int = 0
) -> list[dict[str, Any]]:
    if not 1 <= limit <= 1_000 or offset < 0:
        raise FeedbackLensError("Use a limit of 1â€“1000 and a nonnegative offset.")
    table, order = {
        "feedback": (feedback, [feedback.c.source_row]),
        "duplicates": (
            duplicate_links,
            [duplicate_links.c.source_row, duplicate_links.c.matched_source_row],
        ),
        "issues": (import_issues, [import_issues.c.source_row, import_issues.c.field]),
        "sentiment": (predictions, [predictions.c.source_row, predictions.c.model_version]),
        "complaints": (
            complaint_predictions,
            [complaint_predictions.c.source_row, complaint_predictions.c.model_version],
        ),
        "complaint-corrections": (complaint_corrections, [complaint_corrections.c.id]),
    }[view]
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        if not inspect(connection).has_table(table.name):
            return []
        rows = connection.execute(
            select(table)
            .where(table.c.dataset_id == dataset_id)
            .order_by(*order)
            .limit(limit)
            .offset(offset)
        ).mappings()
        return [dict(row) for row in rows]


def _require_dataset(connection: Connection, dataset_id: str) -> None:
    found = connection.execute(select(datasets.c.id).where(datasets.c.id == dataset_id)).first()
    if found is None:
        raise FeedbackLensError("Dataset ID not found. Use 'datasets' to list IDs.")


def _pending_feedback(
    connection: Connection, dataset_id: str, table: Table, version: str
) -> list[tuple[int, str]]:
    query = select(feedback.c.source_row, feedback.c.text_clean).where(
        feedback.c.dataset_id == dataset_id
    )
    # Read-only access to an older schema is supported; the write phase migrates it.
    if inspect(connection).has_table(table.name):
        query = query.where(
            ~select(table.c.source_row)
            .where(
                table.c.dataset_id == feedback.c.dataset_id,
                table.c.source_row == feedback.c.source_row,
                table.c.model_version == version,
            )
            .exists()
        )
    return [
        (row.source_row, row.text_clean)
        for row in connection.execute(query.order_by(feedback.c.source_row))
    ]


def score_dataset(path: Path, dataset_id: str, model: SentimentModel) -> int:
    """Generate local scores for one dataset and record them atomically."""
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        rows = _pending_feedback(connection, dataset_id, predictions, model.version)
    predict = lru_cache(maxsize=2048)(model.predict)
    created = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    values = [
        {
            "dataset_id": dataset_id,
            "source_row": number,
            "model_version": model.version,
            "created_at": created,
            **asdict(predict(text)),
        }
        for number, text in rows
    ]
    with _connection(path, write=True) as connection:
        _require_dataset(connection, dataset_id)
        statement = insert(predictions).on_conflict_do_nothing()
        inserted = 0
        for start in range(0, len(values), 1000):
            inserted += connection.execute(statement, values[start : start + 1000]).rowcount
    return inserted


def score_complaints(path: Path, dataset_id: str, model: ComplaintModel) -> int:
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        rows = _pending_feedback(connection, dataset_id, complaint_predictions, model.version)
    predict = lru_cache(maxsize=2048)(model.predict)
    created = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    values = [
        {
            "dataset_id": dataset_id,
            "source_row": row,
            "model_version": model.version,
            "created_at": created,
            **asdict(predict(text)),
        }
        for row, text in rows
    ]
    with _connection(path, write=True) as connection:
        _require_dataset(connection, dataset_id)
        statement = insert(complaint_predictions).on_conflict_do_nothing()
        inserted = 0
        for start in range(0, len(values), 1000):
            inserted += connection.execute(statement, values[start : start + 1000]).rowcount
    return inserted


def correct_complaints(
    path: Path,
    dataset_id: str,
    source_row: int,
    status: ComplaintStatus,
    labels: list[str],
    *,
    note: str = "",
) -> int:
    try:
        clean_labels = validate_annotation(status, labels)
    except ValueError as error:
        raise FeedbackLensError(str(error)) from None
    if len(note) > 1000:
        raise FeedbackLensError("Correction note exceeds 1,000 characters.")
    with _connection(path, write=True) as connection:
        _require_dataset(connection, dataset_id)
        if not connection.execute(
            select(feedback.c.source_row).where(
                feedback.c.dataset_id == dataset_id, feedback.c.source_row == source_row
            )
        ).first():
            raise FeedbackLensError("Feedback source row not found.")
        previous = (
            connection.execute(
                select(complaint_corrections)
                .where(
                    complaint_corrections.c.dataset_id == dataset_id,
                    complaint_corrections.c.source_row == source_row,
                )
                .order_by(complaint_corrections.c.id.desc())
                .limit(1)
            )
            .mappings()
            .first()
        )
        prediction = (
            connection.execute(
                select(complaint_predictions)
                .where(
                    complaint_predictions.c.dataset_id == dataset_id,
                    complaint_predictions.c.source_row == source_row,
                )
                .order_by(
                    complaint_predictions.c.created_at.desc(),
                    complaint_predictions.c.model_version.desc(),
                )
                .limit(1)
            )
            .mappings()
            .first()
        )
        old_status = (
            previous["new_status"] if previous else (prediction["status"] if prediction else None)
        )
        old_labels = (
            previous["new_labels"] if previous else (prediction["labels"] if prediction else [])
        )
        result = connection.execute(
            complaint_corrections.insert().values(
                dataset_id=dataset_id,
                source_row=source_row,
                model_version=prediction["model_version"] if prediction else None,
                old_status=old_status,
                old_labels=old_labels,
                new_status=status,
                new_labels=clean_labels,
                note=clean_text(note),
                created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            )
        )
        ids = result.inserted_primary_key
        key = ids[0] if ids is not None else None
        if key is None:
            raise FeedbackLensError("SQLite did not return a correction ID.")
        return int(key)
