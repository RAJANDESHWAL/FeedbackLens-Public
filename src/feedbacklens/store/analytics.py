"""SQL aggregates and filtered evidence shared by the dashboard and reports."""

from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Select, and_, case, func, select
from sqlalchemy.sql.selectable import Subquery

from feedbacklens.errors import FeedbackLensError
from feedbacklens.store.schema import complaint_corrections as corrections
from feedbacklens.store.schema import complaint_predictions as complaints
from feedbacklens.store.schema import feedback, predictions
from feedbacklens.store.sqlite import _connection, _require_dataset
from feedbacklens.taxonomy import COMPLAINT_LABELS

ELIGIBLE = ("classified", "none", "out_of_taxonomy")


def require_versions(
    connection: Connection,
    dataset_id: str,
    complaint_version: str | None,
    sentiment_version: str | None,
) -> None:
    for table, version in ((complaints, complaint_version), (predictions, sentiment_version)):
        if (
            version is not None
            and connection.execute(
                select(table.c.source_row)
                .where(table.c.dataset_id == dataset_id, table.c.model_version == version)
                .limit(1)
            ).first()
            is None
        ):
            raise FeedbackLensError("Selected model version has no predictions for this dataset.")


def model_versions(path: Path, dataset_id: str) -> dict[str, list[str]]:
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        return {
            name: list(
                connection.execute(
                    select(table.c.model_version)
                    .where(table.c.dataset_id == dataset_id)
                    .group_by(table.c.model_version)
                    .order_by(func.max(table.c.created_at), table.c.model_version)
                ).scalars()
            )
            for name, table in (("complaints", complaints), ("sentiment", predictions))
        }


def records(
    dataset_id: str,
    complaint_version: str | None,
    sentiment_version: str | None,
    start: date | None = None,
    end: date | None = None,
    product_id: str | None = None,
) -> Subquery:
    """One row per feedback record, with latest correction taking precedence."""
    if start and end and start > end:
        raise FeedbackLensError("Start date must not follow end date.")
    latest = (
        select(func.max(corrections.c.id))
        .where(corrections.c.dataset_id == dataset_id)
        .group_by(corrections.c.source_row)
    )
    joined = (
        feedback.outerjoin(
            corrections,
            and_(
                corrections.c.dataset_id == feedback.c.dataset_id,
                corrections.c.source_row == feedback.c.source_row,
                corrections.c.id.in_(latest),
            ),
        )
        .outerjoin(
            complaints,
            and_(
                complaints.c.dataset_id == feedback.c.dataset_id,
                complaints.c.source_row == feedback.c.source_row,
                complaints.c.model_version == complaint_version,
            ),
        )
        .outerjoin(
            predictions,
            and_(
                predictions.c.dataset_id == feedback.c.dataset_id,
                predictions.c.source_row == feedback.c.source_row,
                predictions.c.model_version == sentiment_version,
            ),
        )
    )
    query = (
        select(
            feedback,
            func.substr(feedback.c.timestamp, 1, 10).label("day"),
            func.coalesce(corrections.c.new_status, complaints.c.status, "unscored").label(
                "status"
            ),
            func.coalesce(corrections.c.new_labels, complaints.c.labels, "[]").label("labels"),
            predictions.c.sentiment,
            predictions.c.sentiment_conf,
        )
        .select_from(joined)
        .where(feedback.c.dataset_id == dataset_id)
    )
    if start:
        query = query.where(func.substr(feedback.c.timestamp, 1, 10) >= start.isoformat())
    if end:
        query = query.where(func.substr(feedback.c.timestamp, 1, 10) <= end.isoformat())
    if product_id is not None:
        query = query.where(feedback.c.product_id == product_id)
    return query.subquery()


def has_label(rows: Subquery, label: str) -> Any:
    values = func.json_each(rows.c.labels).table_valued("value")
    return select(1).select_from(values).where(values.c.value == label).correlate(rows).exists()


def _rows(connection: Connection, query: Select[Any]) -> list[dict[str, Any]]:
    return [dict(row) for row in connection.execute(query).mappings()]


def aggregate(connection: Connection, rows: Subquery) -> dict[str, Any]:
    eligible = rows.c.status.in_(ELIGIBLE)
    denominator = func.count(case((eligible, 1)))
    category_columns = []
    for label in COMPLAINT_LABELS:
        count = func.count(case((eligible & has_label(rows, label), 1)))
        category_columns.extend(
            [
                count.label(label + "_count"),
                (count * 1.0 / func.nullif(denominator, 0)).label(label + "_share"),
            ]
        )
    combined = dict(
        connection.execute(
            select(
                func.count().label("observed"),
                denominator.label("eligible"),
                func.count(case((rows.c.day.is_(None), 1))).label("undated"),
                func.count(rows.c.sentiment).label("sentiment_scored"),
                *category_columns,
            ).select_from(rows)
        )
        .mappings()
        .one()
    )
    summary = {
        key: combined[key] for key in ("observed", "eligible", "undated", "sentiment_scored")
    }
    categories = [
        {
            "label": label,
            "count": combined[label + "_count"],
            "share": combined[label + "_share"],
        }
        for label in COMPLAINT_LABELS
    ]
    # Compute every category in the same grouped scan rather than repeating
    # correction/prediction joins once per label and product table.
    by_product = _rows(
        connection,
        select(
            rows.c.product_id,
            denominator.label("eligible"),
            *category_columns,
        )
        .group_by(rows.c.product_id)
        .order_by(rows.c.product_id),
    )
    products = [
        {
            "label": label,
            "product_id": row["product_id"],
            "count": row[label + "_count"],
            "eligible": row["eligible"],
            "share": row[label + "_share"],
        }
        for label in COMPLAINT_LABELS
        for row in by_product
    ]
    return {
        "summary": summary,
        "categories": categories,
        "products": products,
        "statuses": _rows(
            connection, select(rows.c.status, func.count().label("count")).group_by(rows.c.status)
        ),
        "sentiment": _rows(
            connection,
            select(rows.c.sentiment, func.count().label("count")).group_by(rows.c.sentiment),
        ),
        "sentiment_daily": _rows(
            connection,
            select(rows.c.day, rows.c.sentiment, func.count().label("count"))
            .where(rows.c.day.is_not(None))
            .group_by(rows.c.day, rows.c.sentiment)
            .order_by(rows.c.day, rows.c.sentiment),
        ),
    }


def overview(
    path: Path,
    dataset_id: str,
    complaint_version: str | None = None,
    sentiment_version: str | None = None,
    *,
    start: date | None = None,
    end: date | None = None,
    product_id: str | None = None,
) -> dict[str, Any]:
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        require_versions(connection, dataset_id, complaint_version, sentiment_version)
        return aggregate(
            connection,
            records(dataset_id, complaint_version, sentiment_version, start, end, product_id),
        )


def review_page(
    path: Path,
    dataset_id: str,
    complaint_version: str | None = None,
    sentiment_version: str | None = None,
    *,
    label: str | None = None,
    status: str | None = None,
    text: str = "",
    product_id: str | None = None,
    start: date | None = None,
    end: date | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    if not 1 <= limit <= 1000 or offset < 0:
        raise FeedbackLensError("Use a limit of 1 to 1,000 and a nonnegative offset.")
    if label is not None and label not in COMPLAINT_LABELS:
        raise FeedbackLensError("Unknown complaint label.")
    rows = records(dataset_id, complaint_version, sentiment_version, start, end, product_id)
    query = select(rows)
    if label:
        query = query.where(rows.c.status == "classified", has_label(rows, label))
    if status:
        query = query.where(rows.c.status == status)
    if text:
        query = query.where(rows.c.text_clean.contains(text, autoescape=True))
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        require_versions(connection, dataset_id, complaint_version, sentiment_version)
        return _rows(connection, query.order_by(rows.c.source_row).offset(offset).limit(limit))
