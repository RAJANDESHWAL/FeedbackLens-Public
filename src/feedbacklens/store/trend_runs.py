"""Import independent daily order volume and persist trend snapshots."""

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import Connection, and_, func, inspect, select

from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.readers import read_table
from feedbacklens.ingest.schema import ImportConfig
from feedbacklens.store.schema import (
    alerts,
    complaint_corrections,
    complaint_predictions,
    daily_metrics,
    feedback,
    order_volumes,
    trend_runs,
)
from feedbacklens.store.sqlite import _connection, _require_dataset
from feedbacklens.taxonomy import COMPLAINT_LABELS, ComplaintStatus
from feedbacklens.trends import (
    MAX_TREND_DAYS,
    Counting,
    Detection,
    Measure,
    RatePoint,
    SpikeConfig,
    TrendFeedback,
    daily_rates,
    detect,
    utc_day,
)


@dataclass(frozen=True)
class TrendRequest:
    model_version: str | None
    measure: Measure = Measure.FEEDBACK
    counting: Counting = Counting.ALL
    product_id: str | None = None
    label: str | None = None
    start: date | None = None
    end: date | None = None
    spike: SpikeConfig = SpikeConfig()


def import_order_volumes(path: Path, dataset_id: str, source: Path) -> dict[str, int]:
    if source.suffix.lower() != ".csv":
        raise FeedbackLensError("Order volumes require a UTF-8 CSV file.")
    table = read_table(source, ImportConfig())
    headers = set(table.headers)
    if not {"date", "order_count"} <= headers <= {"date", "order_count", "product_id"}:
        raise FeedbackLensError("Use CSV headers date and order_count, with optional product_id.")
    entries: dict[tuple[str, str], int] = {}
    for number, row in table.rows:
        product = row.get("product_id", "").strip()
        count = row["order_count"].strip()
        try:
            day = utc_day(row["date"].strip()).isoformat()
        except FeedbackLensError as error:
            raise FeedbackLensError(f"Order volume CSV record {number}: {error}") from None
        if not re.fullmatch(r"[0-9]{1,19}", count) or int(count) > 2**63 - 1:
            raise FeedbackLensError(f"Order volume CSV record {number}: invalid order_count.")
        if len(product) > 500:
            raise FeedbackLensError(f"Order volume CSV record {number}: product_id is too long.")
        key = day, product
        value = int(count)
        if entries.setdefault(key, value) != value:
            raise FeedbackLensError(f"Order volume CSV record {number}: conflicting daily count.")
    with _connection(path, write=True) as connection:
        _require_dataset(connection, dataset_id)
        existing = {
            (day, product): count
            for day, product, count in connection.execute(
                select(
                    order_volumes.c.day, order_volumes.c.product_scope, order_volumes.c.order_count
                ).where(order_volumes.c.dataset_id == dataset_id)
            ).tuples()
        }
        if any(key in existing and existing[key] != count for key, count in entries.items()):
            raise FeedbackLensError("A supplied count conflicts with stored order volume.")
        rows = [
            {"dataset_id": dataset_id, "day": day, "product_scope": product, "order_count": count}
            for (day, product), count in entries.items()
            if (day, product) not in existing
        ]
        if rows:
            connection.execute(order_volumes.insert(), rows)
    return {
        "csv_rows": len(table.rows),
        "inserted": len(rows),
        "identical_rows_ignored": len(table.rows) - len(rows),
    }


def _decisions(
    connection: Connection, dataset_id: str, request: TrendRequest
) -> list[TrendFeedback]:
    correction = complaint_corrections
    latest = (
        select(func.max(correction.c.id).label("id"))
        .where(correction.c.dataset_id == dataset_id)
        .group_by(correction.c.source_row)
    )
    prediction = complaint_predictions
    if (
        request.model_version is not None
        and connection.execute(
            select(prediction.c.source_row)
            .where(
                prediction.c.dataset_id == dataset_id,
                prediction.c.model_version == request.model_version,
            )
            .limit(1)
        ).first()
        is None
    ):
        raise FeedbackLensError("No complaint predictions match this dataset and model version.")
    joined = feedback.outerjoin(
        correction,
        and_(
            feedback.c.dataset_id == correction.c.dataset_id,
            feedback.c.source_row == correction.c.source_row,
            correction.c.id.in_(latest),
        ),
    ).outerjoin(
        prediction,
        and_(
            feedback.c.dataset_id == prediction.c.dataset_id,
            feedback.c.source_row == prediction.c.source_row,
            prediction.c.model_version == request.model_version,
        ),
    )
    query = (
        select(
            feedback.c.source_row,
            feedback.c.timestamp,
            feedback.c.product_id,
            feedback.c.dup_group_id,
            func.coalesce(correction.c.new_status, prediction.c.status).label("status"),
            correction.c.new_labels,
            prediction.c.labels,
        )
        .select_from(joined)
        .where(feedback.c.dataset_id == dataset_id)
    )
    if request.product_id is not None:
        query = query.where(feedback.c.product_id == request.product_id)
    return [
        TrendFeedback(
            row.source_row,
            utc_day(row.timestamp[:10]) if row.timestamp else None,
            row.product_id,
            row.dup_group_id,
            ComplaintStatus(row.status) if row.status else None,
            tuple(row.new_labels if row.new_labels is not None else row.labels or ()),
        )
        for row in connection.execute(query)
    ]


def _spike_events(
    points: list[RatePoint], detections: list[Detection]
) -> Iterator[list[tuple[RatePoint, Detection]]]:
    event: list[tuple[RatePoint, Detection]] = []
    for point, detection in zip(points, detections, strict=True):
        if detection.status == "spike":
            event.append((point, detection))
        elif event:
            yield event
            event = []
    if event:
        yield event


def _alert_values(
    run_id: str,
    label: str,
    event: list[tuple[RatePoint, Detection]],
    reviews: dict[date, list[TrendFeedback]],
) -> dict[str, Any]:
    peak, peak_detection = max(event, key=lambda item: item[0].rate or 0.0)
    baseline = peak_detection.baseline
    assert peak.rate is not None and baseline is not None
    evidence = [row for point, _ in event for row in reviews[point.day] if label in row.labels]
    products = Counter(row.product_id for row in evidence if row.product_id is not None)
    return {
        "run_id": run_id,
        "label": label,
        "start_date": event[0][0].day.isoformat(),
        "end_date": event[-1][0].day.isoformat(),
        "peak_date": peak.day.isoformat(),
        "baseline": baseline,
        "peak_rate": peak.rate,
        "absolute_increase": peak.rate - baseline,
        "relative_increase": (peak.rate - baseline) / baseline if baseline else None,
        "affected_products": [
            {"product_id": product, "complaint_count": count}
            for product, count in sorted(products.items(), key=lambda item: (-item[1], item[0]))
        ],
        "unknown_product_complaints": sum(row.product_id is None for row in evidence),
        "evidence_source_rows": [row.source_row for row in evidence[:20]],
        "status": "open",
    }


def create_trend_run(path: Path, dataset_id: str, request: TrendRequest) -> dict[str, Any]:
    if request.label is not None and request.label not in COMPLAINT_LABELS:
        raise FeedbackLensError("Choose one of the nine complaint categories.")
    if request.product_id is not None and not request.product_id.strip():
        raise FeedbackLensError("Product scope requires a nonempty product ID.")
    request.spike.validate()
    with _connection(path, write=True) as connection:
        _require_dataset(connection, dataset_id)
        reviews = _decisions(connection, dataset_id, request)
        dated = [row.day for row in reviews if row.day is not None]
        if not dated:
            raise FeedbackLensError("No dated feedback is available for this scope.")
        volumes: dict[date, int] = {}
        if request.measure == Measure.ORDERS:
            volumes = {
                utc_day(day): count
                for day, count in connection.execute(
                    select(order_volumes.c.day, order_volumes.c.order_count).where(
                        order_volumes.c.dataset_id == dataset_id,
                        order_volumes.c.product_scope == (request.product_id or ""),
                    )
                ).tuples()
            }
        dates = [*dated, *volumes]
        start, end = request.start or min(dates), request.end or max(dates)
        lookback = max(date.min.toordinal(), start.toordinal() - request.spike.window)
        baseline_start = date.fromordinal(lookback)
        if not 0 <= (end - start).days < MAX_TREND_DAYS:
            raise FeedbackLensError("Choose an ordered date range of at most 3,660 days.")
        labels = (request.label,) if request.label else COMPLAINT_LABELS
        series, eligible = daily_rates(
            reviews,
            volumes,
            labels=labels,
            start=baseline_start,
            end=end,
            measure=request.measure,
            counting=request.counting,
        )
        run_id = uuid4().hex
        rows: list[dict[str, Any]] = []
        found: list[dict[str, Any]] = []
        for label, points in series.items():
            detections = detect(points, request.spike)
            visible = [
                (point, flag)
                for point, flag in zip(points, detections, strict=True)
                if point.day >= start
            ]
            for point, flag in visible:
                rows.append(
                    {
                        "run_id": run_id,
                        "label": label,
                        **asdict(point),
                        "day": point.day.isoformat(),
                        "baseline": flag.baseline,
                        "score": flag.score,
                        "detection_status": flag.status,
                    }
                )
            points_out = [point for point, _ in visible]
            flags_out = [flag for _, flag in visible]
            found.extend(
                _alert_values(run_id, label, event, eligible)
                for event in _spike_events(points_out, flags_out)
            )
        settings = {
            **asdict(request),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "baseline_start": baseline_start.isoformat(),
            "timezone": "UTC",
            "decision_source": "corrections_only"
            if request.model_version is None
            else "model_with_latest_corrections",
        }
        summary = {
            "metric_rows": len(rows),
            "alert_count": len(found),
            "missing_date_count": len(reviews) - len(dated),
            "observed_feedback_count": sum(start <= day <= end for day in dated),
            "eligible_feedback_count": sum(
                len(rows) for day, rows in eligible.items() if start <= day <= end
            ),
        }
        run = {
            "id": run_id,
            "dataset_id": dataset_id,
            "created_at": datetime.now(UTC).isoformat(),
            "settings": settings,
            "summary": summary,
        }
        connection.execute(trend_runs.insert(), run)
        for offset in range(0, len(rows), 1000):
            connection.execute(daily_metrics.insert(), rows[offset : offset + 1000])
        if found:
            connection.execute(alerts.insert(), found)
    return run


def list_trend_runs(path: Path, dataset_id: str) -> list[dict[str, Any]]:
    with _connection(path, write=False) as connection:
        _require_dataset(connection, dataset_id)
        if not inspect(connection).has_table(trend_runs.name):
            return []
        return [
            dict(row)
            for row in connection.execute(
                select(trend_runs)
                .where(trend_runs.c.dataset_id == dataset_id)
                .order_by(trend_runs.c.created_at.desc(), trend_runs.c.id)
            ).mappings()
        ]


def inspect_trend_run(
    path: Path,
    run_id: str,
    *,
    show_alerts: bool,
    label: str | None,
    limit: int,
    offset: int,
    include_evidence: bool = False,
) -> dict[str, Any]:
    if not 1 <= limit <= 1000 or offset < 0:
        raise FeedbackLensError("Choose a limit of 1 to 1,000 and a nonnegative offset.")
    if label is not None and label not in COMPLAINT_LABELS:
        raise FeedbackLensError("Choose one of the nine complaint categories.")
    if include_evidence and limit > 50:
        raise FeedbackLensError("Request at most 50 alerts per page with evidence.")
    with _connection(path, write=False) as connection:
        if not inspect(connection).has_table(trend_runs.name):
            raise FeedbackLensError("This database has no trend runs yet.")
        run = (
            connection.execute(select(trend_runs).where(trend_runs.c.id == run_id))
            .mappings()
            .one_or_none()
        )
        if run is None:
            raise FeedbackLensError("Unknown trend run ID.")
        table = alerts if show_alerts else daily_metrics
        day = alerts.c.start_date if show_alerts else daily_metrics.c.day
        query = select(table).where(table.c.run_id == run_id)
        if label is not None:
            query = query.where(table.c.label == label)
        entries = [
            dict(row)
            for row in connection.execute(
                query.order_by(day, table.c.label).limit(limit).offset(offset)
            ).mappings()
        ]
        if show_alerts and include_evidence:
            ids = sorted(
                {source_row for item in entries for source_row in item["evidence_source_rows"]}
            )
            examples: dict[int, dict[str, Any]] = {}
            for i in range(0, len(ids), 500):
                records = connection.execute(
                    select(
                        feedback.c.source_row,
                        feedback.c.timestamp,
                        feedback.c.product_id,
                        feedback.c.text_clean,
                    ).where(
                        feedback.c.dataset_id == run["dataset_id"],
                        feedback.c.source_row.in_(ids[i : i + 500]),
                    )
                ).mappings()
                examples.update((row["source_row"], dict(row)) for row in records)
            for item in entries:
                item["evidence"] = [
                    examples[row] for row in item["evidence_source_rows"] if row in examples
                ]
        return {
            "run": dict(run),
            ("alerts" if show_alerts else "metrics"): entries,
        }
