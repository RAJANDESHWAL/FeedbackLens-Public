"""Persist revised review predictions and summarize the evidence for trends."""

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, FromClause, func, inspect, select
from sqlalchemy.dialects.sqlite import insert

from feedbacklens.errors import FeedbackLensError
from feedbacklens.review_predictor import ReviewModel
from feedbacklens.sentiment import LABELS
from feedbacklens.store.schema import feedback, review_scores
from feedbacklens.store.sqlite import _connection, _pending_feedback, _require_dataset


def score_reviews(path: Path, dataset_id: str, model: ReviewModel) -> dict[str, Any]:
    with _connection(path, write=False) as conn:
        _require_dataset(conn, dataset_id)
        pending = _pending_feedback(conn, dataset_id, review_scores, model.version)
        rated = set(
            conn.execute(
                select(feedback.c.source_row).where(
                    feedback.c.dataset_id == dataset_id,
                    feedback.c.rating.is_not(None),
                )
            ).scalars()
        )
    predict = lru_cache(maxsize=2048)(model.predict)
    rows = []
    skipped = 0
    for number, text in pending:
        try:
            prediction = predict(text, with_rating=number not in rated)
        except ValueError:
            skipped += 1
            continue
        rows.append(
            {
                "dataset_id": dataset_id,
                "source_row": number,
                "model_version": model.version,
                "model_name": model.name,
                **asdict(prediction),
            }
        )
    inserted = 0
    with _connection(path, write=True) as conn:
        _require_dataset(conn, dataset_id)
        for start in range(0, len(rows), 1000):
            inserted += conn.execute(
                insert(review_scores).on_conflict_do_nothing(),
                rows[start : start + 1000],
            ).rowcount
    return {
        "dataset_id": dataset_id,
        "model_version": model.version,
        "model_name": model.name,
        "scored_count": inserted,
        "skipped_count": skipped,
    }


def versions(path: Path, dataset_id: str) -> dict[str, str]:
    with _connection(path, write=False) as conn:
        _require_dataset(conn, dataset_id)
        if not inspect(conn).has_table(review_scores.name):
            return {}
        return dict(
            conn.execute(
                select(review_scores.c.model_version, review_scores.c.model_name)
                .where(review_scores.c.dataset_id == dataset_id)
                .distinct()
                .order_by(review_scores.c.model_version)
            )
            .tuples()
            .all()
        )


def records(
    conn: Connection,
    dataset_id: str,
    version: str | None,
    product_id: str | None,
    start: date | None,
    end: date | None,
) -> list[dict[str, Any]]:
    _require_dataset(conn, dataset_id)
    if start is not None and end is not None and start > end:
        raise FeedbackLensError("Start date must be on or before end date.")
    source: FromClause = feedback
    if version is not None:
        if (
            not inspect(conn).has_table(review_scores.name)
            or not conn.execute(
                select(review_scores.c.model_version)
                .where(
                    review_scores.c.dataset_id == dataset_id,
                    review_scores.c.model_version == version,
                )
                .limit(1)
            ).first()
        ):
            raise FeedbackLensError("This dataset has no scores from the selected review model.")
        source = feedback.outerjoin(
            review_scores,
            (feedback.c.dataset_id == review_scores.c.dataset_id)
            & (feedback.c.source_row == review_scores.c.source_row)
            & (review_scores.c.model_version == version),
        )
    evidence = [
        feedback.c[column]
        for column in (
            "source_row",
            "text_clean",
            "timestamp",
            "product_id",
            "product_name",
            "rating",
        )
    ]
    keys = ("sentiment", "sentiment_confidence", "predicted_stars", "sentiment_rating_agree")
    query = select(*evidence, *(review_scores.c[key] for key in keys if version is not None))
    query = query.select_from(source).where(feedback.c.dataset_id == dataset_id)
    if product_id is not None:
        query = query.where(feedback.c.product_id == product_id)
    if start is not None:
        query = query.where(feedback.c.timestamp >= start.isoformat())
    if end is not None:
        query = query.where(func.substr(feedback.c.timestamp, 1, 10) <= end.isoformat())
    rows = []
    for item in conn.execute(query.order_by(feedback.c.source_row)).mappings():
        row = dict(item)
        if version is None:
            row.update(dict.fromkeys(keys))
        if row["sentiment_rating_agree"] is not None:
            row["sentiment_rating_agree"] = bool(row["sentiment_rating_agree"])
        row["observed_stars"] = row.pop("rating")
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row["sentiment"] for row in rows)
    sentiments = {label: counts[label] for label in LABELS}
    scored = sum(sentiments.values())
    observed = [row["observed_stars"] for row in rows if row["observed_stars"] is not None]
    predicted = [row["predicted_stars"] for row in rows if row["predicted_stars"] is not None]
    return {
        "reviews": len(rows),
        "scored": scored,
        "unscored": len(rows) - scored,
        **sentiments,
        "negative_share": sentiments["negative"] / scored if scored else None,
        "observed_rating_count": len(observed),
        "predicted_rating_count": len(predicted),
        "observed_rating_mean": sum(observed) / len(observed) if observed else None,
        "predicted_rating_mean": sum(predicted) / len(predicted) if predicted else None,
        "disagreements": sum(row["sentiment_rating_agree"] is False for row in rows),
        "undated": sum(row["timestamp"] is None for row in rows),
    }


def review_summary(
    path: Path,
    dataset_id: str,
    version: str | None = None,
    *,
    product_id: str | None = None,
    start: date | None = None,
    end: date | None = None,
) -> dict[str, Any]:
    with _connection(path, write=False) as conn:
        rows = records(conn, dataset_id, version, product_id, start, end)
    daily, products = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["timestamp"]:
            daily[row["timestamp"][:10]].append(row)
        products[row["product_id"]].append(row)
    return {
        "summary": summarize(rows),
        "daily": [{"date": day, **summarize(items)} for day, items in sorted(daily.items())],
        "products": [
            {"product_id": product, **summarize(items)}
            for product, items in sorted(products.items(), key=lambda pair: pair[0] or "")
        ],
    }


def review_evidence(
    path: Path,
    dataset_id: str,
    version: str | None = None,
    *,
    product_id: str | None = None,
    start: date | None = None,
    end: date | None = None,
    sentiment: str | None = None,
    disagreements: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    with _connection(path, write=False) as conn:
        rows = records(conn, dataset_id, version, product_id, start, end)
    selected = [
        row
        for row in rows
        if (sentiment is None or row["sentiment"] == sentiment)
        and (not disagreements or row["sentiment_rating_agree"] is False)
    ]
    return {"total": len(selected), "feedback": selected[offset : offset + limit]}
