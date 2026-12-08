"""Daily complaint rates and causal rolling spike detection."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from math import fsum, isfinite, sqrt
from statistics import median

from feedbacklens.errors import FeedbackLensError
from feedbacklens.taxonomy import ComplaintStatus

MAX_TREND_DAYS = 3660
ELIGIBLE = {ComplaintStatus.CLASSIFIED, ComplaintStatus.NONE, ComplaintStatus.OUT_OF_TAXONOMY}


class Measure(StrEnum):
    FEEDBACK = "feedback_complaint_share"
    ORDERS = "order_normalized_complaint_frequency"


class Counting(StrEnum):
    ALL = "all"
    DEDUPLICATE = "deduplicate"


class Detector(StrEnum):
    MAD = "median-mad"
    Z = "z-score"


@dataclass(frozen=True)
class TrendFeedback:
    source_row: int
    day: date | None
    product_id: str | None
    dup_group_id: str | None
    status: ComplaintStatus | None
    labels: tuple[str, ...]


@dataclass(frozen=True)
class RatePoint:
    day: date
    complaint_count: int | None
    denominator: int | None
    feedback_count: int
    eligible_count: int
    excluded_count: int
    duplicates_omitted: int
    status: str
    rate: float | None


@dataclass(frozen=True)
class SpikeConfig:
    method: Detector = Detector.Z
    window: int = 28
    min_history: int = 14
    min_volume: int = 30
    min_complaints: int = 3
    threshold: float = 3.0
    min_increase: float = 0.01
    min_coverage: float = 0.8

    def validate(self) -> None:
        if not 2 <= self.min_history <= self.window <= 366:
            raise FeedbackLensError("Use 2 <= min-history <= window <= 366.")
        if min(self.min_volume, self.min_complaints) < 1:
            raise FeedbackLensError("Minimum volume and complaint count must be positive.")
        if not all(isfinite(v) and v > 0 for v in (self.threshold, self.min_increase)):
            raise FeedbackLensError("Threshold and minimum increase must be positive and finite.")
        if not 0 <= self.min_coverage <= 1:
            raise FeedbackLensError("Minimum decision coverage must be between zero and one.")


@dataclass(frozen=True)
class Detection:
    day: date
    baseline: float | None
    score: float | None
    status: str


def utc_day(value: str) -> date:
    try:
        day = date.fromisoformat(value)
        if day.isoformat() == value:
            return day
    except ValueError:
        pass
    raise FeedbackLensError("Use an ISO calendar date in YYYY-MM-DD format.")


def daily_rates(
    records: Iterable[TrendFeedback],
    volumes: Mapping[date, int],
    *,
    labels: Sequence[str],
    start: date,
    end: date,
    measure: Measure,
    counting: Counting,
) -> tuple[dict[str, list[RatePoint]], dict[date, list[TrendFeedback]]]:
    """Aggregate an already selected dataset or product scope over a UTC range."""
    span = (end - start).days + 1
    if not 1 <= span <= MAX_TREND_DAYS + 366:
        raise FeedbackLensError("Daily rate range is out of bounds, including the lookback.")
    observed: Counter[date] = Counter()
    excluded: Counter[date] = Counter()
    skipped: Counter[date] = Counter()
    eligible: dict[date, list[TrendFeedback]] = defaultdict(list)
    seen: set[tuple[date, str | None, str]] = set()
    for row in sorted(records, key=lambda row: row.source_row):
        day = row.day
        if day is None or not start <= day <= end:
            continue
        observed[day] += 1
        if row.status not in ELIGIBLE:
            excluded[day] += 1
            continue
        if counting == Counting.DEDUPLICATE and row.dup_group_id is not None:
            key = day, row.product_id, row.dup_group_id
            if key in seen:
                skipped[day] += 1
                continue
            seen.add(key)
        eligible[day].append(row)

    series: dict[str, list[RatePoint]] = {label: [] for label in labels}
    for offset in range(span):
        day = start + timedelta(days=offset)
        rows = eligible.get(day, [])
        denominator = volumes.get(day) if measure == Measure.ORDERS else len(rows) or None
        if not observed[day]:
            status = "missing_feedback"
        elif not rows:
            status = "no_eligible_feedback"
        elif denominator is None:
            status = "missing_order_volume"
        elif denominator == 0:
            status = "zero_order_volume"
        else:
            status = "ok"
        counts = Counter(label for row in rows for label in row.labels)
        for label, points in series.items():
            count = counts[label] if rows else None
            points.append(
                RatePoint(
                    day,
                    count,
                    denominator,
                    observed[day],
                    len(rows),
                    excluded[day],
                    skipped[day],
                    status,
                    count / denominator if count is not None and denominator else None,
                )
            )
    return series, dict(eligible)


def usable(point: RatePoint, config: SpikeConfig) -> bool:
    return (
        point.rate is not None
        and point.denominator is not None
        and point.denominator >= config.min_volume
        and point.eligible_count > 0
        and _coverage(point) >= config.min_coverage
    )


def _coverage(point: RatePoint) -> float:
    if not point.feedback_count:
        return 0.0
    return (point.feedback_count - point.excluded_count) / point.feedback_count


def detect(points: Sequence[RatePoint], config: SpikeConfig) -> list[Detection]:
    """Compare each day to usable prior calendar days within a rolling window."""
    config.validate()
    if any(left.day >= right.day for left, right in zip(points, points[1:], strict=False)):
        raise FeedbackLensError("Detection requires unique dates in increasing order.")
    previous: list[RatePoint] = []
    results = []
    for point in points:
        previous = [row for row in previous if (point.day - row.day).days <= config.window]
        if point.rate is None:
            results.append(Detection(point.day, None, None, point.status))
        elif _coverage(point) < config.min_coverage:
            results.append(Detection(point.day, None, None, "low_decision_coverage"))
        elif not usable(point, config):
            results.append(Detection(point.day, None, None, "low_volume"))
        elif len(previous) < config.min_history:
            results.append(Detection(point.day, None, None, "insufficient_history"))
        else:
            history = [row.rate for row in previous if row.rate is not None]
            if config.method == Detector.MAD:
                baseline = median(history)
                spread = 1.4826 * median(abs(rate - baseline) for rate in history)
            else:
                baseline = fsum(history) / len(history)
                # Two-pass sample variance avoids subtracting large, nearly equal moments.
                # Rates are floats already, so exact rational arithmetic adds needless cost.
                spread = sqrt(fsum((rate - baseline) ** 2 for rate in history) / (len(history) - 1))
            assert point.denominator is not None
            # A sampling-noise floor prevents constant or zero baselines from dividing by zero.
            noise = sqrt(max(baseline, 1 / point.denominator) / point.denominator)
            score = (point.rate - baseline) / max(spread, noise)
            spike = (
                score >= config.threshold
                and point.rate - baseline >= config.min_increase
                and (point.complaint_count or 0) >= config.min_complaints
            )
            results.append(Detection(point.day, baseline, score, "spike" if spike else "normal"))
        if usable(point, config):
            previous.append(point)
    return results
