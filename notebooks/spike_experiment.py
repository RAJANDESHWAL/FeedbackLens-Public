"""Synthetic comparison and CLI demo for Part 5 complaint rate alerts."""

import argparse
import csv
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.ensemble import IsolationForest

from feedbacklens.trends import Detector, RatePoint, SpikeConfig, detect, usable

START = date(2026, 1, 1)
CALIBRATION = 28
LENGTH = 95
VOLUME_CONTROL = frozenset(range(42, 46))
LOW_VOLUME = frozenset(range(59, 62))
MISSING = frozenset({36, 53})
DEFAULT = SpikeConfig()


@dataclass(frozen=True)
class Trial:
    kind: str
    multiplier: int
    duration: int
    points: list[RatePoint]
    changed_days: frozenset[int]


def series(seed, multiplier, duration, kind):
    rng = np.random.default_rng(seed)
    start = int(rng.integers(66, 77))
    changed = frozenset(range(start, start + duration)) if duration else frozenset()
    base = 0.0 if kind.startswith("zero") else 0.05
    points = []
    for i in range(LENGTH):
        day = START + timedelta(days=i)
        if i in MISSING:
            points.append(RatePoint(day, None, None, 0, 0, 0, 0, "missing_feedback", None))
            continue
        volume = int(rng.integers(140, 221))
        rate = base
        if i in changed:
            rate = 0.05 if base == 0 else base * multiplier
        if i in VOLUME_CONTROL:
            # Keep the underlying rate exactly unchanged even as volume quadruples.
            volume = 720
            count = round(volume * base)
        elif i in LOW_VOLUME:
            volume, count = 10, 6
        else:
            count = int(rng.binomial(volume, rate))
        points.append(RatePoint(day, count, volume, volume, volume, 0, 0, "ok", count / volume))
    return Trial(kind, multiplier, duration, points, changed)


def trials(seed):
    cases = [
        (multiplier, days, "rate_increase")
        for multiplier, days in product((2, 3, 5), (1, 3, 7))
        for _ in range(5)
    ]
    cases += [(1, 0, "stable")] * 10
    cases += [(2, 3, "zero_baseline_increase")] * 6
    cases += [(1, 0, "zero_baseline_stable")] * 6
    return [series(seed + i, *case) for i, case in enumerate(cases)]


def forest_flags(points, config):
    """Fit only on the initial calibration days and require an upward rate change."""
    history = [[point.rate] for point in points[:CALIBRATION] if usable(point, config)]
    baseline = median(rate for (rate,) in history)
    model = IsolationForest(
        n_estimators=64,
        contamination=0.05,
        random_state=42,
        n_jobs=1,
    ).fit(history)
    # Replacing missing rates here is for scoring the array only. Such days cannot flag.
    decisions = model.decision_function(
        [[point.rate if point.rate is not None else baseline] for point in points[CALIBRATION:]]
    )
    return {
        i
        for i, (point, score) in enumerate(
            zip(points[CALIBRATION:], decisions, strict=True), CALIBRATION
        )
        if usable(point, config)
        and point.rate - baseline >= config.min_increase
        and point.complaint_count >= config.min_complaints
        and score < 0
    }


def intervals(days):
    runs = []
    for day in sorted(days):
        if runs and day == runs[-1][-1] + 1:
            runs[-1].append(day)
        else:
            runs.append([day])
    return runs


def ratio(num, denom):
    return num / denom if denom else 0.0


def evaluate(trial_set, method):
    start = time.perf_counter()
    counts, delays = Counter(), []
    by_kind, by_injection = {}, {}
    for trial in trial_set:
        if method == "isolation-forest":
            flags = forest_flags(trial.points, DEFAULT)
        else:
            config = replace(DEFAULT, method=Detector(method))
            flags = {
                i
                for i, day in enumerate(detect(trial.points, config))
                if i >= CALIBRATION and day.status == "spike"
            }
        hits = flags & trial.changed_days
        predicted = intervals(flags)
        expected_increase = bool(trial.changed_days)
        counts["expected_events"] += expected_increase
        counts["predicted_events"] += len(predicted)
        counts["matched_events"] += bool(hits)
        counts["positive_days"] += len(trial.changed_days)
        counts["flagged_days"] += len(flags)
        counts["matched_days"] += len(hits)
        counts["volume_only_false_alert_days"] += len(flags & VOLUME_CONTROL)
        counts["low_volume_false_alert_days"] += len(flags & LOW_VOLUME)
        counts["missing_day_false_alerts"] += len(flags & MISSING)
        if hits:
            delays.append(min(hits) - min(trial.changed_days))
        scenario_result = {
            "series": 1,
            "expected_events": int(expected_increase),
            "detected_events": int(bool(hits)),
            "false_alert_events": len(predicted) - bool(hits),
        }
        by_kind.setdefault(trial.kind, Counter()).update(scenario_result)
        if trial.kind == "rate_increase":
            case = f"{trial.multiplier}x_{trial.duration}d"
            by_injection.setdefault(case, Counter()).update(scenario_result)
    precision = ratio(counts["matched_events"], counts["predicted_events"])
    recall = ratio(counts["matched_events"], counts["expected_events"])
    return {
        **counts,
        "volume_only_control_days": len(trial_set) * len(VOLUME_CONTROL),
        "low_volume_control_days": len(trial_set) * len(LOW_VOLUME),
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": ratio(2 * precision * recall, precision + recall),
        "day_precision": ratio(counts["matched_days"], counts["flagged_days"]),
        "day_recall": ratio(counts["matched_days"], counts["positive_days"]),
        "median_detection_delay_days_on_hits": median(delays) if delays else None,
        "by_scenario": by_kind,
        "by_magnitude_and_duration": by_injection,
        "seconds": time.perf_counter() - start,
    }


def benchmark(path):
    if path.exists():
        raise FileExistsError(f"{path} exists. Choose a new output file.")
    methods = ("median-mad", "z-score", "isolation-forest")
    development = {name: evaluate(trials(5000), name) for name in methods}
    selected = max(methods, key=lambda name: development[name]["event_f1"])
    report = {
        "provenance": "synthetic binomial complaint counts with known injected rate changes",
        "calibration_days": CALIBRATION,
        "days_per_series": LENGTH,
        "development_seed_start": 5000,
        "test_seed_start": 8000,
        "series_per_partition": len(trials(5000)),
        "rolling_config": asdict(DEFAULT),
        "isolation_forest": {"n_estimators": 64, "contamination": 0.05, "seed": 42},
        "sklearn_version": version("scikit-learn"),
        "development_selected_method": selected,
        "development": development,
        "test": {name: evaluate(trials(8000), name) for name in methods},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
    print(f"Synthetic report saved to {path}. Development selected {selected}.")


def demo(out):
    """Write separate labeled-by-keyword feedback and order-volume CSVs."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "trend-feedback.csv").open("x", encoding="utf-8", newline="") as handle:
        sink = csv.writer(handle)
        sink.writerow(("Review", "Submitted", "SKU"))
        for i in range(40):
            day = START + timedelta(days=i)
            size = 40 if 29 <= i <= 30 else 20
            for sku in ("A", "B"):
                complaints = size // 20
                if sku == "A" and 33 <= i <= 35:
                    complaints = 9
                sink.writerows(("arrived late", day, sku) for _ in range(complaints))
                sink.writerows(("works great", day, sku) for _ in range(size - complaints))
    with (out / "trend-orders.csv").open("x", encoding="utf-8", newline="") as handle:
        sink = csv.writer(handle)
        sink.writerow(("date", "product_id", "order_count"))
        for i in range(40):
            per_product = 200 if 29 <= i <= 30 else 100
            day = START + timedelta(days=i)
            sink.writerows(
                ((day, "", 2 * per_product), (day, "A", per_product), (day, "B", per_product))
            )
    print(f"Synthetic demo files saved to {out}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--out", type=Path)
    outputs.add_argument("--demo-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.demo_dir:
            demo(args.demo_dir)
        else:
            benchmark(args.out)
    except OSError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
