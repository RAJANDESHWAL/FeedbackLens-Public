import csv
import json
import socket
import sqlite3
from dataclasses import replace
from datetime import date, timedelta
from math import sqrt
from statistics import mean, stdev

import pytest
from typer.testing import CliRunner

from feedbacklens.cli import app
from feedbacklens.errors import FeedbackLensError
from feedbacklens.trends import Detector, RatePoint, SpikeConfig, detect


def test_detector_rejects_future_leakage_and_matches_sample_statistics():
    rates = [0.1 + (i % 7) * 1e-9 for i in range(40)] + [0.8]
    points = [
        RatePoint(
            date(2026, 1, 1) + timedelta(days=i),
            round(rate * 1000),
            1000,
            1000,
            1000,
            0,
            0,
            "ok",
            rate,
        )
        for i, rate in enumerate(rates)
    ]
    config = SpikeConfig()
    full = detect(points, config)
    assert detect(points[:30], config) == full[:30]
    for i in range(config.min_history, len(points)):
        history = rates[max(0, i - config.window) : i]
        baseline = mean(history)
        spread = max(stdev(history), sqrt(max(baseline, 0.001) / 1000))
        assert full[i].baseline == pytest.approx(baseline, abs=1e-14)
        assert full[i].score == pytest.approx((rates[i] - baseline) / spread, abs=1e-12)
    for invalid in (points[::-1], [points[0], points[0]]):
        with pytest.raises(FeedbackLensError, match="increasing order"):
            detect(invalid, config)


def test_spike_rules_ignore_volume_only_and_require_prior_history():
    start = date(2026, 1, 1)
    volumes = [(0, 100)] * 4 + [(9, 10), (0, 400), (6, 100), (None, None)]
    points = [
        RatePoint(
            start + timedelta(days=i),
            count,
            volume,
            volume or 0,
            volume or 0,
            0,
            0,
            "ok" if volume else "missing_feedback",
            count / volume if volume else None,
        )
        for i, (count, volume) in enumerate(volumes)
    ]
    for method in Detector:
        result = detect(points, SpikeConfig(method=method, min_history=3, window=6))
        assert [item.status for item in result] == [
            "insufficient_history",
            "insufficient_history",
            "insufficient_history",
            "normal",
            "low_volume",
            "normal",
            "spike",
            "missing_feedback",
        ]
        assert result[6].baseline == 0
        assert result[6].score == 6
        partial = list(points)
        partial[6] = replace(points[6], feedback_count=200, excluded_count=100)
        assert detect(partial, SpikeConfig(method=method))[6].status == "low_decision_coverage"


def test_rates_use_latest_corrections_and_preserve_saved_runs(tmp_path, monkeypatch):
    source = tmp_path / "reviews.csv"
    volume = tmp_path / "orders.csv"
    db = tmp_path / "trends.sqlite3"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Review", "Date", "SKU"])
        writer.writerows(
            [
                ("works great", "2026-01-01", "A"),
                ("works great", "2026-01-02", "A"),
                ("arrived late", "2026-01-04T00:30:00+01:00", "A"),
                ("arrived late", "2026-01-03", "A"),
                ("arrived late", "2026-01-03", "B"),
                ("Confusing note without a complaint decision", "2026-01-05", "A"),
                ("works great", "2026-01-06", "A"),
                ("works great", "2026-01-07", "A"),
                ("arrived late", "", "A"),
                ("arrived late", "2026-01-03", "A"),
            ]
        )
    runner = CliRunner()

    def deny(*args, **kwargs):
        raise AssertionError("Trend processing must stay local.")

    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)

    def call(*args, fail=False):
        result = runner.invoke(app, [*args, "--db", str(db)])
        assert result.exit_code == (2 if fail else 0), result.output
        return result.stderr if fail else json.loads(result.stdout)

    dataset = call(
        "import",
        str(source),
        "--map",
        "text=Review",
        "--map",
        "timestamp=Date",
        "--map",
        "product_id=SKU",
    )["dataset_id"]
    with sqlite3.connect(db) as connection:
        for table in (
            "review_scores",
            "reports",
            "alerts",
            "daily_metrics",
            "trend_runs",
            "order_volumes",
        ):
            connection.execute(f"DROP TABLE {table}")
        connection.execute("PRAGMA user_version = 4")
    assert call("trend-runs", dataset) == []
    version = call("complaints", dataset, "--keywords")["model_version"]
    call("correct-complaint", dataset, "4", "--status", "uncertain")
    call(
        "correct-complaint",
        dataset,
        "4",
        "--status",
        "classified",
        "--label",
        "delivery",
        "--label",
        "customer_support",
    )
    call("correct-complaint", dataset, "11", "--status", "none", "--label", "none")
    assert "No complaint predictions" in call(
        "trends", dataset, "--model-version", "bogus", fail=True
    )
    common = (
        "trends",
        dataset,
        "--model-version",
        version,
        "--label",
        "delivery",
        "--min-volume",
        "1",
        "--min-complaints",
        "1",
        "--min-history",
        "2",
        "--threshold",
        "1.5",
        "--start",
        "2026-01-03",
    )
    baseline = call(*common)
    assert baseline["summary"]["missing_date_count"] == 1
    saved = call("show-trends", baseline["id"])["metrics"]
    assert saved[0]["complaint_count"] == 3 and saved[0]["denominator"] == 4
    assert saved[0]["baseline"] == 0
    assert [row["status"] for row in saved][1:3] == ["missing_feedback", "no_eligible_feedback"]
    alert = call("show-alerts", baseline["id"], "--evidence")["alerts"][0]
    assert alert["start_date"] == "2026-01-03" and alert["relative_increase"] is None
    assert alert["affected_products"] == [
        {"product_id": "A", "complaint_count": 2},
        {"product_id": "B", "complaint_count": 1},
    ]
    assert alert["evidence_source_rows"] == [4, 5, 6]
    assert [row["text_clean"] for row in alert["evidence"]] == ["arrived late"] * 3

    dedup = call(*common, "--counting", "deduplicate")
    point = call("show-trends", dedup["id"])["metrics"][0]
    assert (point["complaint_count"], point["denominator"], point["duplicates_omitted"]) == (
        2,
        2,
        2,
    )
    reviewed = call("trends", dataset, "--corrections-only", "--label", "customer_support")
    point = call("show-trends", reviewed["id"])["metrics"][2]
    assert point["complaint_count"] == 1 and point["eligible_count"] == 2

    volume.write_text(
        "date,product_id,order_count\n2026-01-03,,12\n2026-01-03,,12\n"
        "2026-01-03,A,7\n2026-01-06,,0\n2026-01-04,,9\n",
        encoding="utf-8",
    )
    assert call("import-orders", dataset, str(volume))["inserted"] == 4
    assert call("import-orders", dataset, str(volume))["inserted"] == 0
    order = call(*common, "--measure", "order_normalized_complaint_frequency")
    order_rows = call("show-trends", order["id"])["metrics"]
    assert order_rows[0]["rate"] == 3 / 12
    assert order_rows[1]["rate"] is None and order_rows[1]["denominator"] == 9
    assert order_rows[3]["status"] == "zero_order_volume"
    assert order_rows[4]["status"] == "missing_order_volume"
    product = call(
        *common, "--measure", "order_normalized_complaint_frequency", "--product-id", "A"
    )
    assert call("show-trends", product["id"])["metrics"][0]["rate"] == 2 / 7
    volume.write_text(
        "date,order_count\n2026-01-07,4\n2026-01-03,99\n",
        encoding="utf-8",
    )
    assert "conflicts" in call("import-orders", dataset, str(volume), fail=True)
    with sqlite3.connect(db) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (7,)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("SELECT COUNT(*) FROM order_volumes").fetchone() == (4,)
    assert call("show-trends", baseline["id"])["metrics"] == saved
