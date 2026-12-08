"""Self-contained synthetic demonstration; no model or dataset download."""

import csv
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from feedbacklens.complaints import KeywordModel
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.pipeline import import_file
from feedbacklens.ingest.schema import ColumnMapping, ImportConfig
from feedbacklens.report import create_report
from feedbacklens.store.sqlite import score_complaints
from feedbacklens.store.trend_runs import TrendRequest, create_trend_run, import_order_volumes
from feedbacklens.trends import Measure


def create_demo(destination: Path) -> dict[str, Any]:
    if destination.exists():
        raise FeedbackLensError("Choose a new demo directory; existing files will not be replaced.")
    try:
        destination.mkdir(parents=True)
        source, orders = destination / "feedback.csv", destination / "orders.csv"
        first = date(2026, 1, 1)
        with source.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Review", "Submitted", "SKU"])
            for i in range(40):
                day = first + timedelta(days=i)
                size = 40 if 29 <= i <= 30 else 20
                for sku in ("A", "B"):
                    complaints = 9 if sku == "A" and 33 <= i <= 35 else size // 20
                    writer.writerows(("arrived late", day, sku) for _ in range(complaints))
                    writer.writerows(("works great", day, sku) for _ in range(size - complaints))
        with orders.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["date", "product_id", "order_count"])
            for i in range(40):
                day = first + timedelta(days=i)
                count = 200 if 29 <= i <= 30 else 100
                writer.writerows(((day, "", count * 2), (day, "A", count), (day, "B", count)))
        db = destination / "feedbacklens.sqlite3"
        imported = import_file(
            source,
            db,
            ColumnMapping(
                {
                    "text": "Review",
                    "timestamp": "Submitted",
                    "product_id": "SKU",
                }
            ),
            name="Synthetic demo · keyword baseline",
            config=ImportConfig(duplicate_mode="exact"),
        )
        model = KeywordModel()
        score_complaints(db, imported.dataset_id, model)
        import_order_volumes(db, imported.dataset_id, orders)
        runs = [
            create_trend_run(
                db,
                imported.dataset_id,
                TrendRequest(
                    model_version=model.version,
                    measure=measure,
                    label="delivery",
                ),
            )
            for measure in Measure
        ]
        report = create_report(
            db, imported.dataset_id, date(2026, 2, 1), complaint_version=model.version
        )
        (destination / "weekly-report.txt").write_text(report["report_text"], encoding="utf-8")
        result = {
            "synthetic": True,
            "database": str(db.resolve()),
            "dataset_id": imported.dataset_id,
            "reviews": imported.imported_count,
            "model_version": model.version,
            "trend_runs": [run["id"] for run in runs],
            "report_id": report["id"],
            "expected_spike": ["2026-02-03", "2026-02-05"],
            "note": (
                "Invented feedback and orders; demonstrates workflow, not learned-model accuracy."
            ),
        }
        (destination / "demo.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    except OSError as error:
        raise FeedbackLensError(
            "Cannot write demo files. Choose a writable new directory."
        ) from error
