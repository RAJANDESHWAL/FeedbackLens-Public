"""A small self-contained review analytics demonstration with invented inputs."""

import csv
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.pipeline import import_file
from feedbacklens.ingest.schema import ColumnMapping
from feedbacklens.review_predictor import load_review_model
from feedbacklens.review_report import create_review_report
from feedbacklens.store.review_analytics import score_reviews

WEEK = date(2026, 2, 2)


def write_sample(out: Path) -> None:
    positive = [
        "Great sound and the battery lasts all day.",
        "Excellent sound with clear vocals.",
        "Great fit and comfortable after hours of use.",
        "Excellent fit and soft ear cushions.",
    ]
    negative = [
        "Battery failed after an hour of listening.",
        "Battery broke after one charge.",
        "The charging port failed after a week.",
        "The battery broke while the headset was charging.",
    ]
    neutral = [
        "The package included a cable and two adapters.",
        "The instructions have four pages.",
    ]
    with (out / "reviews.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Review", "Date", "Product", "Stars"))
        for day in range(-7, 7):
            stamp = WEEK + timedelta(days=day)
            for index, product in enumerate(("Wave headset", "Studio headset")):
                choices = (
                    negative if product == "Wave headset" and day in (1, 2, 3, 4) else positive
                )
                rating: int | str = 2 if choices is negative else 5
                if (day + index) % 3 == 0:
                    rating = ""
                writer.writerow((choices[(day + index) % 4], stamp, product, rating))
            if day % 3 == 0:
                writer.writerow((neutral[(day // 3) % 2], stamp, "Wave headset", ""))
        writer.writerow(
            ("Great sound but the battery failed after one charge.", "", "Wave headset", "")
        )
    vocab = {name: i for i, name in enumerate(("great", "excellent", "failed", "broke"))}
    block = {"kind": "word", "vocab": vocab, "idf": [1.0] * len(vocab)}
    demo = {
        "schema": "review-linear-v1",
        "kind": "demo",
        "sentiment": {
            "blocks": [block],
            "details": False,
            "weights": [[-1, -1, 5, 5], [0, 0, 0, 0], [4, 4, -1, -1]],
            "bias": [0, 1.5, 0],
        },
        "rating": {
            "blocks": [block],
            "details": False,
            "weights": [[0, 0, 0, 0], [-1, -1, 4, 4], [0, 0, 0, 0], [1, 1, 0, 0], [6, 6, -1, -1]],
            "bias": [0, 0, 1.5, 0, 0],
        },
    }
    with (out / "demo-model.json").open("x", encoding="utf-8") as stream:
        json.dump(demo, stream)


def _import_sample(db: Path, folder: Path) -> dict[str, Any]:
    write_sample(folder)
    imported = import_file(
        folder / "reviews.csv",
        db,
        ColumnMapping(
            {"text": "Review", "timestamp": "Date", "product_id": "Product", "rating": "Stars"}
        ),
        name="Synthetic review analytics demo",
    )
    return score_reviews(db, imported.dataset_id, load_review_model(folder / "demo-model.json"))


def import_review_demo(db: Path) -> dict[str, Any]:
    with TemporaryDirectory(prefix="feedbacklens-review-demo-") as temporary:
        return _import_sample(db, Path(temporary))


def create_review_demo(out: Path) -> dict[str, Any]:
    try:
        out.mkdir(parents=True)
        db = out / "feedbacklens.sqlite3"
        scores = _import_sample(db, out)
        report = create_review_report(db, scores["dataset_id"], WEEK, scores["model_version"])
        (out / "weekly-report.md").write_text(report["report_text"], encoding="utf-8")
    except FileExistsError:
        raise FeedbackLensError("Choose a new demo directory; existing files are kept.") from None
    except OSError:
        raise FeedbackLensError("Could not create the demo files in this directory.") from None
    return {
        **scores,
        "synthetic": True,
        "database": str(db.resolve()),
        "week_start": WEEK.isoformat(),
        "report_id": report["id"],
    }
