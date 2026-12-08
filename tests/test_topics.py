import csv
import json
import sqlite3

import pytest
from typer.testing import CliRunner

from feedbacklens.cli import app


def test_topic_cli_uses_corrections_and_preserves_unclustered_rows(tmp_path):
    pytest.importorskip("sklearn")
    source = tmp_path / "reviews.csv"
    db = tmp_path / "topics.sqlite3"
    rows = [
        "Love the product but it arrived late.",
        "Parcel never arrived.",
        "Lost package with gifts inside.",
        "Late delivery again this week.",
        "The parcel delivery to this location was slow.",
        "Works great.",
    ]
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "stars", "when", "sku"])
        writer.writerows(
            [text, 5 if index == 0 else 1, "2026-02-01", "sku-a"] for index, text in enumerate(rows)
        )
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(app, [*args, "--db", str(db)])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    dataset = invoke(
        "import",
        str(source),
        "--map",
        "text=text",
        "--map",
        "rating=stars",
        "--map",
        "timestamp=when",
        "--map",
        "product_id=sku",
    )["dataset_id"]
    with sqlite3.connect(db) as connection:
        for table in (
            "review_scores",
            "reports",
            "alerts",
            "daily_metrics",
            "trend_runs",
            "order_volumes",
            "feedback_topics",
            "topics",
            "topic_runs",
        ):
            connection.execute(f"DROP TABLE {table}")
        connection.execute("PRAGMA user_version = 3")
    assert invoke("topic-runs", dataset) == []
    version = invoke("complaints", dataset, "--keywords")["model_version"]
    invoke("correct-complaint", dataset, "3", "--status", "none", "--label", "none")
    invoke("correct-complaint", dataset, "6", "--status", "classified", "--label", "delivery")
    saved = invoke("topics", dataset, "--clusters", "2", "--complaint-model-version", version)
    assert saved["summary"]["eligible_rows"] == 4
    run = saved["id"]
    detail = invoke("show-topics", run)["topics"]
    assert len(detail) == 2
    examples = [entry for item in detail for entry in item["examples"]]
    high_rating = next(entry for entry in examples if entry["source_row"] == 2)
    assert high_rating["rating"] == 5
    assert high_rating["timestamp"] == "2026-02-01T00:00:00Z"
    assert high_rating["product_id"] == "sku-a"
    members = {
        entry["source_row"]
        for topic in detail
        for entry in invoke("show-topics", run, "--topic", str(topic["number"]))["feedback"]
    }
    assert members == {2, 4, 5, 6}
    selected = str(detail[0]["number"])
    invoke("approve-topic", run, selected, "--name", "Delivery delays")
    assert invoke("show-topics", run, "--topic", selected)["topics"][0]["approved_name"] == (
        "Delivery delays"
    )
    small = invoke("topics", dataset, "--method", "bertopic")
    assert small["summary"]["unclustered_rows"] == len(rows)
    assert len(invoke("show-topics", small["id"], "--unclustered")["feedback"]) == len(rows)
    with sqlite3.connect(db) as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
