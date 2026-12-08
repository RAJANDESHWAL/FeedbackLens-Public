import json
import socket
import sqlite3

from typer.testing import CliRunner

from feedbacklens.cli import app
from feedbacklens.sentiment import load_model


def test_local_sentiment_cli_migrates_existing_import(tmp_path, monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Sentiment scoring attempted a network connection")

    path = tmp_path / "notes.csv"
    path.write_text("Review\nIt broke quickly\nIt works well\n", encoding="utf-8")
    artifact = tmp_path / "sentiment.json"
    artifact.write_text(
        json.dumps(
            {
                "schema": 1,
                "labels": ["negative", "neutral", "positive"],
                "kind": "tfidf-logreg",
                "vocabulary": {"broke": 0, "works well": 1},
                "idf": [1, 1],
                "weights": [[2, -2], [0, 0], [-2, 2]],
                "intercept": [0, 1, 0],
            }
        ),
        encoding="utf-8",
    )
    db = tmp_path / "feedback.sqlite3"
    options = ["--db", str(db)]
    runner = CliRunner()
    imported = runner.invoke(app, ["import", str(path), "--map", "text=Review", *options])
    assert imported.exit_code == 0, imported.output
    dataset = json.loads(imported.stdout)["dataset_id"]
    connection = sqlite3.connect(db)
    try:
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
        connection.execute("DROP TABLE predictions")
        connection.execute("DROP TABLE complaint_predictions")
        connection.execute("DROP TABLE complaint_corrections")
        connection.execute("PRAGMA user_version = 1")
        connection.commit()
    finally:
        connection.close()
    monkeypatch.setattr(socket, "socket", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    empty = runner.invoke(app, ["show", dataset, "--view", "sentiment", *options])
    assert empty.exit_code == 0, empty.output
    assert json.loads(empty.stdout) == []
    args = ["sentiment", dataset, "--model", str(artifact), *options]
    for expected_count in (2, 0):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["scored_count"] == expected_count
    shown = runner.invoke(app, ["show", dataset, "--view", "sentiment", *options])
    assert shown.exit_code == 0, shown.output
    predictions = json.loads(shown.stdout)
    assert [(row["source_row"], row["sentiment"]) for row in predictions] == [
        (2, "negative"),
        (3, "positive"),
    ]
    assert all(0.5 < row["sentiment_conf"] < 1 for row in predictions)
    assert all(row["model_version"].startswith("tfidf-logreg:") for row in predictions)
    assert load_model(artifact).predict("A note.").sentiment == "neutral"
    connection = sqlite3.connect(db)
    try:
        assert connection.execute("PRAGMA user_version").fetchone() == (7,)
        assert connection.execute("SELECT COUNT(*) FROM feedback").fetchone() == (2,)
    finally:
        connection.close()
