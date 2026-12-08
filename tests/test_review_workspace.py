import json
import socket
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from feedbacklens.cli import app
from feedbacklens.ingest.pipeline import import_file
from feedbacklens.ingest.schema import ColumnMapping
from feedbacklens.review_demo import write_sample


def test_review_cli_migration_rating_ownership_and_report_snapshot(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("Review workspace should use local models and data")

    monkeypatch.setattr(socket, "socket", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    write_sample(tmp_path)
    db = tmp_path / "review.sqlite3"
    imported = import_file(
        tmp_path / "reviews.csv",
        db,
        ColumnMapping(
            {"text": "Review", "timestamp": "Date", "rating": "Stars", "product_id": "Product"},
        ),
    )
    with sqlite3.connect(db) as conn:
        conn.execute("DROP TABLE review_scores")
        conn.execute("PRAGMA user_version=6")
    runner = CliRunner()

    def call(*args):
        result = runner.invoke(app, [*map(str, args), "--db", str(db)])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    dataset = imported.dataset_id
    assert call("review-models", dataset) == {}
    model = tmp_path / "demo-model.json"
    output = call("review-score", dataset, "--model", model)
    assert output["scored_count"] == 34
    version = output["model_version"]
    assert call("review-score", dataset, "--model", model)["scored_count"] == 0
    evidence = call("review-evidence", dataset, "--version", version)["feedback"]
    assert all(
        (row["observed_stars"] is None) != (row["predicted_stars"] is None) for row in evidence
    )
    assert any(row["sentiment_rating_agree"] is False for row in evidence)
    summary = call(
        "review-summary",
        dataset,
        "--version",
        version,
        "--product",
        "Wave headset",
        "--start",
        "2026-02-02",
        "--end",
        "2026-02-08",
    )
    metrics = summary["summary"]
    assert metrics["negative"] == 4 and metrics["reviews"] == 10 and metrics["scored"] == 10
    report = call(
        "review-report",
        dataset,
        "--week",
        "2026-02-02",
        "--version",
        version,
        "--product",
        "Wave headset",
    )
    snapshot = report["metrics_json"]
    assert snapshot["current"] == metrics
    assert snapshot["negative_share_change"] == 0.4 and snapshot["undated_reviews"] == 1
    assert len(snapshot["negative_examples"]) == 4
    assert call("show-report", report["id"]) == report
    assert call("reports", dataset) == []
    assert len(call("review-reports", dataset)) == 1
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (7,)
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def test_review_dashboard_demo_topics_and_exports(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("sklearn")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("FEEDBACKLENS_DB", str(tmp_path / "workspace.sqlite3"))
    ui = AppTest.from_file(Path("app/review_app.py").resolve(), default_timeout=60).run()

    def widget(elements, name):
        return next(item for item in elements if item.label == name)

    def page(name):
        ui.sidebar.radio[0].set_value(name).run()
        assert not ui.error and not ui.exception

    page("Import")
    widget(ui.button, "Load scored synthetic demo").click().run()
    assert not ui.error and not ui.exception
    page("Overview")
    assert [item.label for item in ui.metric] == [
        "Reviews",
        "Observed star average",
        "Predicted star average",
    ]
    widget(ui.selectbox, "Inspect a date").set_value("2026-02-03").run()
    assert any("Review" in frame.value.columns for frame in ui.dataframe)
    page("Topics")
    widget(ui.button, "Discover topics").click().run()
    assert not ui.error and not ui.exception
    widget(ui.text_input, "Topic name").set_value("Reviewed theme")
    widget(ui.button, "Approve name").click().run()
    assert not ui.error and not ui.exception
    page("Reports")
    run = widget(ui.selectbox, "Include topic run")
    assert len(run.options) == 2
    from feedbacklens.store.sqlite import list_datasets
    from feedbacklens.store.topic_runs import list_topic_runs

    db = tmp_path / "workspace.sqlite3"
    dataset = list_datasets(db)[0]["id"]
    run.set_value(list_topic_runs(db, dataset)[0]["id"])
    widget(ui.button, "Generate weekly report").click().run()
    assert not ui.error and not ui.exception
    assert "# Weekly review report" in ui.text[0].value
    assert "Reviewed theme" in ui.text[0].value
    assert len(ui.get("download_button")) == 2
