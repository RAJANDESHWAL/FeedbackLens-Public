import json
import socket
import sqlite3
from datetime import date

import pytest
from sqlalchemy import select
from typer.testing import CliRunner

from feedbacklens.cli import app
from feedbacklens.complaints import KeywordModel
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.pipeline import import_file
from feedbacklens.ingest.schema import ColumnMapping
from feedbacklens.report import create_report, get_report, narrate, validate_narration
from feedbacklens.store.analytics import overview, review_page
from feedbacklens.store.schema import feedback_topics, predictions, topic_runs, topics
from feedbacklens.store.sqlite import _connection, correct_complaints, score_complaints
from feedbacklens.taxonomy import ComplaintStatus


@pytest.fixture
def reporting_data(tmp_path):
    source = tmp_path / "feedback.csv"
    source.write_text(
        "Review,Date,SKU\n"
        "works great,2026-01-01,A\n"
        "arrived late,2026-01-08,A\n"
        "arrived late,2026-01-08,A\n"
        "works great,2026-01-09,B\n"
        "ambiguous note,2026-01-10,B\n"
        "arrived late,,A\n",
        encoding="utf-8",
    )
    db = tmp_path / "report.sqlite3"
    dataset = import_file(
        source,
        db,
        ColumnMapping(
            {
                "text": "Review",
                "timestamp": "Date",
                "product_id": "SKU",
            }
        ),
    ).dataset_id
    model = KeywordModel()
    score_complaints(db, dataset, model)
    return db, dataset, model.version


def test_sql_counts_corrections_evidence_and_report_snapshot(reporting_data, monkeypatch):
    db, dataset, version = reporting_data

    def deny(*args, **kwargs):
        raise AssertionError("Default reporting must not use the network")

    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    correct_complaints(db, dataset, 4, ComplaintStatus.CLASSIFIED, ["delivery", "product_quality"])
    result = overview(db, dataset, version, start=date(2026, 1, 8), end=date(2026, 1, 14))
    assert result["summary"] == {"observed": 4, "eligible": 3, "undated": 0, "sentiment_scored": 0}
    delivery = next(x for x in result["categories"] if x["label"] == "delivery")
    assert delivery == {"label": "delivery", "count": 2, "share": 2 / 3}
    reviews = review_page(db, dataset, version, label="delivery", start=date(2026, 1, 8))
    assert [r["source_row"] for r in reviews] == [3, 4]
    assert review_page(db, dataset, version, text="%") == []
    report = create_report(db, dataset, date(2026, 1, 8), complaint_version=version)
    assert report["metrics_json"]["current"] == result
    assert report["metrics_json"]["previous"]["summary"]["eligible"] == 1
    assert report["metrics_json"]["undated_in_scope"] == 1
    assert [r["source_row"] for r in report["metrics_json"]["evidence"]["delivery"]] == [3, 4]
    assert "66.7%" in report["report_text"]
    assert "0.0%" in report["report_text"]
    correct_complaints(db, dataset, 3, ComplaintStatus.NONE, ["none"])
    assert get_report(db, report["id"]) == report
    fresh = create_report(db, dataset, date(2026, 1, 8), complaint_version=version)
    assert fresh["metrics_json"]["current"]["categories"][0]["count"] == 1
    empty = create_report(db, dataset, date(2026, 2, 1), complaint_version=version)
    assert empty["metrics_json"]["current"]["categories"][0]["share"] is None
    assert "unavailable" in empty["report_text"]
    product = create_report(
        db, dataset, date(2026, 1, 8), complaint_version=version, product_id="B"
    )
    assert product["metrics_json"]["current"]["summary"]["observed"] == 2


def test_report_cli_and_v5_migration(reporting_data):
    db, dataset, version = reporting_data
    with sqlite3.connect(db) as connection:
        connection.execute("DROP TABLE review_scores")
        connection.execute("DROP TABLE reports")
        connection.execute("PRAGMA user_version=5")
    runner = CliRunner()
    listed = runner.invoke(app, ["reports", dataset, "--db", str(db)])
    assert listed.exit_code == 0 and json.loads(listed.stdout) == []
    result = runner.invoke(
        app,
        ["report", dataset, "--start", "2026-01-08", "--model-version", version, "--db", str(db)],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    shown = runner.invoke(app, ["show-report", report["id"], "--db", str(db)])
    assert shown.exit_code == 0 and json.loads(shown.stdout) == report
    with sqlite3.connect(db) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (7,)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_report_sentiment_versions_and_approved_topic_scope(reporting_data):
    db, dataset, version = reporting_data
    with _connection(db, write=True) as connection:
        for model, sentiment in (("selected", "positive"), ("other", "negative")):
            connection.execute(
                predictions.insert(),
                {
                    "dataset_id": dataset,
                    "source_row": 3,
                    "model_version": model,
                    "sentiment": sentiment,
                    "sentiment_conf": 0.9,
                    "created_at": "2026-01-10",
                },
            )
        connection.execute(
            topic_runs.insert(),
            {
                "id": "topic-test",
                "dataset_id": dataset,
                "method": "kmeans",
                "created_at": "2026-01-10",
                "settings": {},
                "summary": {},
            },
        )
        connection.execute(
            topics.insert(),
            {
                "run_id": "topic-test",
                "number": 0,
                "suggested_name": "unapproved suggestion",
                "approved_name": "Delivery delays",
                "approved_at": "2026-01-10",
                "keywords": ["delivery"],
                "representative_rows": [3],
            },
        )
        connection.execute(
            feedback_topics.insert(),
            [
                {
                    "run_id": "topic-test",
                    "dataset_id": dataset,
                    "source_row": row,
                    "topic_number": 0,
                    "score": 1.0,
                }
                for row in (2, 3, 4, 7)
            ],
        )
    result = create_report(
        db, dataset, date(2026, 1, 8), complaint_version=version, sentiment_version="selected"
    )
    metrics = result["metrics_json"]
    assert metrics["current"]["summary"]["sentiment_scored"] == 1
    assert {x["sentiment"]: x["count"] for x in metrics["current"]["sentiment"]} == {
        None: 3,
        "positive": 1,
    }
    assert metrics["approved_topics"] == [
        {
            "number": 0,
            "approved_name": "Delivery delays",
            "count": 2,
        }
    ]
    with pytest.raises(FeedbackLensError, match="no predictions"):
        create_report(db, dataset, date(2026, 1, 8), complaint_version="unknown")
    with _connection(db, write=False) as connection:
        assert connection.execute(select(predictions)).all()


def test_narration_rejects_unsupported_claims_and_evidence(monkeypatch):
    facts = [
        {"id": "delivery", "evidence": [3], "variants": ["Verified 2 of 3.", "Verified 66.7%."]}
    ]
    valid = {"sentences": [{"fact_id": "delivery", "variant": 1, "evidence": [3]}]}
    assert validate_narration(valid, facts) == "Verified 66.7%."
    for invalid in (
        {"sentences": [{"fact_id": "delivery", "variant": 1, "evidence": [99]}]},
        {"sentences": [{"fact_id": "invented", "variant": 1, "evidence": [3]}]},
        {"sentences": [{"fact_id": "delivery", "variant": True, "evidence": [3]}]},
        {"sentences": valid["sentences"], "claim": "All orders failed"},
        {"sentences": []},
    ):
        with pytest.raises(ValueError):
            validate_narration(invalid, facts)
    calls = []

    def fake_post(endpoint, payload):
        calls.append((endpoint, payload))
        return {} if endpoint == "/api/show" else {"response": json.dumps(valid)}

    monkeypatch.setattr("feedbacklens.report._post", fake_post)
    assert narrate(facts, "local-model") == ("Verified 66.7%.", "validated local narration")
    assert calls[1][1]["stream"] is False
    assert narrate(facts, "cloud-model")[1].startswith("fallback")
    monkeypatch.setattr("feedbacklens.report._post", lambda *a: {"remote_host": "remote"})
    assert narrate(facts, "remote-model")[1].startswith("fallback")


def test_unavailable_ollama_preserves_deterministic_report(reporting_data, monkeypatch):
    db, dataset, version = reporting_data

    def unavailable(*args, **kwargs):
        raise ConnectionRefusedError()

    monkeypatch.setattr("feedbacklens.report._post", unavailable)
    report = create_report(
        db, dataset, date(2026, 1, 8), complaint_version=version, ollama_model="missing"
    )
    assert report["narration_status"].startswith("fallback")
    assert "66.7%" in report["report_text"]
    assert get_report(db, report["id"]) == report
