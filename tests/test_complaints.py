import json
import socket
import sqlite3

import pytest
from typer.testing import CliRunner

from feedbacklens.annotations import LABELS, collect
from feedbacklens.cli import app
from feedbacklens.complaints import KeywordModel, load_complaint_model
from feedbacklens.errors import FeedbackLensError
from feedbacklens.taxonomy import ComplaintStatus


def test_annotation_requires_explicit_review_and_never_equates_blank_with_none():
    row = {"id": "1", "text": "Could be better.", **dict.fromkeys(LABELS, "")}
    assert collect([row]) == ([], 1)
    row["review_status"] = "none"
    row["reviewer_id"] = "reviewer-1"
    with pytest.raises(FeedbackLensError, match="every label"):
        collect([row])
    row.update(dict.fromkeys(LABELS, "0"))
    row["none"] = "1"
    assert collect([row])[0][0].labels == ("none",)
    row["product_quality"] = "1"
    with pytest.raises(FeedbackLensError, match="do not agree"):
        collect([row])
    row["none"] = row["product_quality"] = "0"
    row["review_status"] = "out_of_taxonomy"
    with pytest.raises(FeedbackLensError, match="brief note"):
        collect([row])
    row["annotation_notes"] = "Clear objection outside the taxonomy."
    annotation = collect([row])[0][0]
    assert annotation.status == ComplaintStatus.OUT_OF_TAXONOMY
    assert annotation.labels == ()


def test_keyword_baseline_distinguishes_multiple_labels_none_and_uncertain():
    baseline = KeywordModel()
    assert baseline.predict(
        "Good product, but it arrived late and I was charged twice."
    ).labels == (
        "delivery",
        "payment_billing",
    )
    assert baseline.predict("Arrived broken").labels == ("product_quality",)
    assert baseline.predict("Works as expected.").status == ComplaintStatus.NONE
    assert baseline.predict("Well, that happened.").status == ComplaintStatus.UNCERTAIN


def test_scoring_migrates_v2_and_keeps_correction_history(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Local complaint scoring attempted network access")

    source = tmp_path / "feedback.csv"
    source.write_text(
        "Review\nArrived late and I was charged twice.\nWorks great.\n", encoding="utf-8"
    )
    path = tmp_path / "feedback.sqlite3"
    db = ["--db", str(path)]
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(app, [*args, *db])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    imported = invoke("import", str(source), "--map", "text=Review")
    dataset = imported["dataset_id"]
    with sqlite3.connect(path) as connection:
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
        connection.execute("DROP TABLE complaint_predictions")
        connection.execute("DROP TABLE complaint_corrections")
        connection.execute("PRAGMA user_version = 2")
    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    assert invoke("show", dataset, "--view", "complaints") == []
    for expected_count in (2, 0):
        assert invoke("complaints", dataset, "--keywords")["scored_count"] == expected_count
    rows = invoke("show", dataset, "--view", "complaints")
    assert [row["labels"] for row in rows] == [["delivery", "payment_billing"], ["none"]]
    invoke("correct-complaint", dataset, "2", "--status", "classified", "--label", "delivery")
    invoke(
        "correct-complaint",
        dataset,
        "2",
        "--status",
        "uncertain",
        "--note",
        "Confirm with example@example.com",
    )
    history = invoke("show", dataset, "--view", "complaint-corrections")
    assert [row["old_labels"] for row in history] == [["delivery", "payment_billing"], ["delivery"]]
    assert history[1]["new_status"] == "uncertain"
    assert "[EMAIL]" in history[1]["note"]
    assert invoke("show", dataset, "--view", "complaints") == rows
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (7,)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_artifact_loader_rejects_invalid_shape_and_keeps_inactive_labels_off(tmp_path):
    path = tmp_path / "model.json"
    artifact = {
        "schema": 1,
        "kind": "complaint-logreg",
        "labels": LABELS,
        "features": [{"kind": "word", "vocabulary": {"late": 0}, "idf": [1]}],
        "weights": [[2]] * len(LABELS),
        "intercept": [-1] * len(LABELS),
        "thresholds": [0.5] * len(LABELS),
        "active": [True] + [False] * (len(LABELS) - 1),
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    assert load_complaint_model(path).predict("Late parcel.").labels == ("delivery",)
    artifact["features"][0]["vocabulary"]["late"] = 7
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(FeedbackLensError, match="Invalid or incompatible"):
        load_complaint_model(path)
