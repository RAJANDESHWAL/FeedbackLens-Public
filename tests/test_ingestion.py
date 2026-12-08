import json
import socket
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest
from openpyxl import Workbook
from typer.testing import CliRunner

from feedbacklens.cli import app
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.pipeline import import_file, prepare_import
from feedbacklens.ingest.schema import ColumnMapping, ImportConfig, ValidationFailure
from feedbacklens.ingest.validation import parse_timestamp
from feedbacklens.store.sqlite import View, initialize, inspect_dataset, list_datasets
from feedbacklens.taxonomy import validate_labels

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
CSV_MAPPING = ColumnMapping(
    {
        "text": "Review",
        "timestamp": "Submitted",
        "product_id": "SKU",
        "product_name": "Item",
        "rating": "Stars",
        "source": "Channel",
    }
)


def test_import_retains_evidence_and_runs_offline(tmp_path, monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("Local import attempted to use the network")

    monkeypatch.setattr(socket, "socket", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    # Use spaces and a URI reserved character in a valid Windows filename.
    db = tmp_path / "feedback #1.sqlite3"
    result = import_file(SAMPLES / "feedback.csv", db, CSV_MAPPING)
    assert (result.imported_count, result.missing_date_count) == (7, 2)
    assert (result.duplicate_group_count, result.duplicate_link_count) == (1, 2)
    rows = inspect_dataset(db, result.dataset_id)
    assert rows[1]["timestamp"] == "2026-04-11T05:00:00Z"
    assert rows[4]["timestamp"] is None
    assert "did not" in rows[1]["text_clean"]
    assert rows[4]["text_clean"] == "Please contact me at [EMAIL] or [PHONE] about my refund."
    assert rows[6]["language"] == "hi-Latn"
    assert rows[5]["language"] == "en"
    assert [row["dup_group_id"] for row in rows[1:4]] == ["g3"] * 3
    links = inspect_dataset(db, result.dataset_id, View.DUPLICATES)
    assert [(item["source_row"], item["matched_source_row"], item["kind"]) for item in links] == [
        (4, 3, "exact"),
        (5, 3, "near"),
    ]
    assert list_datasets(db)[0]["column_mapping_json"] == CSV_MAPPING.columns
    assert b"example@example.com" not in db.read_bytes()
    assert b"555-0142" not in db.read_bytes()


def test_validation_rejects_atomically_and_skip_keeps_issue_details(tmp_path):
    path = SAMPLES / "invalid.csv"
    db = tmp_path / "feedback.sqlite3"
    mapping = ColumnMapping({"text": "Review", "timestamp": "Submitted", "rating": "Stars"})
    with pytest.raises(ValidationFailure) as caught:
        import_file(path, db, mapping)
    assert not db.exists()
    assert [(item.source_row, item.code) for item in caught.value.issues] == [
        (2, "invalid_timestamp"),
        (3, "missing_text"),
    ]
    result = import_file(path, db, mapping, config=ImportConfig(on_invalid="skip"))
    assert (result.imported_count, result.rejected_count, result.missing_date_count) == (1, 2, 1)
    assert inspect_dataset(db, result.dataset_id)[0]["source_row"] == 4
    assert len(inspect_dataset(db, result.dataset_id, View.ISSUES)) == 2
    with pytest.raises(ValidationFailure):
        import_file(path, db, mapping)
    assert [row["id"] for row in list_datasets(db)] == [result.dataset_id]


def test_json_optional_fields_and_scale(tmp_path):
    mapping = ColumnMapping({"text": "message", "product_id": "item_id", "rating": "score"})
    prepared = prepare_import(SAMPLES / "feedback.json", mapping, ImportConfig())
    assert [row.product_id for row in prepared.records] == ["00018", "00018"]
    assert all(row.timestamp is None for row in prepared.records)
    bad = tmp_path / "bad.json"
    bad.write_text('[{"message":"A review","item_id":5,"score":true}]', encoding="utf-8")
    with pytest.raises(ValidationFailure) as caught:
        prepare_import(bad, mapping, ImportConfig())
    assert caught.value.issues[0].code == "invalid_rating"
    bad.write_text('[{"message":{"body":"Nested review"}}]', encoding="utf-8")
    with pytest.raises(FeedbackLensError, match="Nested JSON"):
        prepare_import(bad, mapping, ImportConfig())


def test_excel_worksheet_native_dates_and_formula_rejection(tmp_path):
    path = tmp_path / "sample.xlsx"
    workbook = Workbook()
    assert workbook.active is not None
    workbook.active.append(["Other"])
    sheet = workbook.create_sheet("Reviews")
    sheet.append(["Notes", "When"])
    sheet.append(["It did not work", datetime(2026, 4, 12)])
    sheet.append(["Fine", None])
    workbook.save(path)
    mapping = ColumnMapping({"text": "Notes", "timestamp": "When"})
    config = ImportConfig(sheet="Reviews", timezone="Asia/Kolkata")
    prepared = prepare_import(path, mapping, config)
    assert [row.timestamp for row in prepared.records] == ["2026-04-11T18:30:00Z", None]
    assert prepared.metadata["sheet"] == "Reviews"
    sheet.append(["=1+1", None])
    workbook.save(path)
    workbook.close()
    with pytest.raises(FeedbackLensError, match="formulas"):
        prepare_import(path, mapping, config)


@pytest.mark.parametrize(
    "stamp",
    [
        "04/05/2026",
        "2026-02-30",
        "2026-04-10T01:00:00+00:99",
        "2026-03-08T02:30:00",
        "2026-11-01T01:30:00",
    ],
)
def test_invalid_or_ambiguous_timestamps(stamp):
    with pytest.raises(ValueError):
        parse_timestamp(stamp, ImportConfig(timezone="America/New_York"))


def test_explicit_date_format_and_exact_mode():
    assert parse_timestamp("04/05/2026", ImportConfig(date_format="%d/%m/%Y")) == (
        "2026-05-04T00:00:00Z"
    )
    prepared = prepare_import(
        SAMPLES / "feedback.csv", CSV_MAPPING, ImportConfig(duplicate_mode="exact")
    )
    assert len(prepared.records) == 7
    assert [link.kind for link in prepared.links] == ["exact"]


def test_sqlite_setup_leaves_other_databases_untouched(tmp_path):
    missing = tmp_path / "missing.db"
    with pytest.raises(FeedbackLensError, match="does not exist"):
        list_datasets(missing)
    assert not missing.exists()
    db = tmp_path / "other.db"
    connection = sqlite3.connect(db)
    try:
        connection.execute("CREATE TABLE example (val TEXT)")
        with pytest.raises(FeedbackLensError, match="different schema"):
            initialize(db)
        assert connection.execute("PRAGMA user_version").fetchone() == (0,)
    finally:
        connection.close()


def test_cli_import_inspect_and_validation(tmp_path):
    runner = CliRunner()
    db = ["--db", str(tmp_path / "cli.db")]
    mapping = ["--map", "text=Review", "--map", "timestamp=Submitted"]
    headers = runner.invoke(app, ["columns", str(SAMPLES / "feedback.csv")])
    assert headers.exit_code == 0, headers.output
    assert "Review" in json.loads(headers.stdout)["columns"]
    imported = runner.invoke(app, ["import", str(SAMPLES / "feedback.csv"), *db, *mapping])
    assert imported.exit_code == 0, imported.output
    dataset_id = json.loads(imported.stdout)["dataset_id"]
    listed = runner.invoke(app, ["datasets", *db])
    assert listed.exit_code == 0, listed.output
    assert json.loads(listed.stdout)[0]["id"] == dataset_id
    shown = runner.invoke(app, ["show", dataset_id, *db, "--limit", "1", "--offset", "4"])
    assert shown.exit_code == 0, shown.output
    assert "[PHONE]" in json.loads(shown.stdout)[0]["text_clean"]
    invalid = runner.invoke(app, ["import", str(SAMPLES / "invalid.csv"), *db, *mapping])
    assert invalid.exit_code == 2, invalid.output
    assert json.loads(invalid.stderr)["issues"][0]["code"] == "invalid_timestamp"


def test_no_complaint_must_be_explicit():
    assert validate_labels(["none"]) == ("none",)
    with pytest.raises(ValueError):
        validate_labels(["none", "delivery"])
    with pytest.raises(ValueError):
        validate_labels([])
