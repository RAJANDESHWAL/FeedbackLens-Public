import json
import random
import sqlite3
from itertools import combinations
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from feedbacklens.annotations import LABELS
from feedbacklens.complaints import load_complaint_model
from feedbacklens.ingest.duplicates import identify_duplicates
from feedbacklens.ingest.pipeline import import_file
from feedbacklens.ingest.schema import ColumnMapping, FeedbackRecord, ImportConfig
from feedbacklens.sentiment import Prediction
from feedbacklens.store.schema import datasets
from feedbacklens.store.sqlite import _connection, score_dataset


@pytest.mark.parametrize("threshold", [0.5, 0.58, 0.7, 0.9, 1.0])
def test_prefix_duplicates_match_all_pairs(threshold):
    rng = random.Random(451)
    words = [f"word{n}" for n in range(35)]
    texts = [" ".join(sorted(rng.sample(words, rng.randint(5, 25)))) for _ in range(85)]
    texts += [texts[0], texts[1] + " another", "same short", "same short"]
    records = [FeedbackRecord(i + 1, text) for i, text in enumerate(texts)]
    links = identify_duplicates(records, ImportConfig(near_threshold=threshold))
    exact, unique, expected = {}, {}, []
    for row in records:
        if row.text_clean in exact:
            expected.append((row.source_row, exact[row.text_clean], "exact", 1.0))
        else:
            exact[row.text_clean] = row.source_row
            tokens = set(row.text_clean.split())
            if len(tokens) >= 5:
                unique[row.source_row] = tokens
    for (left, a), (right, b) in combinations(unique.items(), 2):
        score = len(a & b) / len(a | b)
        if score >= threshold:
            expected.append((right, left, "near", score))
    actual = [(x.source_row, x.matched_source_row, x.kind, x.score) for x in links]
    assert actual == sorted(expected)
    # Traceable groups include exact copies connected through near links.
    assert records[0].dup_group_id == records[85].dup_group_id


def test_scoring_reuses_text_and_skips_saved_rows(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("text\nworks great\nworks great\narrived late\n", encoding="utf-8")
    db = tmp_path / "test.sqlite3"
    dataset = import_file(source, db, ColumnMapping({"text": "text"})).dataset_id

    class Model:
        version = "counting-test-v1"
        calls = []

        def predict(self, text):
            self.calls.append(text)
            return Prediction("positive", 0.75)

    model = Model()
    assert score_dataset(db, dataset, model) == 3
    assert model.calls == ["works great", "arrived late"]
    model.calls.clear()
    assert score_dataset(db, dataset, model) == 0
    assert model.calls == []
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone() == (3,)


def test_model_abstains_without_lexical_evidence(tmp_path):
    artifact = {
        "schema": 1,
        "kind": "complaint-logreg",
        "labels": LABELS,
        "features": [{"kind": "clean-word-v1", "vocabulary": {"great": 0}, "idf": [1]}],
        "weights": [[0]] * len(LABELS),
        "intercept": [-5] * 9 + [5],
        "thresholds": [0.5] * len(LABELS),
        "active": [True] * len(LABELS),
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    model = load_complaint_model(path)
    assert model.version.endswith(":evidence-v2")
    for text in ("<p></p>", "!!!", "🛸", "zxqv"):
        prediction = model.predict(text)
        assert prediction.status == "uncertain" and prediction.labels == ()
    assert model.predict("great").labels == ("none",)


def test_reads_keep_a_single_snapshot_during_concurrent_writes(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("text\nhello\n", encoding="utf-8")
    db = tmp_path / "snapshot.sqlite3"
    dataset = import_file(source, db, ColumnMapping({"text": "text"}), name="Before").dataset_id
    # WAL permits a writer to commit while a reader keeps its existing snapshot.
    with sqlite3.connect(db) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
    query = select(datasets.c.name).where(datasets.c.id == dataset)
    with _connection(db, write=False) as reader:
        assert reader.execute(query).scalar_one() == "Before"
        with _connection(db, write=True) as writer:
            writer.execute(datasets.update().where(datasets.c.id == dataset).values(name="After"))
        assert reader.execute(query).scalar_one() == "Before"
    with _connection(db, write=False) as reader:
        assert reader.execute(query).scalar_one() == "After"


def test_model_audit_rejects_duplicate_and_product_leakage():
    pytest.importorskip("sklearn")
    from notebooks.model_quality_audit import verify_partitions

    rows = [
        SimpleNamespace(row_id="1", text="the parcel arrived at the wrong address", product_ids=()),
        SimpleNamespace(row_id="2", text="the parcel arrived at the wrong address", product_ids=()),
    ]
    splits = {"train": {"ids": ["1"]}, "validation": {"ids": ["2"]}}
    with pytest.raises(ValueError, match="texts cross"):
        verify_partitions(rows, splits)
    rows[1].text = "battery failed quickly"
    rows[0].product_ids = rows[1].product_ids = ("same-product",)
    with pytest.raises(ValueError, match="product IDs cross"):
        verify_partitions(rows, splits)
    rows[1].product_ids = ()
    verify_partitions(rows, splits)
