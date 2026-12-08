import csv
from collections import Counter
from io import StringIO
from zipfile import ZipFile

import pytest

from notebooks.prepare_review_analytics import (
    BINARY_INPUTS,
    DATAFINITI_CSV,
    DETAILS,
    RATING_INPUT,
    STARS,
    Review,
    deduplicate,
    read_datafiniti,
    split_rating,
    verify_partitions,
    write_partition,
)


def test_rating_export_preserves_targets_and_review_features(tmp_path):
    source = tmp_path / "local-reviews.zip"
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("reviews.text", "reviews.rating", "reviews.date", "asins"))
    writer.writerows(
        [
            (
                "<p>Great sound BUT it won't last 2 hours!</p>"
                " See https://example.test/my-order or email a@example.test.",
                3,
                "2026-01-01T23:30:00-02:00",
                "B000000001",
            ),
            ("Great quality", 5, "", "B000000002"),
            ("Very disappointed", 1, "01/02/2026", "B000000003"),
            ("<p> </p>", 2, "", "B000000004"),
            ("Missing an observed rating", "", "", "B000000004"),
        ]
    )
    with ZipFile(source, "w") as archive:
        archive.writestr(DATAFINITI_CSV, buffer.getvalue())
    audit, rejected = Counter(), []
    rows = read_datafiniti(source, rejected, audit)
    assert [row.date_status for row in rows] == ["valid", "missing", "invalid"]
    assert [item[-1] for item in rejected] == ["empty_text", "missing_or_invalid_rating"]
    write_partition(tmp_path, "ratings.csv", [(row, i, i) for i, row in enumerate(rows)])
    with (tmp_path / "ratings.csv").open(encoding="utf-8", newline="") as stream:
        saved = next(csv.DictReader(stream))
    assert saved["rating"] == "3" and saved["sentiment"] == "neutral"
    assert saved["timestamp_utc"] == "2026-01-02T01:30:00Z"
    assert "won't last 2 hours!" in saved["text"]
    assert "[URL]" in saved["text"] and "[EMAIL]" in saved["text"]
    assert float(saved["duration"]) == 1 and int(saved["contains_html"]) == 1
    assert len(DETAILS) == 44 and all(0 <= float(saved[key]) <= 1 for key in DETAILS)


def test_duplicate_precedence_and_grouped_splits():
    pytest.importorskip("numpy")
    binary_train, binary_test, yelp = BINARY_INPUTS
    rows = [
        Review(
            RATING_INPUT,
            1,
            "A bus came very late but my headphones sound great",
            "positive",
            {},
            4,
            ("p",),
        ),
        Review(
            RATING_INPUT,
            2,
            "A bus came very late but my headphones sound great",
            "positive",
            {},
            5,
            ("p",),
        ),
        Review(
            binary_train,
            1,
            "A bus came very late but my headphones sound great overall",
            "negative",
            {},
        ),
        Review(binary_train, 2, "The green door won't close", "negative", {}),
        Review(binary_test, 1, "The green door won't close", "negative", {}),
        Review(binary_train, 3, "Fresh pasta tasted amazing", "positive", {}),
        Review(yelp, 1, "Fresh pasta tasted amazing", "positive", {}),
    ]
    rejected = []
    selected, _ = deduplicate(rows, rejected)
    assert {rows[i].input_file for i, _ in selected} == {binary_test, yelp}
    assert Counter(item[-1] for item in rejected) == {
        "duplicate_label_conflict": 2,
        "overlap_with_datafiniti": 1,
        "overlap_with_yelp": 1,
        "duplicate": 1,
    }

    all_ratings = []
    for product in range(6):
        for star in STARS:
            key = product * 5 + star
            row = Review(RATING_INPUT, key, f"Review {key}", "unused", {}, star, (str(product),))
            all_ratings.append((row, key, product))
    splits = split_rating(all_ratings, 42)
    assert splits == split_rating(all_ratings, 42)
    assert sum(map(len, splits.values())) == len(all_ratings)
    verify_partitions(splits)
    splits["datafiniti/test.csv"].append(splits["datafiniti/train.csv"][0])
    with pytest.raises(ValueError, match="Duplicate group retained"):
        verify_partitions(splits)
