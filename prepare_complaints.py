"""Audit an annotation pool, add short feedback, and create a blind human-review pilot."""

import argparse
import csv
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from build_labelling_pool import datafiniti_rows, negative_rows
from download_data import ARCHIVES, ROOT, write_atomic
from feedbacklens.annotations import LABELS, REVIEW_FIELDS, collect, read_sheet
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.cleaning import clean_text
from notebooks.sentiment_data import Example, duplicate_groups

FOLDER = ROOT / "data" / "labelling"
ROOT_POOL = FOLDER / "pool_to_label.csv"
AUDITED_POOL = FOLDER / "pool_review_v1.csv"
PILOT = FOLDER / "pilot_review_v1.csv"
AUDIT = FOLDER / "quality_audit.json"
PILOT_SIZE = 60


def write_rows(path, fields, rows):
    def emit(handle):
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    write_atomic(path, emit)


def quality_flags(text):
    if not any(char.isalnum() for char in text):
        return ["no_alphanumeric_text"]
    flags = []
    if len(text) < 30:
        flags.append("short")
    if len(text) > 1500:
        flags.append("long")
    if "\ufffd" in text or "Ã©" in text or "â€™" in text:
        flags.append("suspected_encoding")
    if re.search(r"https?://|www\.", text, re.IGNORECASE):
        flags.append("contains_url")
    if re.search(r"(.)\1{9,}", text):
        flags.append("repeated_characters")
    return flags


def blank_row(candidate, fields, number):
    row = dict.fromkeys(fields, "")
    row.update(
        id=str(number),
        source=candidate.source,
        source_row=str(candidate.source_row),
        rating=str(candidate.rating) if candidate.rating is not None else "",
        sentiment_proxy=candidate.polarity,
        date_utc=str(candidate.date_utc or ""),
        product_ids=candidate.product_ids,
        text=clean_text(candidate.text),
    )
    return row


def prepare(path: Path, raw: Path, output: Path, seed: int):
    fields, originals = read_sheet(path)
    fields += [field for field in REVIEW_FIELDS if field not in fields]
    reviewed, _ = collect(originals)
    if reviewed:
        raise FeedbackLensError("Input already includes annotations. Keep using that review sheet.")
    paths = [output / item.name for item in (AUDITED_POOL, PILOT, AUDIT)]
    if any(item.exists() for item in paths):
        raise FeedbackLensError(
            "Review files already exist. Preserve them or choose another --out."
        )

    rng = random.Random(seed)
    rows = []
    excluded = []
    for original in originals:
        row = {**dict.fromkeys(fields, ""), **original}
        row["text"] = clean_text(original["text"])
        if quality_flags(row["text"]) == ["no_alphanumeric_text"]:
            excluded.append({"id": row["id"], "reason": "no_alphanumeric_text"})
        else:
            rows.append(row)
    main_count = len(rows)
    candidates = {
        "datafiniti": [
            row for row in datafiniti_rows(raw, ARCHIVES / "datafiniti.zip") if row.rating in {1, 2}
        ],
        "amazon_polarity": negative_rows(raw, "amazon_polarity/train.csv", "amazon_polarity"),
        "uci_yelp": negative_rows(raw, "uci_yelp/reviews.csv", "uci_yelp"),
    }
    desired = {"datafiniti": 20, "amazon_polarity": 20, "uci_yelp": 20}
    next_id = max(int(row["id"]) for row in originals) + 1
    for source, items in candidates.items():
        options = [
            row
            for row in items
            if 10 <= len(row.text) < 30 and len(re.findall(r"\w+", row.text)) >= 2
        ]
        rng.shuffle(options)
        for candidate in options[: desired[source] * 4]:
            rows.append(blank_row(candidate, fields, next_id))
            next_id += 1
    groups = duplicate_groups([Example(i, row["text"], 0, ()) for i, row in enumerate(rows)])
    accepted = []
    seen = {}
    added = Counter()
    for index, (row, group) in enumerate(zip(rows, groups, strict=True)):
        if group in seen:
            if index < main_count:
                excluded.append({"id": row["id"], "reason": "duplicate", "kept": seen[group]})
            continue
        if index >= main_count:
            if added[row["source"]] >= desired[row["source"]]:
                continue
            added[row["source"]] += 1
        seen[group] = row["id"]
        accepted.append(row)
    flags = defaultdict(list)
    for row in accepted:
        for flag in quality_flags(row["text"]):
            flags[flag].append(row["id"])
    audit = {
        "input_sha256": sha256(path.read_bytes()).hexdigest(),
        "seed": seed,
        "original_count": len(originals),
        "output_count": len(accepted),
        "short_added_by_source": added,
        "excluded_originals": excluded,
        "flagged_ids": flags,
        "source_and_proxy": dict(
            Counter(f"{row['source']}:{row['sentiment_proxy']}" for row in accepted)
        ),
        "text_length": {
            "min": min(len(row["text"]) for row in accepted),
            "median": statistics.median(len(row["text"]) for row in accepted),
            "max": max(len(row["text"]) for row in accepted),
        },
    }
    # Hide rating, source, and proxy label in the pilot to reduce anchoring.
    pilot_fields = ["id", "text", *LABELS, *REVIEW_FIELDS]
    pilot_rows = []
    remaining = list(accepted)
    for predicate, count in (
        (lambda row: len(row["text"]) < 30, 12),
        (lambda row: row["sentiment_proxy"] == "positive", 12),
        (lambda row: row["source"] == "uci_yelp", 8),
        (lambda row: row["source"] == "amazon_polarity", 8),
    ):
        sampled = rng.sample(
            [row for row in remaining if predicate(row)],
            min(count, sum(predicate(row) for row in remaining)),
        )
        pilot_rows.extend(sampled)
        remaining = [row for row in remaining if row not in sampled]
    pilot_rows.extend(rng.sample(remaining, min(len(remaining), PILOT_SIZE - len(pilot_rows))))
    rng.shuffle(pilot_rows)
    write_rows(paths[0], fields, accepted)
    write_rows(
        paths[1], pilot_fields, [{key: row[key] for key in pilot_fields} for row in pilot_rows]
    )
    write_atomic(paths[2], lambda handle: json.dump(audit, handle, indent=2))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=ROOT_POOL)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        report = prepare(args.pool, ROOT / "data" / "raw", args.out, args.seed)
    except (FeedbackLensError, ValueError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "rows": report["output_count"],
                "excluded_originals": len(report["excluded_originals"]),
                "short_added_by_source": report["short_added_by_source"],
                "pilot_rows": PILOT_SIZE,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
