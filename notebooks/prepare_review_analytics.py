"""Prepare local rating and sentiment partitions without fitting a model."""

import argparse
import csv
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from feedbacklens.complaint_text import prepare_complaint_text, text_profile
from feedbacklens.ingest.schema import ImportConfig
from feedbacklens.ingest.validation import parse_timestamp
from feedbacklens.review_features import review_details

from .sentiment_data import (
    DATAFINITI_CSV,
    DATAFINITI_SHA,
    Example,
    Groups,
    duplicate_groups,
    file_hash,
)

PARTITIONS = ("train", "validation", "test")
STARS = (1, 2, 3, 4, 5)
BINARY = ("negative", "positive")
THRESHOLD = 0.85
DATE_CONFIG = ImportConfig()
RATING_INPUT = "datafiniti"
BINARY_INPUTS = ("amazon_polarity/train.csv", "amazon_polarity/test.csv", "uci_yelp/reviews.csv")
ROLES = (RATING_INPUT, *BINARY_INPUTS)
DESTINATIONS = (
    *(f"datafiniti/{name}.csv" for name in PARTITIONS),
    *(f"amazon_polarity/{name}.csv" for name in PARTITIONS),
    "uci_yelp/test.csv",
)
DETAILS = tuple(review_details(""))
PROFILE = tuple(text_profile(""))
FIELDS = (
    "input_file",
    "source_row",
    "duplicate_group",
    "product_group",
    "product_ids",
    "timestamp_utc",
    "date_status",
    "rating",
    "sentiment",
    "text",
    *DETAILS,
    *PROFILE,
)


@dataclass(frozen=True)
class Review:
    input_file: str
    source_row: int
    text: str
    sentiment: str
    profile: dict[str, int]
    rating: int | None = None
    products: tuple[str, ...] = ()
    timestamp: str | None = None
    date_status: str = "unavailable"


def verify_input(path, digest):
    if not path.is_file():
        raise ValueError(f"Missing local input {path}. See docs/review-analytics-data.md.")
    actual = file_hash(path)
    if actual != digest:
        raise ValueError(f"Checksum mismatch for {path}. Use the recorded local dataset version.")
    return actual


def require_columns(reader, fields, filename):
    missing = set(fields).difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"Missing columns in {filename}: {', '.join(sorted(missing))}.")


def timestamp(raw):
    if not raw.strip():
        return None, "missing"
    try:
        if datetime.fromisoformat(raw.strip()).tzinfo is None:
            return None, "invalid"
        return parse_timestamp(raw, DATE_CONFIG), "valid"
    except (ValueError, OverflowError):
        return None, "invalid"


def read_datafiniti(path, rejected, audit):
    rows = []
    with ZipFile(path) as archive, archive.open(DATAFINITI_CSV) as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
        require_columns(reader, ("reviews.text", "reviews.rating", "reviews.date", "asins"), path)
        for source_row, row in enumerate(reader, 2):
            audit["input_rows"] += 1
            raw_rating = (row["reviews.rating"] or "").strip()
            if raw_rating not in {"1", "2", "3", "4", "5"}:
                rejected.append((RATING_INPUT, source_row, "", "missing_or_invalid_rating"))
                continue
            products = tuple(
                sorted(set(re.findall(r"\b[A-Z0-9]{10}\b", (row["asins"] or "").upper())))
            )
            if not products:
                rejected.append((RATING_INPUT, source_row, "", "missing_product_id"))
                continue
            raw_text = unescape(row["reviews.text"] or "")
            try:
                cleaned = prepare_complaint_text(raw_text)
            except ValueError:
                rejected.append((RATING_INPUT, source_row, "", "empty_text"))
                continue
            rating = int(raw_rating)
            sentiment = "negative" if rating < 3 else "positive" if rating > 3 else "neutral"
            submitted, date_status = timestamp(row["reviews.date"] or "")
            audit[f"date_{date_status}"] += 1
            rows.append(
                Review(
                    RATING_INPUT,
                    source_row,
                    cleaned,
                    sentiment,
                    text_profile(raw_text),
                    rating,
                    products,
                    submitted,
                    date_status,
                )
            )
    return rows


def read_binary(root, filename, rejected, audit):
    rows = []
    with (root / filename).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require_columns(reader, ("text", "sentiment"), filename)
        for number, row in enumerate(reader, 1):
            audit["input_rows"] += 1
            source_row = int(row.get("source_row") or number)
            label = row["sentiment"]
            if label not in BINARY:
                rejected.append((filename, source_row, "", "missing_or_invalid_sentiment"))
                continue
            raw_text = row["text"] or ""
            try:
                cleaned = prepare_complaint_text(raw_text)
            except ValueError:
                rejected.append((filename, source_row, "", "empty_text"))
                continue
            rows.append(Review(filename, source_row, cleaned, label, text_profile(raw_text)))
    return rows


def deduplicate(rows, rejected):
    groups = Groups(len(rows))
    products = {}
    for index, row in enumerate(rows):
        for product in row.products:
            groups.join(index, products.setdefault(product, index))
    product_groups = [groups.root(i) for i in range(len(rows))]
    examples = [Example(i, row.text, 0, ()) for i, row in enumerate(rows)]
    components = defaultdict(list)
    for i, component in enumerate(duplicate_groups(examples, threshold=THRESHOLD)):
        components[component].append(i)

    yelp_input, amazon_test = BINARY_INPUTS[2], BINARY_INPUTS[1]
    priority = (RATING_INPUT, yelp_input, amazon_test, BINARY_INPUTS[0])
    selected = []
    for component, indices in components.items():
        sources = {rows[i].input_file for i in indices}
        preferred = next(source for source in priority if source in sources)
        if preferred in (RATING_INPUT, yelp_input):
            candidates = [i for i in indices if rows[i].input_file == preferred]
        else:
            candidates = indices
        if preferred == RATING_INPUT:
            label_conflict = len({rows[i].rating for i in candidates}) > 1
            product_conflict = len({product_groups[i] for i in candidates}) > 1
        else:
            label_conflict = len({rows[i].sentiment for i in candidates}) > 1
            product_conflict = False
        chosen = min(candidates, key=lambda i: (priority.index(rows[i].input_file), i))
        if not (label_conflict or product_conflict):
            selected.append((chosen, component))
        candidate_indices = set(candidates)
        for i in indices:
            if i not in candidate_indices:
                reason = (
                    "overlap_with_datafiniti" if preferred == RATING_INPUT else "overlap_with_yelp"
                )
            elif label_conflict:
                reason = "duplicate_label_conflict"
            elif product_conflict:
                reason = "duplicate_across_product_groups"
            elif i != chosen:
                reason = "duplicate"
            else:
                continue
            rejected.append((rows[i].input_file, rows[i].source_row, component, reason))
    return selected, product_groups


def split_rating(rows, seed):
    import numpy as np

    buckets = defaultdict(list)
    for row, duplicate, product in rows:
        buckets[product].append((row, duplicate, product))
    groups = sorted(buckets)
    counts = np.array(
        [
            [sum(row.rating == star for row, _, _ in buckets[group]) for star in STARS]
            for group in groups
        ]
    ).reshape(-1, len(STARS))
    proportions = np.array([0.6, 0.2, 0.2])
    targets = proportions[:, None] * counts.sum(axis=0)
    if (np.count_nonzero(counts, axis=0) < len(PARTITIONS)).any():
        raise ValueError("Each rating must occur in at least three distinct product groups.")
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_assignment = None
    for _ in range(5000):
        assignment = rng.choice(3, size=len(groups), p=proportions)
        actual = np.array([counts[assignment == index].sum(axis=0) for index in range(3)])
        if not actual.min():
            continue
        loss = float(np.square((actual - targets) / targets).sum())
        if loss < best_loss:
            best_loss, best_assignment = loss, assignment
    if best_assignment is None:
        raise ValueError(
            "Could not split products while keeping all five ratings in each partition."
        )
    split = {f"datafiniti/{name}.csv": [] for name in PARTITIONS}
    for partition, group in zip(best_assignment, groups, strict=True):
        split[f"datafiniti/{PARTITIONS[partition]}.csv"].extend(buckets[group])
    return split


def partition(rows, rejected, seed):
    selected, product_groups = deduplicate(rows, rejected)
    by_input = defaultdict(list)
    for index, duplicate in selected:
        row = rows[index]
        product = product_groups[index] if row.products else None
        by_input[row.input_file].append((row, duplicate, product))
    split = split_rating(by_input[RATING_INPUT], seed)
    train, test, yelp = BINARY_INPUTS
    split["amazon_polarity/train.csv"] = []
    split["amazon_polarity/validation.csv"] = []
    split["amazon_polarity/test.csv"] = by_input[test]
    split["uci_yelp/test.csv"] = by_input[yelp]
    rng = random.Random(seed)
    for label in BINARY:
        examples = [entry for entry in by_input[train] if entry[0].sentiment == label]
        rng.shuffle(examples)
        holdout = max(1, round(len(examples) * 0.1))
        split["amazon_polarity/validation.csv"].extend(examples[:holdout])
        split["amazon_polarity/train.csv"].extend(examples[holdout:])
    verify_partitions(split)
    return split


def verify_partitions(split):
    duplicates = set()
    products = {}
    for name, entries in split.items():
        required = set(STARS) if name.startswith("datafiniti/") else set(BINARY)
        targets = {row.rating if row.rating is not None else row.sentiment for row, _, _ in entries}
        if required != targets:
            raise ValueError(f"Missing or unexpected target classes in {name}.")
        for row, duplicate, _ in entries:
            if duplicate in duplicates:
                raise ValueError(f"Duplicate group retained more than once: {duplicate}.")
            duplicates.add(duplicate)
            for product in row.products:
                if products.setdefault(product, name) != name:
                    raise ValueError(f"Product ID crosses partitions: {product}.")


def write_partition(root, name, entries):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for row, duplicate, product in sorted(entries, key=lambda entry: entry[0].source_row):
            details = review_details(row.text)
            writer.writerow(
                (
                    row.input_file,
                    row.source_row,
                    duplicate,
                    product,
                    "|".join(row.products),
                    row.timestamp,
                    row.date_status,
                    row.rating,
                    row.sentiment,
                    row.text,
                    *(f"{details[key]:.12g}" for key in DETAILS),
                    *(row.profile[key] for key in PROFILE),
                )
            )
    dates = sorted(row.timestamp[:10] for row, _, _ in entries if row.timestamp)
    lengths = sorted(len(row.text) for row, _, _ in entries)
    return {
        "rows": len(entries),
        "sha256": file_hash(path),
        "sentiment_counts": dict(sorted(Counter(row.sentiment for row, _, _ in entries).items())),
        "rating_counts": dict(
            sorted(Counter(row.rating for row, _, _ in entries if row.rating).items())
        ),
        "product_groups": len({group for _, _, group in entries if group is not None}),
        "date_range_utc": [dates[0], dates[-1]] if dates else None,
        "text_length_chars": {
            "min": lengths[0],
            "max": lengths[-1],
            "p99": lengths[round((len(lengths) - 1) * 0.99)],
        },
    }


def prepare(raw, archive, out, seed):
    if out.exists() or out.is_symlink():
        raise ValueError(f"Choose a new output directory. Existing path: {out}")
    source_manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))["files"]
    checksums = {RATING_INPUT: verify_input(archive, DATAFINITI_SHA)}
    for filename in BINARY_INPUTS:
        checksums[filename] = verify_input(raw / filename, source_manifest[filename]["sha256"])
    audit = {key: Counter() for key in ROLES}
    rejected = []
    rows = read_datafiniti(archive, rejected, audit[RATING_INPUT])
    for filename in BINARY_INPUTS:
        rows.extend(read_binary(raw, filename, rejected, audit[filename]))
        if audit[filename]["input_rows"] != source_manifest[filename]["rows"]:
            raise ValueError(f"Input record count differs from the manifest for {filename}.")
    print(f"Checking duplicates across {len(rows):,} usable local reviews.", flush=True)
    split = partition(rows, rejected, seed)
    for name, _, _, reason in rejected:
        audit[name][reason] += 1
    for entries in split.values():
        for row, _, _ in entries:
            audit[row.input_file]["retained"] += 1
    if sum(len(entries) for entries in split.values()) + len(rejected) != sum(
        item["input_rows"] for item in audit.values()
    ):
        raise ValueError("Prepared rows and exclusions do not reconcile with the inputs.")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="review-analytics-", dir=out.parent) as temporary:
        stage = Path(temporary) / "prepared"
        files = {name: write_partition(stage, name, split[name]) for name in DESTINATIONS}
        exclusions = stage / "excluded_rows.csv"
        with exclusions.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("input_file", "source_row", "duplicate_group", "reason"))
            writer.writerows(sorted(rejected))
        manifest = {
            "schema": "review-analytics-v1",
            "seed": seed,
            "inputs_sha256": checksums,
            "inputs": dict(sorted(audit.items())),
            "files": files,
            "excluded_rows": {"rows": len(rejected), "sha256": file_hash(exclusions)},
            "targets": {
                "datafiniti": ["rating", "sentiment"],
                "amazon_polarity": ["sentiment"],
                "uci_yelp": ["sentiment"],
            },
            "model_inputs": {"text": "text", "optional_review_details": list(DETAILS)},
            "diagnostic_only": list(PROFILE),
            "word_tfidf_baseline": {
                "ngram_range": [1, 2],
                "min_df": 2,
                "max_df": 0.95,
                "fit_on": "training only",
            },
            "duplicate_threshold": THRESHOLD,
            "min_unique_words_for_near_duplicate": 5,
            "validation": {
                "duplicate_group_overlap": 0,
                "product_id_overlap": 0,
                "all_expected_classes_present": True,
            },
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if out.exists() or out.is_symlink():
            raise ValueError(f"Output directory appeared while preparing data: {out}")
        stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--datafiniti", type=Path, default=Path("data/research/datafiniti.zip"))
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for local research data"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        manifest = prepare(args.raw, args.datafiniti, args.out, args.seed)
    except (OSError, ValueError) as error:
        print(f"Data preparation: {error}", file=sys.stderr)
        return 2
    for name, info in manifest["files"].items():
        print(f"{name}: {info['rows']:,} reviews | {info['sentiment_counts']}")
    print(f"Manifest and exclusions saved in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
