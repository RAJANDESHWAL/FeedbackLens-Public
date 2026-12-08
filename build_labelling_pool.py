"""Build a blank complaint annotation pool and inspect the local dataset exports."""

import argparse
import csv
import io
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zipfile import ZipFile

from download_data import ARCHIVES, ROOT, write_atomic
from feedbacklens.taxonomy import ComplaintLabel
from notebooks.sentiment_data import (
    DATAFINITI_CSV,
    DATAFINITI_SHA,
    Example,
    duplicate_groups,
    file_hash,
)

LABELS = tuple(label.value for label in ComplaintLabel)
QUOTAS = {"datafiniti_low": 650, "amazon_polarity": 400, "uci_yelp": 300, "datafiniti_high": 150}
FILES = {
    "datafiniti/reviews.csv": "sentiment",
    "uci_yelp/reviews.csv": "sentiment",
    "amazon_polarity/train.csv": "sentiment",
    "amazon_polarity/test.csv": "sentiment",
    "20newsgroups/all.csv": "topic",
}


@dataclass(frozen=True)
class Candidate:
    source: str
    source_row: int
    text: str
    polarity: str
    rating: int | None = None
    date_utc: date | None = None
    product_ids: str = ""


def datafiniti_metadata(archive: Path) -> dict[int, tuple[int, date | None]]:
    if file_hash(archive) != DATAFINITI_SHA:
        raise ValueError("Datafiniti archive checksum mismatch.")
    metadata = {}
    with ZipFile(archive) as bundle, bundle.open(DATAFINITI_CSV) as source:
        for number, row in enumerate(
            csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig")), 2
        ):
            rating = row["reviews.rating"]
            if rating not in {"1", "2", "3", "4", "5"}:
                continue
            day = None
            value = row["reviews.date"].strip()
            if value:
                stamp = datetime.fromisoformat(value)
                if stamp.tzinfo is None:
                    raise ValueError(f"Datafiniti review date has no UTC offset at row {number}.")
                day = stamp.astimezone(UTC).date()
            metadata[number] = int(rating), day
    return metadata


def datafiniti_rows(raw: Path, archive: Path) -> list[Candidate]:
    metadata = datafiniti_metadata(archive)
    rows = []
    with (raw / "datafiniti/reviews.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            number = int(row["source_row"])
            rating, day = metadata[number]
            rows.append(
                Candidate(
                    "datafiniti",
                    number,
                    row["text"],
                    row["sentiment"],
                    rating,
                    day,
                    row["product_ids"],
                )
            )
    return rows


def negative_rows(raw: Path, filename: str, source: str) -> list[Candidate]:
    with (raw / filename).open(encoding="utf-8", newline="") as stream:
        return [
            Candidate(source, int(row.get("source_row") or index), row["text"], "negative")
            for index, row in enumerate(csv.DictReader(stream), 1)
            if row["sentiment"] == "negative"
        ]


def select_pool(raw: Path, datafiniti: list[Candidate], seed: int) -> list[Candidate]:
    rng = random.Random(seed)
    sources = {
        "datafiniti_low": [row for row in datafiniti if row.rating in {1, 2}],
        "amazon_polarity": negative_rows(raw, "amazon_polarity/train.csv", "amazon_polarity"),
        "uci_yelp": negative_rows(raw, "uci_yelp/reviews.csv", "uci_yelp"),
        "datafiniti_high": [row for row in datafiniti if row.rating in {4, 5}],
    }
    entries = []
    for stratum, source in sources.items():
        eligible = [row for row in source if 30 <= len(row.text) <= 1500]
        rng.shuffle(eligible)
        entries.extend((stratum, row) for row in eligible[: QUOTAS[stratum] * 3])
    duplicates = duplicate_groups(
        [
            Example(i, row.text, int(row.polarity == "positive"), ())
            for i, (_, row) in enumerate(entries)
        ]
    )
    members = defaultdict(list)
    for group, entry in zip(duplicates, entries, strict=True):
        members[group].append(entry)
    allowed = {
        group
        for group, candidates in members.items()
        if len({row.polarity for _, row in candidates}) == 1
    }
    selected = []
    counts: Counter[str] = Counter()
    for group, (stratum, row) in zip(duplicates, entries, strict=True):
        if group in allowed and counts[stratum] < QUOTAS[stratum]:
            selected.append(row)
            allowed.remove(group)
            counts[stratum] += 1
    if counts != QUOTAS:
        raise ValueError(
            f"Not enough unique eligible reviews for the requested mix: {dict(counts)}"
        )
    rng.shuffle(selected)
    return selected


def write_pool(path: Path, rows: list[Candidate]) -> None:
    if path.exists():
        raise FileExistsError(f"{path} already exists. Use --report-only to preserve annotations.")

    def emit(handle):
        writer = csv.writer(handle)
        writer.writerow(
            [
                "id",
                "source",
                "source_row",
                "rating",
                "sentiment_proxy",
                "date_utc",
                "product_ids",
                "text",
                *LABELS,
            ]
        )
        for index, row in enumerate(rows, 1):
            writer.writerow(
                [
                    index,
                    row.source,
                    row.source_row,
                    row.rating,
                    row.polarity,
                    row.date_utc,
                    row.product_ids,
                    row.text,
                    *([""] * len(LABELS)),
                ]
            )

    write_atomic(path, emit)


def inspect_file(handle, path: Path, name: str, class_field: str, seed: int) -> None:
    rng = random.Random(f"{seed}:{name}")
    sample = []
    counts: Counter[str] = Counter()
    strata: Counter[str] = Counter()
    annotations = {label: Counter() for label in LABELS} if class_field == "sentiment_proxy" else {}
    with path.open(encoding="utf-8", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream), 1):
            counts[row[class_field]] += 1
            if annotations:
                strata[f"{row['source']}:{row['sentiment_proxy']}"] += 1
                for label, counter in annotations.items():
                    counter[row[label] or "blank"] += 1
            if index <= 20:
                sample.append(row)
            elif (slot := rng.randrange(index)) < 20:
                sample[slot] = row
    print(f"\n{name} ({sum(counts.values()):,} rows)", file=handle)
    print(f"{class_field} counts: {json.dumps(counts, sort_keys=True)}", file=handle)
    if annotations:
        print(f"Source and proxy counts: {json.dumps(strata, sort_keys=True)}", file=handle)
        print(f"Complaint column counts: {json.dumps(annotations, sort_keys=True)}", file=handle)
    print(f"{len(sample)} random rows (JSON Lines):", file=handle)
    rng.shuffle(sample)
    for row in sample:
        print(json.dumps(row), file=handle)


def write_report(path: Path, raw: Path, pool: Path, rows: list[Candidate], seed: int) -> None:
    daily = Counter(row.date_utc for row in rows if row.date_utc is not None)
    first, last = min(daily), max(daily)
    span = (last - first).days + 1
    dated = sum(daily.values())

    def emit(handle):
        print("FeedbackLens dataset inspection", file=handle)
        print(f"Sample seed: {seed}", file=handle)
        print(f"Datafiniti review dates (UTC): {first} through {last}", file=handle)
        print(
            f"{dated:,} dated reviews, {len(rows) - dated:,} missing dates, "
            f"{span:,} calendar days, {len(daily):,} days with reviews.",
            file=handle,
        )
        print(f"Reviews per calendar day: {dated / span:.3f}", file=handle)
        print(f"Reviews per day with reviews: {dated / len(daily):.3f}", file=handle)
        ratings = dict(sorted(Counter(row.rating for row in rows).items()))
        print(f"Datafiniti star counts: {json.dumps(ratings)}", file=handle)
        for filename, class_field in FILES.items():
            inspect_file(handle, raw / filename, f"data/raw/{filename}", class_field, seed)
        inspect_file(handle, pool, "data/labelling/pool_to_label.csv", "sentiment_proxy", seed)
        print(
            "\nDatafiniti daily counts (days with zero rows are included)\ndate_utc,reviews",
            file=handle,
        )
        for offset in range(span):
            day = first + timedelta(days=offset)
            print(f"{day},{daily[day]}", file=handle)

    write_atomic(path, emit, replace=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-only", action="store_true", help="Preserve the existing pool.")
    args = parser.parse_args()
    raw = ROOT / "data" / "raw"
    pool = ROOT / "data" / "labelling" / "pool_to_label.csv"
    report = ROOT / "data" / "dataset_report.txt"
    csv.field_size_limit(5_000_000)
    try:
        manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))["files"]
        for filename in FILES:
            if file_hash(raw / filename) != manifest[filename]["sha256"]:
                raise ValueError(f"Checksum mismatch for {filename}.")
        rows = datafiniti_rows(raw, ARCHIVES / "datafiniti.zip")
        if not args.report_only:
            write_pool(pool, select_pool(raw, rows, args.seed))
        write_report(report, raw, pool, rows, args.seed)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(report.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
