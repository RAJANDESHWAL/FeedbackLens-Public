"""Prepare reviewed FeedbackLens research datasets and write a local manifest."""

import argparse
import csv
import json
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

from feedbacklens.ingest.cleaning import clean_text
from notebooks.sentiment_data import (
    DATAFINITI_CSV,
    DATAFINITI_SHA,
    DATAFINITI_URL,
    LABELS,
    UCI_SHA,
    UCI_URL,
    download,
    file_hash,
    read_reviews,
    read_yelp,
)
from notebooks.stream_amazon_polarity import REVISION, stream_sample

ROOT = Path(__file__).resolve().parent
ARCHIVES = ROOT / "data" / "research"
SOURCES = ("datafiniti", "uci-yelp", "amazon-polarity", "20newsgroups")
NEWSGROUPS_URL = "https://archive.ics.uci.edu/static/public/113/twenty+newsgroups.zip"
NEWSGROUPS_SHA = "cfbb360d6c1e55c06d33a4c5da0789a93b78db74833a70be8ff2e133cc4e6a6e"


def write_atomic(path: Path, write, *, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False
        ) as handle:
            tmp = Path(handle.name)
            write(handle)
        if replace:
            tmp.replace(path)
        else:
            tmp.rename(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def export_rows(path: Path, examples: Iterable, *, include_products: bool) -> Counter[str]:
    counts: Counter[str] = Counter()

    def emit(handle):
        writer = csv.writer(handle)
        fields = ["source_row", "text", "sentiment"]
        writer.writerow([*fields, "product_ids"] if include_products else fields)
        for row in examples:
            sentiment = LABELS[row.label]
            record = [row.row, row.text, sentiment]
            writer.writerow([*record, "|".join(row.products)] if include_products else record)
            counts[sentiment] += 1
        if not counts:
            raise ValueError("Source contains no usable reviews.")

    write_atomic(path, emit)
    return counts


def tasks(sources: list[str]):
    if "datafiniti" in sources:
        yield (
            "datafiniti/reviews.csv",
            {
                "source": "https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products",
                "version": "Kaggle v5",
                "archive_member": DATAFINITI_CSV,
                "source_sha256": DATAFINITI_SHA,
                "license": "CC BY-NC-SA 4.0",
                "purpose": "Three-class rating proxy corpus for the product-disjoint benchmark.",
            },
            lambda path: export_rows(
                path,
                read_reviews(download(DATAFINITI_URL, ARCHIVES / "datafiniti.zip", DATAFINITI_SHA)),
                include_products=True,
            ),
        )
    if "uci-yelp" in sources:
        yield (
            "uci_yelp/reviews.csv",
            {
                "source": "https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences",
                "version": "UCI 331, Yelp subset",
                "source_sha256": UCI_SHA,
                "license": "CC BY 4.0",
                "purpose": "Binary out-of-domain evaluation corpus.",
            },
            lambda path: export_rows(
                path,
                read_yelp(download(UCI_URL, ARCHIVES / "uci-331.zip", UCI_SHA)),
                include_products=False,
            ),
        )
    if "amazon-polarity" in sources:
        for split, count in (("train", 50_000), ("test", 10_000)):
            yield (
                f"amazon_polarity/{split}.csv",
                {
                    "source": "https://huggingface.co/datasets/fancyzhx/amazon_polarity",
                    "revision": REVISION,
                    "split": split,
                    "requested_rows": count,
                    "license": "Apache-2.0 (Hugging Face dataset card)",
                    "purpose": "Optional binary sample. Excluded from Part 2 training.",
                },
                lambda path, split=split, count=count: stream_sample(path, split, count),
            )
    if "20newsgroups" in sources:
        yield (
            "20newsgroups/all.csv",
            {
                "source": "https://doi.org/10.24432/C5C323",
                "version": "UCI 113, full 20_newsgroups.tar.gz",
                "source_sha256": NEWSGROUPS_SHA,
                "license": "CC BY 4.0 (UCI dataset record)",
                "class_column": "topic",
                "purpose": "Known-topic corpus for a topic modelling sanity check.",
            },
            export_newsgroups,
        )


def export_newsgroups(path: Path) -> Counter[str]:
    archive = download(NEWSGROUPS_URL, ARCHIVES / "uci-113.zip", NEWSGROUPS_SHA)
    counts: Counter[str] = Counter()

    def emit(handle):
        writer = csv.writer(handle)
        writer.writerow(["source_id", "topic", "text"])
        with ZipFile(archive) as bundle, bundle.open("20_newsgroups.tar.gz") as compressed:
            with open_tar(fileobj=compressed, mode="r|gz") as posts:
                for post in posts:
                    parts = post.name.split("/")
                    if not post.isfile() or len(parts) != 3 or parts[0] != "20_newsgroups":
                        continue
                    payload = posts.extractfile(post)
                    if payload is None:
                        continue
                    with payload:
                        lines = payload.read().decode("latin-1").splitlines()
                    separator = next((i for i, line in enumerate(lines) if not line.strip()), 0)
                    if separator and ":" in lines[0]:
                        lines = lines[separator + 1 :]
                    signature = next(
                        (i for i, line in enumerate(lines) if line.strip() == "--"), len(lines)
                    )
                    text = clean_text(
                        " ".join(
                            line for line in lines[:signature] if not line.lstrip().startswith(">")
                        )
                    )
                    if text:
                        topic, identifier = parts[1:]
                        writer.writerow([f"{topic}/{identifier}", topic, text])
                        counts[topic] += 1
        if len(counts) != 20:
            raise ValueError("Expected 20 nonempty topic classes in the UCI archive.")

    write_atomic(path, emit)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--dataset", action="append", choices=SOURCES, help="Repeat to select sources."
    )
    args = parser.parse_args()
    output = args.out
    manifest_path = output / "manifest.json"
    manifest = {"schema": 1, "files": {}}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["schema"] != 1 or not isinstance(manifest["files"], dict):
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError):
            parser.error(f"Unrecognized manifest at {manifest_path}. Choose another --out path.")
    files = manifest["files"]

    failed = False
    for name, provenance, export in tasks(args.dataset or list(SOURCES)):
        target = output / name
        try:
            if target.exists():
                previous = files.get(name, {})
                if (
                    not isinstance(previous, dict)
                    or not all(previous.get(key) == value for key, value in provenance.items())
                    or previous.get("sha256") != file_hash(target)
                ):
                    raise ValueError(
                        "Existing file has no matching manifest entry. Choose another --out."
                    )
                print(f"Verified {target} ({previous['rows']:,} rows)")
                continue
            counts = export(target)
            files[name] = {
                **provenance,
                "rows": sum(counts.values()),
                "label_counts": dict(counts),
                "sha256": file_hash(target),
            }
            write_atomic(
                manifest_path,
                lambda handle: json.dump(manifest, handle, indent=2),
                replace=True,
            )
            print(f"Saved {target} ({files[name]['rows']:,} rows)")
        except Exception as error:
            print(f"{name}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
