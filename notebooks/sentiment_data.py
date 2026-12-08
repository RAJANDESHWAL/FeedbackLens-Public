"""Download fixed research inputs and prepare duplicate-aware partitions."""

import csv
import hashlib
import io
import math
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from shutil import copyfileobj
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile

from feedbacklens.ingest.cleaning import clean_text

DATAFINITI_CSV = "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv"
DATAFINITI_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "datafiniti/consumer-reviews-of-amazon-products?" + urlencode({"datasetVersionNumber": 5})
)
DATAFINITI_SHA = "404200e6f89a05d4dab6c969f83f798fb788d47050d7d7ba97cdfae8041243db"
UCI_URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
UCI_SHA = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
DISTILBERT_ID = "distilbert/distilbert-base-uncased"
DISTILBERT_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
LABELS = ("negative", "neutral", "positive")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url: str, path: Path, digest: str | None = None) -> Path:
    if path.is_file():
        if digest and file_hash(path) != digest:
            raise ValueError(f"Checksum mismatch for {path}. Replace the file before retrying.")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temp = Path(output.name)
            with urlopen(url, timeout=90) as response:
                copyfileobj(response, output)
        if digest and file_hash(temp) != digest:
            raise ValueError(f"Checksum mismatch downloading {path.name}.")
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return path


def get_inputs(root: Path) -> tuple[Path, Path]:
    return (
        download(DATAFINITI_URL, root / "datafiniti.zip", DATAFINITI_SHA),
        download(UCI_URL, root / "uci-331.zip", UCI_SHA),
    )


@dataclass(frozen=True)
class Example:
    row: int
    text: str
    label: int
    products: tuple[str, ...]


def read_reviews(path: Path) -> list[Example]:
    rows = []
    with ZipFile(path) as archive, archive.open(DATAFINITI_CSV) as raw:
        for number, row in enumerate(
            csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")), 2
        ):
            rating = row["reviews.rating"]
            text = clean_text(unescape(row["reviews.text"]))
            products = tuple(sorted(set(re.findall(r"\b[A-Z0-9]{10}\b", row["asins"].upper()))))
            if rating in {"1", "2", "3", "4", "5"} and text and products:
                rows.append(
                    Example(
                        number,
                        text,
                        0 if rating in {"1", "2"} else 1 if rating == "3" else 2,
                        products,
                    )
                )
    return rows


def read_yelp(path: Path) -> list[Example]:
    with ZipFile(path) as archive:
        raw = archive.read("sentiment labelled sentences/yelp_labelled.txt")
    rows = [line.rsplit("\t", 1) for line in raw.decode("utf-8-sig").split("\n") if line.strip()]
    return [
        Example(i, clean_text(text), 2 * int(label.strip()), ())
        for i, (text, label) in enumerate(rows, 1)
    ]


class Groups:
    def __init__(self, size: int):
        self.parents = list(range(size))

    def root(self, i: int) -> int:
        while self.parents[i] != i:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return i

    def join(self, a: int, b: int) -> None:
        a, b = self.root(a), self.root(b)
        self.parents[max(a, b)] = min(a, b)


def duplicate_groups(rows: list[Example], threshold: float = 0.85) -> list[int]:
    """Exact text and token-set Jaccard with lossless prefix candidate filtering."""
    groups = Groups(len(rows))
    seen = {}
    word_sets = {}
    frequencies = Counter()
    for i, row in enumerate(rows):
        key = row.text.casefold()
        if key in seen:
            groups.join(i, seen[key])
            continue
        seen[key] = i
        words = set(re.findall(r"\w+", re.sub(r"\[(email|phone)\]", "", key)))
        if len(words) >= 5:
            word_sets[i] = words
            frequencies.update(words)
    prefixes = defaultdict(list)
    for i, words in word_sets.items():
        ordered = sorted(words, key=lambda word: (frequencies[word], word))
        minimum = math.ceil(threshold * len(words))
        prefix = ordered[: len(words) - minimum + 1]
        for j in {j for word in prefix for j in prefixes[word]}:
            previous = word_sets[j]
            if minimum <= len(previous) <= len(words) / threshold:
                common = len(previous & words)
                if common / (len(previous) + len(words) - common) >= threshold:
                    groups.join(i, j)
        for word in prefix:
            prefixes[word].append(i)
    return [groups.root(i) for i in range(len(rows))]


def prepare(amazon: list[Example], yelp: list[Example], seed: int, cap: int, eval_cap: int = 450):
    import numpy as np

    all_rows = amazon + yelp
    duplicates = duplicate_groups(all_rows)
    product_groups = Groups(len(amazon))
    seen = {}
    for i, row in enumerate(amazon):
        for asin in row.products:
            product_groups.join(i, seen.setdefault(asin, i))
    product_ids = [product_groups.root(i) for i in range(len(amazon))] + [-1] * len(yelp)
    members = defaultdict(list)
    for i, group in enumerate(duplicates):
        members[group].append(i)
    buckets = defaultdict(list)
    cross_product = conflicts = 0
    for indices in members.values():
        mixed_products = len({product_ids[i] for i in indices}) > 1
        mixed_labels = len({all_rows[i].label for i in indices}) > 1
        cross_product += mixed_products
        conflicts += mixed_labels
        if not (mixed_products or mixed_labels):
            i = indices[0]
            buckets[product_ids[i]].append(all_rows[i])

    # Use only product and proxy-label counts to stratify before any model is fitted.
    external = buckets.pop(-1)
    groups = sorted(buckets)
    counts = np.array(
        [
            [sum(row.label == label for row in buckets[group]) for label in range(3)]
            for group in groups
        ]
    )
    rng = np.random.default_rng(seed)
    proportions = np.array([0.6, 0.2, 0.2])
    targets = proportions[:, None] * counts.sum(axis=0)
    best_loss = float("inf")
    for _ in range(5000):
        assignment = rng.choice(3, size=len(groups), p=proportions)
        actual = np.array([counts[assignment == i].sum(axis=0) for i in range(3)])
        loss = float(np.square((actual - targets) / targets).sum())
        if loss < best_loss and np.min(actual) > 0:
            best_loss = loss
            best_assignment = assignment
    if not math.isfinite(best_loss):
        raise ValueError("Could not form three product-disjoint partitions with all labels.")

    selected = {}
    available_counts = {}
    for index, partition in enumerate(("train", "validation", "test")):
        labels = defaultdict(list)
        for role, group in zip(best_assignment, groups, strict=True):
            if role == index:
                for row in buckets[group]:
                    labels[row.label].append(row)
        available_counts[partition] = {LABELS[label]: len(rows) for label, rows in labels.items()}
        selected[partition] = [
            rows[int(i)]
            for label, rows in sorted(labels.items())
            for i in rng.permutation(len(rows))[: cap if partition == "train" else eval_cap]
        ]
    selected["yelp"] = external
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not {a for row in selected[left] for a in row.products}.intersection(
            a for row in selected[right] for a in row.products
        )
    summary = {
        "raw_eligible": {"amazon": len(amazon), "yelp": len(yelp)},
        "cross_product_or_source_duplicate_groups_removed": cross_product,
        "conflicting_label_groups_removed": conflicts,
        "product_components": len(groups),
        "available_counts_before_caps": available_counts,
        "label_counts": {
            name: dict(Counter(LABELS[row.label] for row in rows))
            for name, rows in selected.items()
        },
    }
    return selected, summary
