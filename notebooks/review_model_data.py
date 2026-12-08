"""Verified inputs and shared scoring rules for the review model benchmark."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from feedbacklens.review_features import review_details

from .sentiment_data import file_hash

SENTIMENT = ("negative", "neutral", "positive")
STARS = (1, 2, 3, 4, 5)
BINARY = ("negative", "positive")
STAR_TO_SENTIMENT = (0, 0, 1, 2, 2)
DETAILS = tuple(review_details(""))


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


@dataclass
class Split:
    text: list[str]
    target: np.ndarray
    details: np.ndarray | None
    duplicate_groups: set[str]
    products: set[str]
    source_rows: list[int]

    def subset(self, indices):
        return Split(
            [self.text[i] for i in indices],
            self.target[indices],
            self.details[indices] if self.details is not None else None,
            self.duplicate_groups,
            self.products,
            [self.source_rows[i] for i in indices],
        )


class Corpus:
    def __init__(self, root: Path):
        self.root = root
        manifest = root / "manifest.json"
        self.digest = file_hash(manifest)
        self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            self.manifest["schema"] != "review-analytics-v1"
            or tuple(self.manifest["model_inputs"]["optional_review_details"]) != DETAILS
        ):
            raise ValueError("Unsupported review dataset or feature schema.")

    def load(self, dataset, split, *, features=False):
        name = f"{dataset}/{split}.csv"
        path = self.root / name
        spec = self.manifest["files"][name]
        if file_hash(path) != spec["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")
        text, target, details, refs = [], [], [], []
        groups, products = set(), set()
        rated = dataset == "datafiniti"
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if rated:
                    label = STARS.index(int(row["rating"]))
                    assert row["sentiment"] == SENTIMENT[STAR_TO_SENTIMENT[label]]
                else:
                    if row["rating"]:
                        raise ValueError(f"Unexpected star rating in binary dataset: {name}")
                    label = BINARY.index(row["sentiment"])
                if not row["text"].strip() or row["duplicate_group"] in groups:
                    raise ValueError(f"Empty text or repeated duplicate group in {name}.")
                groups.add(row["duplicate_group"])
                products.update(value for value in row["product_ids"].split("|") if value)
                text.append(row["text"])
                target.append(label)
                refs.append(int(row["source_row"]))
                if features:
                    details.append([float(row[key]) for key in DETAILS])
        matrix = np.array(details, dtype=np.float64) if features else None
        if matrix is not None and not np.all((matrix >= 0) & (matrix <= 1)):
            raise ValueError(f"Invalid engineered features in {name}.")
        if len(text) != spec["rows"] or set(target) != set(range(5 if rated else 2)):
            raise ValueError(f"Unexpected row count or labels in {name}.")
        return Split(text, np.array(target), matrix, groups, products, refs)


def check_disjoint(*splits):
    products, groups = set(), set()
    for split in splits:
        if products & split.products or groups & split.duplicate_groups:
            raise ValueError("Product or duplicate group overlaps benchmark partitions.")
        products.update(split.products)
        groups.update(split.duplicate_groups)


def stratified_cap(labels, cap, seed):
    rng = np.random.default_rng(seed)
    return np.sort(
        np.concatenate(
            [rng.permutation(np.flatnonzero(labels == label))[:cap] for label in np.unique(labels)]
        )
    )


def sentiment_target(stars):
    return np.asarray(STAR_TO_SENTIMENT)[stars]


def sentiment_probabilities(star_probabilities):
    return np.column_stack(
        (
            star_probabilities[:, :2].sum(axis=1),
            star_probabilities[:, 2],
            star_probabilities[:, 3:].sum(axis=1),
        )
    )


def star_predictions(probabilities):
    # The posterior median minimizes expected absolute error for ordered stars.
    return (probabilities.cumsum(axis=1) < 0.5).sum(axis=1)


def classification(actual, predicted, labels, *, indices=None):
    classes = list(range(len(labels))) if indices is None else indices
    report = classification_report(
        actual,
        predicted,
        labels=classes,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(np.mean(actual == predicted)),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {name: report[str(name)] for name in labels},
        "confusion_matrix": confusion_matrix(actual, predicted).tolist()
        if indices is not None
        else confusion_matrix(actual, predicted, labels=classes).tolist(),
    }


def score(task, actual, probabilities):
    if task == "sentiment":
        return {
            "sentiment": classification(
                sentiment_target(actual), probabilities.argmax(1), SENTIMENT
            )
        }
    if task == "binary":
        return {"binary": classification(actual, probabilities.argmax(1), BINARY)}
    stars = star_predictions(probabilities)
    error = np.abs(actual - stars)
    rating = classification(actual, stars, tuple(str(star) for star in STARS))
    rating.update(mae=float(error.mean()), within_one=float(np.mean(error <= 1)))
    return {
        "rating": rating,
        "sentiment_from_rating": classification(
            sentiment_target(actual),
            sentiment_probabilities(probabilities).argmax(1),
            SENTIMENT,
        ),
    }
