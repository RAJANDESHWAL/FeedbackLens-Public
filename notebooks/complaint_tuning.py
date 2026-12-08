"""Tune complaint classifiers on the existing grouped benchmark."""

import argparse
import json
import os
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from torch import nn

from feedbacklens.complaints import ANALYZERS
from feedbacklens.errors import FeedbackLensError

from .complaint_experiment import (
    LABEL_COUNT,
    LABELS,
    RESOLVED,
    SEED,
    evaluate,
    reviewed_data,
    split_rows,
    target,
    texts,
    tune_thresholds,
)
from .sentiment_data import file_hash

CPU_THREADS = 4
THRESHOLDS = (0.025, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8)
REFERENCE_MODELS = ("logreg-word-char-balanced", "distilbert")


@dataclass
class Trial:
    settings: dict
    predict: Callable
    fit_seconds: float
    model_payload_bytes: int


def features(x_train):
    vectorizers = [
        TfidfVectorizer(analyzer=ANALYZERS[kind], max_features=12_000, min_df=2)
        for kind in ("word", "char")
    ]
    train = hstack([vectorizer.fit_transform(x_train) for vectorizer in vectorizers], format="csr")

    def transform(items):
        return hstack([v.transform(items) for v in vectorizers], format="csr")

    payload_bytes = len(
        json.dumps(
            [
                {
                    "vocabulary": {term: int(index) for term, index in v.vocabulary_.items()},
                    "idf": v.idf_.tolist(),
                }
                for v in vectorizers
            ],
            separators=(",", ":"),
        ).encode()
    )
    return train, transform, payload_bytes


def binary_models(factory, size_of, train, targets, active):
    started = time.perf_counter()
    estimators = [
        factory(i).fit(train, targets[:, i]) if enabled else None
        for i, enabled in enumerate(active)
    ]

    def predict(matrix):
        scores = np.zeros((matrix.shape[0], LABEL_COUNT))
        for i, estimator in enumerate(estimators):
            if estimator is not None:
                scores[:, i] = estimator.predict_proba(matrix)[:, 1]
        return scores

    fit_seconds = time.perf_counter() - started
    size = sum(size_of(estimator) for estimator in estimators if estimator is not None)
    return predict, fit_seconds, size


def logistic_trials(train, targets, active):
    for c, weighted in product((0.25, 1.0, 3.0, 10.0, 30.0), (True, False)):
        settings = {"C": c, "class_weight": "balanced" if weighted else None}
        predict, elapsed, size = binary_models(
            lambda _, settings=settings: LogisticRegression(**settings, max_iter=400),
            lambda estimator: estimator.coef_.nbytes + estimator.intercept_.nbytes,
            train,
            targets,
            active,
        )
        yield Trial(settings, predict, elapsed, size)


def fit_xgboost(train, targets, active, seed, settings):
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise FeedbackLensError(
            'Install the complaint tuning extra with pip install -e ".[research,complaint-tuning]".'
        ) from error

    counts = targets.sum(axis=0)
    imbalance = (len(targets) - counts) / np.maximum(counts, 1)

    def classifier(i):
        return XGBClassifier(
            max_depth=settings["max_depth"],
            n_estimators=settings["n_estimators"],
            learning_rate=settings["learning_rate"],
            scale_pos_weight=float(imbalance[i] ** settings["positive_weight_power"]),
            objective="binary:logistic",
            tree_method="hist",
            subsample=0.9,
            colsample_bytree=0.8,
            max_bin=64,
            random_state=seed,
            n_jobs=CPU_THREADS,
        )

    predict, elapsed, size = binary_models(
        classifier,
        lambda estimator: len(estimator.get_booster().save_raw(raw_format="ubj")),
        train,
        targets,
        active,
    )
    return Trial(settings, predict, elapsed, size)


def xgboost_trials(train, targets, active, seed):
    for depth, schedule, weight_power in product((2, 4), ((120, 0.1), (240, 0.05)), (0.0, 0.5)):
        rounds, learning_rate = schedule
        yield fit_xgboost(
            train,
            targets,
            active,
            seed,
            {
                "max_depth": depth,
                "n_estimators": rounds,
                "learning_rate": learning_rate,
                "positive_weight_power": weight_power,
            },
        )


class ComplaintANN(nn.Module):
    def __init__(self, input_size, widths, dropout):
        super().__init__()
        layers = []
        for width in widths:
            layers.extend((nn.Linear(input_size, width), nn.ReLU(), nn.Dropout(dropout)))
            input_size = width
        self.network = nn.Sequential(*layers, nn.Linear(input_size, LABEL_COUNT))

    def forward(self, features):
        return self.network(features)


def fit_ann(train, targets, mask, settings, seed):
    started = time.perf_counter()
    torch.manual_seed(seed)
    model = ComplaintANN(train.shape[1], settings["widths"], settings["dropout"])
    positive_counts = targets.sum(0)
    imbalance = (len(targets) - positive_counts) / positive_counts.clamp_min(1)
    weights = imbalance.clamp_min(1).pow(settings["positive_weight_power"])[mask]
    loss = nn.BCEWithLogitsLoss(pos_weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    for _ in range(settings["epochs"]):
        for indices in torch.randperm(len(targets)).split(32):
            optimizer.zero_grad(set_to_none=True)
            error = loss(model(train[indices])[:, mask], targets[indices][:, mask])
            error.backward()
            optimizer.step()
    model.eval()
    fit_seconds = time.perf_counter() - started

    @torch.inference_mode()
    def predict(matrix):
        batches = [
            model(torch.from_numpy(matrix[i : i + 128].toarray().astype(np.float32))).sigmoid()
            for i in range(0, matrix.shape[0], 128)
        ]
        scores = torch.cat(batches)
        scores[:, ~mask] = 0
        return scores.numpy()

    size = sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values())
    return Trial(settings, predict, fit_seconds, size)


def ann_trials(train, targets, active, seed):
    inputs = torch.from_numpy(train.toarray().astype(np.float32))
    labels = torch.from_numpy(targets).float()
    mask = torch.tensor(active)
    for widths, schedule, weight_power in product(
        ((64,), (128, 64)),
        ((0.15, 0.001, 20), (0.35, 0.001, 35), (0.25, 0.003, 20)),
        (0.0, 0.5),
    ):
        dropout, learning_rate, epochs = schedule
        yield fit_ann(
            inputs,
            labels,
            mask,
            {
                "widths": widths,
                "dropout": dropout,
                "learning_rate": learning_rate,
                "epochs": epochs,
                "positive_weight_power": weight_power,
            },
            seed,
        )


def cluster_trials(train, targets, active, seed):
    # Discover clusters from text first, then use only training labels to interpret them.
    started = time.perf_counter()
    projection = TruncatedSVD(n_components=min(64, min(train.shape) - 1), random_state=seed)
    embedded = normalize(projection.fit_transform(train))
    projection_seconds = time.perf_counter() - started
    prevalence = targets.mean(axis=0)
    for k in (8, 20, 40, 80):
        if k >= len(targets):
            continue
        started = time.perf_counter()
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(embedded)
        fit_seconds = projection_seconds + time.perf_counter() - started
        counts = np.bincount(model.labels_, minlength=k)[:, None]
        totals = np.zeros((k, LABEL_COUNT))
        np.add.at(totals, model.labels_, targets)
        for neighbors, smoothing in product((1, 3), (0.5, 3.0)):
            label_rates = (totals + smoothing * prevalence) / (counts + smoothing)
            label_rates[:, np.logical_not(active)] = 0

            def predict(matrix, model=model, rates=label_rates, neighbors=neighbors):
                distances = model.transform(normalize(projection.transform(matrix)))
                nearest = np.argsort(distances, axis=1)[:, :neighbors]
                selected = np.take_along_axis(distances, nearest, axis=1)
                weights = np.exp(-(selected - selected[:, :1]) / 0.35)
                weights /= weights.sum(axis=1, keepdims=True)
                return (rates[nearest] * weights[:, :, None]).sum(axis=1)

            yield Trial(
                {
                    "clusters": k,
                    "neighbors": neighbors,
                    "smoothing": smoothing,
                    "svd_components": projection.n_components,
                },
                predict,
                fit_seconds,
                projection.components_.nbytes + model.cluster_centers_.nbytes + label_rates.nbytes,
            )


def select(trials, matrix, rows, resolved_mask, targets, active):
    best, best_key, records = None, (-1.0, -1.0), []
    for trial in trials:
        scores = trial.predict(matrix)
        thresholds = tune_thresholds(scores[resolved_mask], targets, active, THRESHOLDS)
        validation = evaluate(scores, rows, thresholds)
        key = (validation["macro_f1"], validation["micro_f1"])
        records.append({"settings": trial.settings, "macro_f1": key[0], "micro_f1": key[1]})
        if key > best_key:
            best = (trial, thresholds, validation)
            best_key = key
    if best is None:
        raise FeedbackLensError("No eligible trials were available for this model family.")
    return *best, records


def read_reference(path, source_hash, split_ids):
    if path is None:
        return {}
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference["source_sha256"] != source_hash or any(
        reference["splits"][name]["ids"] != ids for name, ids in split_ids.items()
    ):
        raise FeedbackLensError("The reference report uses different source data or split IDs.")
    return {name: reference["models"][name] for name in REFERENCE_MODELS}


def run(rows, *, source, output, seed, ai_annotated, reference_path=None, remaining=0):
    if output.exists():
        raise FeedbackLensError("Choose a new path for the tuning report.")
    parts, _ = split_rows(rows, seed)
    split_ids = {name: [row.row_id for row in part] for name, part in parts.items()}
    source_hash = file_hash(source)
    reference = read_reference(reference_path, source_hash, split_ids)
    train_rows = [row for row in parts["train"] if row.status in RESOLVED]
    train_y = target(train_rows)
    active = tuple(
        bool(count >= (3 if ai_annotated else 1) and count < len(train_y))
        for count in train_y.sum(axis=0)
    )
    if not any(active):
        raise FeedbackLensError("Training split has no variable complaint labels.")
    validation, test = parts["validation"], parts["test"]
    val_mask = np.array([row.status in RESOLVED for row in validation])
    val_y = target([row for row in validation if row.status in RESOLVED])
    torch.set_num_threads(CPU_THREADS)
    started = time.perf_counter()
    train, transform, tfidf_payload_bytes = features(texts(train_rows))
    tfidf_seconds = time.perf_counter() - started
    val_text = texts(validation)
    val_x = transform(val_text)
    families = {
        "logistic": logistic_trials(train, train_y, active),
        "xgboost": xgboost_trials(train, train_y, active, seed),
        "ann": ann_trials(train, train_y, active, seed),
        "clustering": cluster_trials(train, train_y, active, seed),
    }
    finalists = {}
    with threadpool_limits(limits=CPU_THREADS):
        for name, trials in families.items():
            print(f"Tuning {name} on validation data", flush=True)
            finalists[name] = select(trials, val_x, validation, val_mask, val_y, active)
        selected = max(
            finalists,
            key=lambda name: (finalists[name][2]["macro_f1"], finalists[name][2]["micro_f1"]),
        )
        test_x = transform(texts(test))
        models = {}
        for name, (trial, thresholds, val_metrics, records) in finalists.items():
            timings = []
            for _ in range(7):
                start = time.perf_counter()
                trial.predict(transform(val_text))
                timings.append(time.perf_counter() - start)
            models[name] = {
                "selected_settings": trial.settings,
                "trials": records,
                "thresholds": thresholds,
                "validation": val_metrics,
                "test": evaluate(trial.predict(test_x), test, thresholds),
                "fit_seconds_excluding_tfidf": trial.fit_seconds,
                "model_payload_bytes_excluding_tfidf": trial.model_payload_bytes,
                "cpu_validation_reviews_per_second": len(val_text) / median(timings),
            }
    report = {
        "provenance": "agreement with direct AI annotations" if ai_annotated else "reviewed CSV",
        "evaluation_note": (
            "Settings and thresholds were selected on validation macro F1. The historical test "
            "partition is reused for comparison and has already been examined in prior work."
        ),
        "source_sha256": source_hash,
        "seed": seed,
        "splits": split_ids,
        "train_resolved": len(train_rows),
        "unreviewed_rows_excluded": remaining,
        "inactive_labels": [
            label for label, enabled in zip(LABELS, active, strict=True) if not enabled
        ],
        "shared_tfidf": {
            "features": train.shape[1],
            "payload_bytes": tfidf_payload_bytes,
            "fit_seconds": tfidf_seconds,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_threads": CPU_THREADS,
            "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
            **{package: version(package) for package in ("scikit-learn", "xgboost", "torch")},
        },
        "validation_selected_family": selected,
        "models": models,
        "historical_reference_models": reference,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--ai-annotated", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        rows, remaining = reviewed_data(
            args.annotations, ai_annotated=args.ai_annotated, allow_partial=args.allow_partial
        )
        report = run(
            rows,
            source=args.annotations,
            output=args.out,
            seed=args.seed,
            ai_annotated=args.ai_annotated,
            reference_path=args.reference,
            remaining=remaining,
        )
    except (FeedbackLensError, OSError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "report": str(args.out),
                "validation_selected_family": report["validation_selected_family"],
                "test_macro_f1": {
                    name: result["test"]["macro_f1"] for name, result in report["models"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
