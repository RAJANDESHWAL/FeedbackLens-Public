"""Training-only feature fitting and validation selection for review analytics."""

import argparse
import platform
import time
from pathlib import Path

import joblib
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from feedbacklens.review_features import review_details

from .review_model_data import (
    DETAILS,
    Corpus,
    check_disjoint,
    save_json,
    score,
    sentiment_target,
    stratified_cap,
)


def transform(bundle, texts):
    blocks = [vectorizer.transform(texts) for vectorizer in bundle["vectorizers"]]
    if bundle["details"]:
        extracted = (review_details(text) for text in texts)
        blocks.append(csr_matrix([[values[key] * 0.5 for key in DETAILS] for values in extracted]))
    return hstack(blocks).tocsr()


def probabilities(bundle, texts):
    return bundle["model"].predict_proba(transform(bundle, texts))


def train(data, out):
    out.mkdir(parents=True)
    corpus = Corpus(data)
    candidates = []
    save_json(
        out / "protocol.json",
        {
            "seed": 42,
            "data_sha256": corpus.digest,
            "platform": platform.platform(),
            "selection": "sentiment macro-F1 descending; rating MAE ascending; validation only",
            "grid": {"C": [1, 4], "details": [False, True], "weight": [None, "balanced"]},
            "comparison": "Full training and stratified 200-per-target sample at C=1, no details",
        },
    )
    for dataset in ("datafiniti", "amazon_polarity"):
        full = corpus.load(dataset, "train", features=True)
        validation = corpus.load(dataset, "validation", features=True)
        check_disjoint(full, validation)
        tasks = ("sentiment", "rating") if dataset == "datafiniti" else ("binary",)
        for size in ("small", "full"):
            training = (
                full.subset(stratified_cap(full.target, 200, 42)) if size == "small" else full
            )
            started = time.perf_counter()
            vectorizers = [
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=20000),
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=12000
                ),
            ]
            train_blocks = [v.fit_transform(training.text) for v in vectorizers]
            val_blocks = [v.transform(validation.text) for v in vectorizers]
            vector_seconds = time.perf_counter() - started
            for details in (False,) if size == "small" else (False, True):
                x = hstack(
                    train_blocks + ([csr_matrix(training.details * 0.5)] if details else [])
                ).tocsr()
                vx = hstack(
                    val_blocks + ([csr_matrix(validation.details * 0.5)] if details else [])
                ).tocsr()
                for task in tasks:
                    labels = (
                        sentiment_target(training.target)
                        if task == "sentiment"
                        else training.target
                    )
                    for weight in (None,) if size == "small" else (None, "balanced"):
                        for c in (1,) if size == "small" else (1, 4):
                            name = f"{dataset}-{task}-{size}-details{int(details)}-{weight}-C{c}"
                            began = time.perf_counter()
                            with threadpool_limits(limits=2):
                                model = LogisticRegression(C=c, class_weight=weight, max_iter=600)
                                model.fit(x, labels)
                                pred = model.predict_proba(vx)
                            seconds = time.perf_counter() - began
                            if model.n_iter_.max() >= 600:
                                raise RuntimeError(f"Optimizer did not converge: {name}")
                            bundle = {
                                "model": model,
                                "vectorizers": vectorizers,
                                "details": details,
                                "task": task,
                            }
                            artifact = out / f"{name}.joblib"
                            joblib.dump(bundle, artifact, compress=3)
                            measured = score(task, validation.target, pred)
                            record = {
                                "name": name,
                                "family": "linear",
                                "task": task,
                                "dataset": dataset,
                                "artifact": artifact.name,
                                "training_rows": len(training.text),
                                "validation": measured,
                                "seconds": seconds,
                                "vectorizer_seconds": vector_seconds,
                                "bytes": artifact.stat().st_size,
                            }
                            candidates.append(record)
                            print(
                                name,
                                measured.get(
                                    "rating", measured.get("sentiment", measured.get("binary"))
                                ),
                                flush=True,
                            )
    save_json(
        out / "validation.json",
        {"dataset_manifest_sha256": corpus.digest, "candidates": candidates},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/research/review-analytics-v1"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.data, args.out)
