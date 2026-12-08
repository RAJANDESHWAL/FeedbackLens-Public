"""Commit validation choices, then evaluate fixed finalists on held-out reviews."""

import argparse
import json
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .review_model_data import (
    BINARY,
    Corpus,
    check_disjoint,
    classification,
    save_json,
    score,
    sentiment_probabilities,
    sentiment_target,
)
from .review_model_linear import probabilities


def predict_callable(root, candidate):
    path = root / candidate["artifact"]
    if candidate["family"] == "linear":
        bundle = joblib.load(path)
        return lambda texts: probabilities(bundle, texts)
    from transformers import AutoTokenizer

    from .review_model_bert import MAX_LENGTH, load_bert, model_probabilities

    model = load_bert(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return lambda texts: model_probabilities(model, tokenizer, texts, MAX_LENGTH)


def key(candidate, task):
    metric = candidate["validation"][task]
    return (
        (-metric["mae"], metric["accuracy"])
        if task == "rating"
        else (
            metric["macro_f1"],
            metric["accuracy"],
        )
    )


def evaluate(data, root):
    import torch

    torch.set_num_threads(4)
    corpus = Corpus(data)
    candidates = []
    for folder in ("linear", "bert"):
        report = json.loads((root / folder / "validation.json").read_text(encoding="utf-8"))
        if report["dataset_manifest_sha256"] != corpus.digest:
            raise ValueError("Models and evaluation data have different preparation hashes.")
        for candidate in report["candidates"]:
            candidates.append({**candidate, "artifact": f"{folder}/{candidate['artifact']}"})
    selections = {}
    finalists = []
    for task in ("sentiment", "rating", "binary"):
        for family in ("linear", "distilbert"):
            pool = [row for row in candidates if row["task"] == task and row["family"] == family]
            if pool:
                chosen = max(pool, key=lambda row: key(row, task))
                finalists.append(chosen)
                selections[f"{task}_{family}"] = chosen["name"]
        pool = [row for row in finalists if row["task"] == task]
        selections[task] = max(pool, key=lambda row: key(row, task))["name"]
    rating = next(row for row in finalists if row["name"] == selections["rating"])
    sentiment = next(row for row in finalists if row["name"] == selections["sentiment"])
    selections["sentiment_strategy"] = (
        "rating_probabilities"
        if rating["validation"]["sentiment_from_rating"]["macro_f1"]
        >= sentiment["validation"]["sentiment"]["macro_f1"]
        else "dedicated_classifier"
    )
    save_json(
        root / "selection.json",
        {
            "dataset_sha256": corpus.digest,
            "choices": selections,
            "finalists": finalists,
            "rule": "Validation macro F1 for sentiment and MAE for stars. Test opened afterward.",
        },
    )
    test = corpus.load("datafiniti", "test")
    amazon = corpus.load("amazon_polarity", "test")
    yelp = corpus.load("uci_yelp", "test")
    check_disjoint(
        corpus.load("datafiniti", "train"),
        corpus.load("datafiniti", "validation"),
        test,
        corpus.load("amazon_polarity", "train"),
        corpus.load("amazon_polarity", "validation"),
        amazon,
        yelp,
    )
    results = []
    for candidate in finalists:
        began = time.perf_counter()
        predict = predict_callable(root, candidate)
        load_seconds = time.perf_counter() - began
        actual = amazon if candidate["task"] == "binary" else test
        with threadpool_limits(limits=4):
            pred = predict(actual.text)
            metrics = score(candidate["task"], actual.target, pred)
            yelp_probabilities = predict(yelp.text)
            if candidate["task"] == "rating":
                yelp_probabilities = sentiment_probabilities(yelp_probabilities)
            if candidate["task"] == "binary":
                yelp_score = classification(yelp.target, yelp_probabilities.argmax(1), BINARY)
            else:
                yelp_score = classification(
                    2 * yelp.target, yelp_probabilities.argmax(1), BINARY, indices=[0, 2]
                )
                yelp_score["neutral_predictions"] = int((yelp_probabilities.argmax(1) == 1).sum())
            probe = actual.text[:64]
            predict(probe)
            timings = []
            for _ in range(3):
                started = time.perf_counter()
                predict(probe)
                timings.append(time.perf_counter() - started)
        predicted = (
            pred.argmax(1) if candidate["task"] != "rating" else (pred.cumsum(1) < 0.5).sum(1)
        )
        target = (
            sentiment_target(actual.target) if candidate["task"] == "sentiment" else actual.target
        )
        errors = np.flatnonzero(predicted != target)
        sampled = np.random.default_rng(42).permutation(errors)[:50]
        record = {
            "name": candidate["name"],
            "test": metrics,
            "yelp": yelp_score,
            "cpu_rows_per_second": len(probe) / statistics.median(timings),
            "load_seconds": load_seconds,
            "error_source_rows": [actual.source_rows[i] for i in sampled],
        }
        results.append(record)
        print(candidate["name"], metrics, flush=True)
        np.savez_compressed(
            root / f"{candidate['name']}-test.npz", probabilities=pred, targets=actual.target
        )
    train = corpus.load("datafiniti", "train")
    majority = np.bincount(sentiment_target(train.target)).argmax()
    median = int(np.median(train.target))
    baselines = {
        "sentiment_majority": classification(
            sentiment_target(test.target),
            np.full(len(test.text), majority),
            ("negative", "neutral", "positive"),
        ),
        "rating_constant_median": score(
            "rating", test.target, np.eye(5)[np.full(len(test.text), median)]
        ),
    }
    save_json(
        root / "evaluation.json",
        {
            "results": results,
            "baselines": baselines,
            "hardware": platform.processor(),
            "platform": platform.platform(),
            "threads": 4,
            "versions": {
                name: version(name) for name in ("numpy", "scikit-learn", "torch", "transformers")
            },
            "limitations": (
                "Rating-proxy sentiment; only 16 one-star test reviews; "
                "historical source corpora previously examined."
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/research/review-analytics-v1"))
    parser.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.data, args.models)
