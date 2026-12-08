"""Export the validation-selected trusted local linear pair to portable JSON."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from feedbacklens.review_predictor import classifier

from .review_model_data import Corpus, save_json
from .review_model_linear import probabilities


def export(models, data, out):
    selection = json.loads((models / "selection.json").read_text(encoding="utf-8"))
    corpus = Corpus(data)
    if selection["dataset_sha256"] != corpus.digest:
        raise ValueError("Selected models and prepared dataset do not match.")
    if selection["choices"]["sentiment_strategy"] != "dedicated_classifier":
        raise ValueError("This export expects separate linear sentiment and rating models.")
    candidates = {row["name"]: row for row in selection["finalists"]}
    result = {"schema": "review-linear-v1", "kind": "research", "dataset_sha256": corpus.digest}
    reviews = corpus.load("datafiniti", "test").text
    for task, classes in (("sentiment", 3), ("rating", 5)):
        candidate = candidates[selection["choices"][task]]
        if candidate["family"] != "linear":
            raise ValueError("Only selected Logistic Regression models can use this JSON format.")
        bundle = joblib.load(models / candidate["artifact"])
        estimator = bundle["model"]
        if list(estimator.classes_) != list(range(classes)):
            raise ValueError("Unexpected model class order.")
        word, char = bundle["vectorizers"]
        portable = {
            "blocks": [
                {
                    "kind": kind,
                    "vocab": {k: int(v) for k, v in vectorizer.vocabulary_.items()},
                    "idf": vectorizer.idf_.tolist(),
                }
                for kind, vectorizer in (("word", word), ("char_wb", char))
            ],
            "details": bundle["details"],
            "weights": estimator.coef_.tolist(),
            "bias": estimator.intercept_.tolist(),
            "source_candidate": candidate["name"],
        }
        predictor = classifier(portable, classes)
        np.testing.assert_allclose(
            [predictor.probabilities(text) for text in reviews],
            probabilities(bundle, reviews),
            rtol=1e-8,
            atol=1e-10,
        )
        result[task] = portable
        print(f"{task} parity: {len(reviews):,} prepared texts", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("artifacts/review-analytics-models-v2"))
    parser.add_argument("--data", type=Path, default=Path("data/research/review-analytics-v1"))
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    export(options.models, options.data, options.out)
