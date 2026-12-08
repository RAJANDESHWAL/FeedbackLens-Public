"""Predict sentiment and stars with the validation-selected local models."""

import argparse
import json
from pathlib import Path

from feedbacklens.complaint_text import prepare_complaint_text

from .review_model_data import (
    SENTIMENT,
    STAR_TO_SENTIMENT,
    sentiment_probabilities,
    star_predictions,
)
from .review_model_evaluate import predict_callable


def predict(models, text):
    selection = json.loads((models / "selection.json").read_text(encoding="utf-8"))
    candidates = {candidate["name"]: candidate for candidate in selection["finalists"]}
    choices = selection["choices"]
    cleaned = prepare_complaint_text(text)
    rating = predict_callable(models, candidates[choices["rating"]])([cleaned])
    sentiment = sentiment_probabilities(rating)
    if choices["sentiment_strategy"] == "dedicated_classifier":
        sentiment = predict_callable(models, candidates[choices["sentiment"]])([cleaned])
    star_index = int(star_predictions(rating)[0])
    sentiment_index = int(sentiment.argmax(1)[0])
    return {
        "predicted_stars": star_index + 1,
        "sentiment_rating_agree": STAR_TO_SENTIMENT[star_index] == sentiment_index,
        "expected_stars": float(rating[0] @ [1, 2, 3, 4, 5]),
        "sentiment": SENTIMENT[sentiment_index],
        "sentiment_probabilities": dict(zip(SENTIMENT, sentiment[0].tolist(), strict=True)),
        "rating_probabilities": rating[0].tolist(),
        "strategy": choices["sentiment_strategy"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.models, args.text), indent=2))
