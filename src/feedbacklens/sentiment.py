"""Local inference from a declarative, non-executable sentiment artifact."""

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.cleaning import clean_text

LABELS = ("negative", "neutral", "positive")
TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")


@dataclass(frozen=True)
class Prediction:
    sentiment: str
    sentiment_conf: float


@dataclass(frozen=True)
class SentimentModel:
    version: str
    prior: tuple[float, ...]
    vocabulary: dict[str, int]
    idf: tuple[float, ...]
    weights: tuple[tuple[float, ...], ...]
    intercept: tuple[float, ...]

    def predict(self, text: str) -> Prediction:
        scores = self.prior or self._probabilities(text)
        index = max(range(len(LABELS)), key=scores.__getitem__)
        return Prediction(LABELS[index], scores[index])

    def _probabilities(self, text: str) -> tuple[float, ...]:
        tokens = TOKEN_PATTERN.findall(text.lower())
        features = Counter(
            self.vocabulary[term]
            for term in (*tokens, *(f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False)))
            if term in self.vocabulary
        )
        weighted = {i: count * self.idf[i] for i, count in features.items()}
        norm = math.sqrt(sum(value * value for value in weighted.values())) or 1.0
        logits = [
            bias + sum(row[i] * value / norm for i, value in weighted.items())
            for bias, row in zip(self.intercept, self.weights, strict=True)
        ]
        maximum = max(logits)
        exponents = [math.exp(logit - maximum) for logit in logits]
        return tuple(value / sum(exponents) for value in exponents)


def _numbers(values: Any, length: int) -> tuple[float, ...]:
    if not isinstance(values, list) or len(values) != length:
        raise ValueError
    if any(type(value) not in (int, float) or not abs(value) <= 1e100 for value in values):
        raise ValueError
    return tuple(float(value) for value in values)


def load_model(path: Path) -> SentimentModel:
    try:
        with path.open("rb") as stream:
            raw = stream.read(10_000_001)
        if len(raw) > 10_000_000:
            raise ValueError
        artifact = json.loads(raw)
        if artifact["schema"] != 1 or tuple(artifact["labels"]) != LABELS:
            raise ValueError
        kind = artifact["kind"]
        version = f"{kind}:{hashlib.sha256(raw).hexdigest()}"
        if kind == "majority":
            prior = _numbers(artifact["prior"], 3)
            if min(prior) < 0 or not math.isclose(sum(prior), 1):
                raise ValueError
            return SentimentModel(version, prior, {}, (), (), ())
        if kind != "tfidf-logreg":
            raise ValueError
        vocab = artifact["vocabulary"]
        if not isinstance(vocab, dict) or not 1 <= len(vocab) <= 20_000:
            raise ValueError
        size = len(vocab)
        if any(type(value) is not int for value in vocab.values()):
            raise ValueError
        if set(vocab.values()) != set(range(size)):
            raise ValueError
        idf = _numbers(artifact["idf"], size)
        intercept = _numbers(artifact["intercept"], 3)
        weights = tuple(_numbers(row, size) for row in artifact["weights"])
        if len(weights) != 3 or min(idf) <= 0:
            raise ValueError
        return SentimentModel(version, (), vocab, idf, weights, intercept)
    except OSError:
        raise FeedbackLensError("Cannot read the local sentiment model artifact.") from None
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise FeedbackLensError("Invalid or incompatible sentiment model artifact.") from None


def predict_text(model: SentimentModel, text: str) -> Prediction:
    """Clean raw text for individual inference; database rows are already clean."""
    cleaned = clean_text(text)
    if not cleaned:
        raise FeedbackLensError("Sentiment prediction requires nonempty text.")
    return model.predict(cleaned)
