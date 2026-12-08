"""Local inference from declarative sentiment and rating models."""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from typing import Any

from feedbacklens.complaint_text import prepare_complaint_text
from feedbacklens.errors import FeedbackLensError
from feedbacklens.review_features import review_details
from feedbacklens.sentiment import LABELS, TOKEN_PATTERN

RATING_LABELS = ("negative", "negative", "neutral", "positive", "positive")


def word_ngrams(text: str) -> Iterator[str]:
    words = TOKEN_PATTERN.findall(text.lower())
    yield from words
    yield from (f"{a} {b}" for a, b in zip(words, words[1:], strict=False))


def char_ngrams(text: str) -> Iterator[str]:
    for token in text.lower().split():
        padded = f" {token} "
        for width in (3, 4, 5):
            for offset in range(max(1, len(padded) - width + 1)):
                yield padded[offset : offset + width]
            if width >= len(padded):
                break


@dataclass(frozen=True)
class Tfidf:
    kind: str
    vocab: dict[str, int]
    idf: tuple[float, ...]

    def encode(self, text: str) -> dict[int, float]:
        tokens = word_ngrams(text) if self.kind == "word" else char_ngrams(text)
        counts = Counter(self.vocab[t] for t in tokens if t in self.vocab)
        weights = {i: count * self.idf[i] for i, count in counts.items()}
        norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
        return {i: value / norm for i, value in weights.items()}


@dataclass(frozen=True)
class Classifier:
    blocks: tuple[Tfidf, ...]
    details: bool
    weights: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]

    def probabilities(self, text: str) -> tuple[float, ...]:
        features: dict[int, float] = {}
        offset = 0
        for block in self.blocks:
            features.update({offset + i: value for i, value in block.encode(text).items()})
            offset += len(block.idf)
        if self.details:
            features.update(
                {offset + i: v * 0.5 for i, v in enumerate(review_details(text).values())}
            )
        logits = [
            bias + sum(weights[i] * value for i, value in features.items())
            for bias, weights in zip(self.bias, self.weights, strict=True)
        ]
        peak = max(logits)
        exponentials = [math.exp(value - peak) for value in logits]
        total = sum(exponentials)
        return tuple(value / total for value in exponentials)


@dataclass(frozen=True)
class ReviewPrediction:
    sentiment: str
    sentiment_confidence: float
    predicted_stars: int | None
    sentiment_rating_agree: bool | None


@dataclass(frozen=True)
class ReviewModel:
    version: str
    name: str
    sentiment: Classifier
    rating: Classifier
    synthetic: bool

    def predict(self, text: str, *, with_rating: bool = True) -> ReviewPrediction:
        clean = prepare_complaint_text(text)
        sentiment = self.sentiment.probabilities(clean)
        label = max(range(len(LABELS)), key=sentiment.__getitem__)
        stars, agree = None, None
        if with_rating:
            probabilities = self.rating.probabilities(clean)
            index = sum(total < 0.5 for total in accumulate(probabilities))
            stars = index + 1
            agree = RATING_LABELS[index] == LABELS[label]
        return ReviewPrediction(LABELS[label], sentiment[label], stars, agree)


def numbers(items: Any, count: int) -> tuple[float, ...]:
    if not isinstance(items, list) or len(items) != count:
        raise ValueError
    if any(type(value) not in (int, float) or not abs(value) <= 1e10 for value in items):
        raise ValueError
    return tuple(float(value) for value in items)


def classifier(data: Any, classes: int) -> Classifier:
    blocks = []
    kinds = set()
    for block in data["blocks"]:
        kind, vocab = block["kind"], block["vocab"]
        if kind not in {"word", "char_wb"} or kind in kinds or not isinstance(vocab, dict):
            raise ValueError
        size = len(vocab)
        if not 1 <= size <= 20_000 or any(type(i) is not int for i in vocab.values()):
            raise ValueError
        if set(vocab.values()) != set(range(size)):
            raise ValueError
        idf = numbers(block["idf"], size)
        if min(idf) <= 0:
            raise ValueError
        blocks.append(Tfidf(kind, vocab, idf))
        kinds.add(kind)
    details = data["details"]
    if type(details) is not bool or not blocks:
        raise ValueError
    width = sum(len(block.idf) for block in blocks) + (len(review_details("")) if details else 0)
    weights = tuple(numbers(row, width) for row in data["weights"])
    if len(weights) != classes:
        raise ValueError
    return Classifier(tuple(blocks), details, weights, numbers(data["bias"], classes))


def load_review_model(path: Path) -> ReviewModel:
    try:
        with path.open("rb") as stream:
            raw = stream.read(16_000_001)
        if len(raw) > 16_000_000:
            raise ValueError
        data = json.loads(raw)
        if data["schema"] != "review-linear-v1" or data["kind"] not in ("demo", "research"):
            raise ValueError
        version = f"{data['kind']}:{hashlib.sha256(raw).hexdigest()}"
        return ReviewModel(
            version,
            "Synthetic demo" if data["kind"] == "demo" else "Local review models",
            classifier(data["sentiment"], 3),
            classifier(data["rating"], 5),
            data["kind"] == "demo",
        )
    except OSError:
        raise FeedbackLensError("Cannot read the local review model JSON.") from None
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise FeedbackLensError("Invalid or incompatible review model JSON.") from None
