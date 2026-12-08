"""Local multi-label scoring with a declarative artifact or an explicit keyword baseline."""

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from feedbacklens.annotations import LABELS
from feedbacklens.complaint_text import prepare_complaint_text, striphtml
from feedbacklens.errors import FeedbackLensError
from feedbacklens.review_features import DETAIL_KINDS, review_details
from feedbacklens.taxonomy import ComplaintStatus

RULES: dict[str, str] = {
    "delivery": r"\b(late delivery|arrived late|lost package|wrong address|parcel never arrived)\b",
    "product_quality": r"\b(defective|stopped working|battery dies|won.t charge|arrived broken)\b",
    "not_as_described": r"\b(wrong item|wrong size|wrong colou?r|not as described|counterfeit)\b",
    "packaging_damage": r"\b(crushed (box|parcel)|no padding|damaged packaging|torn packaging)\b",
    "pricing_value": (
        r"\b(overpriced|hidden (charge|fee)s?|not worth (the money|it)|too expensive)\b"
    ),
    "refund_return": r"\b(refund|refused (my |the )?return|replacement never|return request)\b",
    "customer_support": (
        r"\b(rude (agent|support)|support (ignored|never replied)|unhelpful support)\b"
    ),
    "payment_billing": r"\b(charged twice|double charge|payment failed|billing error)\b",
    "usability_setup": (
        r"\b(confusing instructions|difficult to set up|app crashes|hard to install)\b"
    ),
}
NO_COMPLAINT = re.compile(r"^(works great|works as expected|no complaints|excellent product)[.!]?$")
WORD = re.compile(r"\w+")


def word_features(text: str) -> list[str]:
    words = WORD.findall(text.casefold())
    return [*words, *(f"{a} {b}" for a, b in zip(words, words[1:], strict=False))]


def char_features(text: str) -> list[str]:
    features: list[str] = []
    for word in text.casefold().split():
        padded = f" {word} "
        for size in (3, 4, 5):
            features.extend(padded[i : i + size] for i in range(len(padded) - size + 1))
    return features


def cleaned_word_features(text: str) -> list[str]:
    return word_features(prepare_complaint_text(text))


def cleaned_char_features(text: str) -> list[str]:
    return char_features(prepare_complaint_text(text))


ANALYZERS: dict[str, Callable[[str], list[str]]] = {
    "word": word_features,
    "char": char_features,
    "clean-word-v1": cleaned_word_features,
    "clean-char-v1": cleaned_char_features,
}


@dataclass(frozen=True)
class ComplaintPrediction:
    status: ComplaintStatus
    labels: tuple[str, ...]
    scores: dict[str, float]


class ComplaintModel(Protocol):
    @property
    def version(self) -> str: ...

    def predict(self, text: str) -> ComplaintPrediction: ...


def decode(scores: dict[str, float], thresholds: dict[str, float]) -> ComplaintPrediction:
    selected = tuple(label for label in LABELS[:-1] if scores[label] >= thresholds[label])
    if selected:
        return ComplaintPrediction(ComplaintStatus.CLASSIFIED, selected, scores)
    if scores["none"] >= thresholds["none"]:
        return ComplaintPrediction(ComplaintStatus.NONE, ("none",), scores)
    return ComplaintPrediction(ComplaintStatus.UNCERTAIN, (), scores)


def keyword_scores(text: str) -> dict[str, float]:
    value = text.casefold().strip()
    scores = {name: float(bool(re.search(pattern, value))) for name, pattern in RULES.items()}
    scores["none"] = float(bool(NO_COMPLAINT.fullmatch(value)))
    return scores


class KeywordModel:
    version = "complaint-keywords-v1"
    provenance = "untrained_keyword_baseline"

    def predict(self, text: str) -> ComplaintPrediction:
        return decode(keyword_scores(text), dict.fromkeys(LABELS, 0.5))


@dataclass(frozen=True)
class Features:
    kind: str
    vocabulary: dict[str, int]
    idf: tuple[float, ...]

    def encode(self, text: str) -> dict[int, float]:
        if self.kind in DETAIL_KINDS:
            details = review_details(text, domains=DETAIL_KINDS[self.kind])
            return {
                index: details[name] * self.idf[index]
                for name, index in self.vocabulary.items()
                if details[name]
            }
        counts = Counter(
            self.vocabulary[word] for word in ANALYZERS[self.kind](text) if word in self.vocabulary
        )
        weights = {i: count * self.idf[i] for i, count in counts.items()}
        norm = math.sqrt(sum(value**2 for value in weights.values())) or 1
        return {i: value / norm for i, value in weights.items()}


@dataclass(frozen=True)
class LinearComplaintModel:
    version: str
    features: tuple[Features, ...]
    weights: tuple[tuple[float, ...], ...]
    intercept: tuple[float, ...]
    thresholds: dict[str, float]
    active: tuple[bool, ...]
    provenance: str = "unspecified"

    def predict(self, text: str) -> ComplaintPrediction:
        if not any(char.isalnum() for char in striphtml(text)):
            return ComplaintPrediction(ComplaintStatus.UNCERTAIN, (), dict.fromkeys(LABELS, 0.0))
        values = {}
        offset = 0
        lexical_evidence = False
        for features in self.features:
            encoded = features.encode(text)
            if features.kind not in DETAIL_KINDS and encoded:
                lexical_evidence = True
            values.update({offset + i: v for i, v in encoded.items()})
            offset += len(features.idf)
        scores = {}
        for label, weights, bias, active in zip(
            LABELS, self.weights, self.intercept, self.active, strict=True
        ):
            logit = bias + sum(weights[i] * value for i, value in values.items())
            scores[label] = 1 / (1 + math.exp(-max(-700, min(700, logit)))) if active else 0.0
        if not lexical_evidence:
            # Intercepts alone provide no evidence of a complaint or of its absence.
            return ComplaintPrediction(ComplaintStatus.UNCERTAIN, (), scores)
        return decode(scores, self.thresholds)


def _numbers(values: Any, length: int) -> tuple[float, ...]:
    if not isinstance(values, list) or len(values) != length:
        raise ValueError
    if any(type(value) not in (int, float) or not abs(value) <= 1e10 for value in values):
        raise ValueError
    return tuple(float(value) for value in values)


def load_complaint_model(path: Path) -> LinearComplaintModel:
    try:
        with path.open("rb") as stream:
            raw = stream.read(16_000_001)
        if len(raw) > 16_000_000:
            raise ValueError
        data = json.loads(raw)
        if (
            data["schema"] != 1
            or data["kind"] != "complaint-logreg"
            or tuple(data["labels"]) != LABELS
        ):
            raise ValueError
        features = []
        kinds = set()
        for block in data["features"]:
            kind, vocab = block["kind"], block["vocabulary"]
            if (
                kind not in (*ANALYZERS, *DETAIL_KINDS)
                or kind in kinds
                or not isinstance(vocab, dict)
            ):
                raise ValueError
            size = len(vocab)
            if not 1 <= size <= 12_000 or any(type(i) is not int for i in vocab.values()):
                raise ValueError
            if set(vocab.values()) != set(range(size)):
                raise ValueError
            if kind in DETAIL_KINDS and set(vocab) != set(
                review_details("", domains=DETAIL_KINDS[kind])
            ):
                raise ValueError
            idf = _numbers(block["idf"], size)
            if min(idf) <= 0:
                raise ValueError
            features.append(Features(kind, vocab, idf))
            kinds.add(kind)
        if not features:
            raise ValueError
        if not kinds.intersection(ANALYZERS):
            raise ValueError
        n_features = sum(len(block.idf) for block in features)
        thresholds = _numbers(data["thresholds"], len(LABELS))
        if not all(0 < threshold <= 1 for threshold in thresholds):
            raise ValueError
        weights = tuple(_numbers(row, n_features) for row in data["weights"])
        active = tuple(data["active"])
        if len(weights) != len(LABELS) or len(active) != len(LABELS):
            raise ValueError
        if any(type(value) is not bool for value in active):
            raise ValueError
        return LinearComplaintModel(
            "complaint-logreg:" + hashlib.sha256(raw).hexdigest() + ":evidence-v2",
            tuple(features),
            weights,
            _numbers(data["intercept"], len(LABELS)),
            dict(zip(LABELS, thresholds, strict=True)),
            active,
            str(data.get("provenance", "unspecified")),
        )
    except OSError:
        raise FeedbackLensError("Cannot read the local complaint model artifact.") from None
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise FeedbackLensError("Invalid or incompatible complaint model artifact.") from None
