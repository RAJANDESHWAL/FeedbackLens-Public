"""Conservative normalization, limited regex masking, and offline language hints."""

import re
import unicodedata
from functools import lru_cache

EMAIL = re.compile(r"(?<![\w.+-])[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+", re.UNICODE)
PHONE = re.compile(r"(?<!\w)(?:\+?\d|\(\d)[\d(). -]{5,}\d(?!\w)")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
HINGLISH_MARKERS = frozenset(
    {
        "hai",
        "hain",
        "nahi",
        "nahin",
        "bahut",
        "accha",
        "acha",
        "kharab",
        "mera",
        "meri",
        "jaldi",
        "lekin",
        "tha",
        "raha",
        "wala",
        "paisa",
    }
)
ENGLISH_MARKERS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "can",
        "came",
        "could",
        "did",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "one",
        "only",
        "or",
        "our",
        "she",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "too",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    # Preserve letters, case, punctuation, emoji, and negation; collapse whitespace only.
    text = "".join(" " if unicodedata.category(c) == "Cc" else c for c in text)
    return " ".join(text.split())


def _mask_phone(match: re.Match[str]) -> str:
    candidate = match.group()
    digits = sum(char.isdigit() for char in candidate)
    return "[PHONE]" if 7 <= digits <= 15 else candidate


def mask_pii(text: str) -> str:
    # Treat ISO dates as boundaries so they don't hide a nearby phone match.
    text = EMAIL.sub("[EMAIL]", text)
    parts = re.split(f"({ISO_DATE.pattern})", text)
    return "".join(
        part if index % 2 else PHONE.sub(_mask_phone, part) for index, part in enumerate(parts)
    )


def clean_text(text: str) -> str:
    return mask_pii(normalize_text(text))


@lru_cache(maxsize=2048)
def detect_language(text: str) -> str:
    """A deterministic local hint, not a language-support or accuracy guarantee."""
    text = re.sub(r"\[(EMAIL|PHONE)\]", " ", text)
    letters = [char for char in text if char.isalpha()]
    if len(letters) >= 12 and sum("\u0900" <= c <= "\u097f" for c in letters) / len(letters) >= 0.8:
        return "und-Deva"
    words = re.findall(r"[a-z]+", text.casefold())
    if len(set(words) & HINGLISH_MARKERS) >= 2:
        return "hi-Latn"
    if len(letters) >= 20 and len(words) >= 5:
        matches = set(words) & ENGLISH_MARKERS
        marker_share = sum(word in ENGLISH_MARKERS for word in words) / len(words)
        if len(matches) >= 3 and marker_share >= 0.25:
            return "en"
    return "und"
