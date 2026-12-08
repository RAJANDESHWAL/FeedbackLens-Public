"""Versioned, conservative model preprocessing and text quality measurements."""

import re
from html import unescape
from html.parser import HTMLParser

from feedbacklens.ingest.cleaning import clean_text

URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
HTML_TAG = re.compile(r"</?(?:br|p|div|span|b|i|strong|em|a|ul|ol|li|hr|h[1-6])\b[^>]*>", re.I)


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        self.parts.append(" ")


def striphtml(text: str) -> str:
    """Preserve visible words and boundaries in common review HTML."""
    # A literal 'battery < 2 hours' or '<disappointed>' should remain review text.
    if HTML_TAG.search(text):
        parser = _TextHTMLParser()
        parser.feed(text)
        parser.close()
        return "".join(parser.parts)
    return unescape(text)


def replace_urls(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        value = match.group()
        suffix = value[len(value.rstrip(".,!?;:)")) :]
        return " [URL] " + suffix

    return URL.sub(replace, text)


def prepare_complaint_text(text: str) -> str:
    """Keep punctuation, negation, amounts and duration in a cleaned model view."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Complaint text must be a nonempty string.")
    value = clean_text(replace_urls(striphtml(text)))
    if not value:
        raise ValueError("Complaint text is empty after cleaning.")
    return value


def text_profile(text: str) -> dict[str, int]:
    """Measure before lowercasing or URL replacement. Sentence count is heuristic."""
    return {
        "message_length": len(text),
        "num_sentences": len(re.findall(r"[^.!?\s][^.!?]*(?:[.!?]+|$)", text)),
        "num_digits": sum(char.isdigit() for char in text),
        "contains_url": int(bool(URL.search(text))),
        "contains_html": int(bool(HTML_TAG.search(text))),
        "num_abbreviations": len(re.findall(r"\b[A-Z]{2,}\b", text)),
    }
