"""Versioned review-derived measurements; no rating, source, or target labels."""

import math
import re

from feedbacklens.complaint_text import striphtml

DOMAINS = {
    "shipping": r"\b(deliver\w*|ship\w*|courier|tracking|arriv\w*|dispatch\w*)\b",
    "quality": r"\b(batter\w*|broken|broke|defect\w*|durab\w*|fault\w*|charg\w*|quality)\b",
    "description": r"\b(descri\w*|advertis\w*|listing|size|colou?r|fake|counterfeit|wrong|fit)\b",
    "packaging": r"\b(packag\w*|packing|box|parcel|padding|bubble|crush\w*|dent\w*)\b",
    "value": r"\b(price|pricing|expensive|cheap|overpriced|worth|value|cost|money)\b",
    "returns": r"\b(refund\w*|return\w*|replac\w*|reimburs\w*|warranty)\b",
    "support": r"\b(support|service|agent|seller|contact\w*|call\w*|email\w*|respond\w*)\b",
    "billing": r"\b(payment|billing|transaction|charged|charge|debit\w*|credit\w*|card)\b",
    "setup": r"\b(install\w*|setup|set up|instruction\w*|manual|app|software|connect\w*)\b",
}
NEGATION = re.compile(
    r"\b(no|not|never|cannot|can't|couldn't|won't|wouldn't|didn't|doesn't|don't)\b"
)
FAILURE = re.compile(
    r"\b(fail\w*|broke\w*|broken|stop\w*|dead|defect\w*|poor|bad|problem\w*|issue\w*|unable|wrong|missing|delay\w*|late|damag\w*|refus\w*|rude|useless)\b"
)
PRAISE = re.compile(r"\b(great|excellent|love|perfect|amazing|happy|satisfied|recommend|good)\b")


def review_details(text: str, *, domains: bool = True) -> dict[str, float]:
    """Return bounded numerical columns. Long reviews are measured, not dropped."""
    visible = striphtml(text)
    value = visible.casefold().replace("’", "'")
    words = re.findall(r"\b\w+(?:'\w+)?\b", value)
    count = max(len(words), 1)
    letters = [c for c in visible if c.isalpha()]
    features = {
        "log_char_length": min(math.log1p(len(visible)) / 10, 1.0),
        "log_word_count": min(math.log1p(len(words)) / 8, 1.0),
        "sentence_count": min(len(re.findall(r"[.!?]+", visible)) / 10, 1.0),
        "exclamation_count": min(visible.count("!") / 5, 1.0),
        "question_count": min(visible.count("?") / 5, 1.0),
        "digit_share": sum(c.isdigit() for c in visible) / max(len(visible), 1),
        "uppercase_share": sum(c.isupper() for c in letters) / max(len(letters), 1),
        "word_diversity": len(set(words)) / count,
        "negation_count": min(len(NEGATION.findall(value)) / 4, 1.0),
        "contrast": float(
            bool(re.search(r"\b(but|however|although|except|unfortunately)\b", value))
        ),
        "money_amount": float(
            bool(re.search(r"[$₹£€]\s*\d|\b\d+(?:\.\d+)?\s*(?:dollars?|usd|rs)\b", value))
        ),
        "duration": float(
            bool(
                re.search(
                    r"\b(?:\d+|one|two|three|few|several)\s*(?:hours?|days?|weeks?|months?|years?)\b",
                    value,
                )
            )
        ),
        "url": float(bool(re.search(r"https?://|www\.|\[url\]", value))),
        "repeated_punctuation": float(bool(re.search(r"[!?]{2,}", visible))),
    }
    if not domains:
        return features
    features["failure_count"] = min(len(FAILURE.findall(value)) / 4, 1.0)
    features["praise_count"] = min(len(PRAISE.findall(value)) / 4, 1.0)
    features["mixed_signals"] = float(bool(FAILURE.search(value) and PRAISE.search(value)))
    clauses = re.split(r"[.!?;\n]|\b(?:but|however|although)\b", value)
    for name, pattern in DOMAINS.items():
        features[name + "_mentions"] = min(len(re.findall(pattern, value)) / 3, 1.0)
        features[name + "_with_failure"] = float(
            any(re.search(pattern, clause) and FAILURE.search(clause) for clause in clauses)
        )
        features[name + "_with_negation"] = float(
            any(re.search(pattern, clause) and NEGATION.search(clause) for clause in clauses)
        )
    return features


DETAIL_KINDS = {"review-structure-v1": False, "review-details-v1": True}
