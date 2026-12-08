"""Traceable, within-import duplicate candidates. Never deletes feedback."""

import re
from collections import Counter, defaultdict
from math import ceil, nextafter
from typing import Literal

from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.schema import DuplicateLink, FeedbackRecord, ImportConfig


def identify_duplicates(records: list[FeedbackRecord], config: ImportConfig) -> list[DuplicateLink]:
    parent = {record.source_row: record.source_row for record in records}

    def root(row: int) -> int:
        while parent[row] != row:
            parent[row] = parent[parent[row]]
            row = parent[row]
        return row

    links: list[DuplicateLink] = []

    def link(row: int, other: int, kind: Literal["exact", "near"], score: float) -> None:
        links.append(DuplicateLink(row, other, kind, score))
        a, b = root(row), root(other)
        parent[max(a, b)] = min(a, b)

    exact: dict[str, int] = {}
    token_sets: dict[int, set[str]] = {}
    frequencies: Counter[str] = Counter()
    for record in sorted(records, key=lambda record: record.source_row):
        record.dup_group_id = None
        key = record.text_clean.casefold()
        if key in exact:
            link(record.source_row, exact[key], "exact", 1.0)
            continue
        exact[key] = record.source_row
        if config.duplicate_mode == "exact":
            continue
        # Remove PII placeholders so they cannot create similarity on their own.
        words = set(re.findall(r"\w+", re.sub(r"\[(email|phone)\]", "", key)))
        if len(words) < 5:
            continue
        token_sets[record.source_row] = words
        frequencies.update(words)

    # A common global token ordering gives lossless Jaccard prefix filtering:
    # sets above the threshold must share a token in these prefixes. Rare tokens
    # first avoid comparing every pair containing words such as 'the'.
    index: dict[str, list[int]] = defaultdict(list)
    comparisons = 0
    for number, words in token_sets.items():
        ordered = sorted(words, key=lambda word: (frequencies[word], word))
        minimum = ceil(nextafter(config.near_threshold * len(words), 0.0))
        prefix = ordered[: len(words) - minimum + 1]
        candidates = {other for word in prefix for other in index[word]}
        for other in sorted(candidates):
            other_words = token_sets[other]
            length_ratio = min(len(words), len(other_words)) / max(len(words), len(other_words))
            if length_ratio < config.near_threshold:
                continue
            comparisons += 1
            if comparisons > config.max_near_comparisons:
                raise FeedbackLensError(
                    "Near-duplicate comparison limit reached. Split the input or use "
                    "--duplicates exact; no records have been saved."
                )
            score = len(words & other_words) / len(words | other_words)
            if score >= config.near_threshold:
                link(number, other, "near", score)
        for word in prefix:
            index[word].append(number)
    members: dict[int, list[FeedbackRecord]] = defaultdict(list)
    for record in records:
        members[root(record.source_row)].append(record)
    for group_root, group in members.items():
        if len(group) > 1:
            for record in group:
                record.dup_group_id = f"g{group_root}"
    return sorted(links, key=lambda item: (item.source_row, item.matched_source_row))
