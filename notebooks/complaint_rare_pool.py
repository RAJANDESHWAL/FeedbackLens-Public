"""Find real reviews for direct annotation of underrepresented complaint labels."""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from feedbacklens.annotations import LABELS, REVIEW_FIELDS, read_sheet
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.cleaning import clean_text

from .sentiment_data import Example, duplicate_groups, file_hash

QUERIES = {
    "payment_billing": (
        r"\b(?:charged (?:me |my card )?(?:twice|double|three times|again|incorrectly)"
        r"|double[ -]charg\w*|billed (?:me )?(?:twice|double|incorrectly)"
        r"|duplicate charge|(?:payment|card) (?:was )?(?:declined|failed)"
        r"|(?:charge|transaction) (?:on my|appeared on my) (?:card|account)"
        r"|charged (?:me )?(?:for (?:two|both|an extra)|the wrong amount|without"
        r"|my (?:card|account))"
        r"|(?:credit|debit) card[^.!?]{0,50}(?:charg\w*|bill\w*|twice|declin\w*|reject\w*)"
        r"|unauthori[sz]ed (?:charge|transaction)|billing (?:issue|error|mistake)"
        r"|(?:charg\w*|bill\w*)[^.!?]{0,35}(?:never (?:ordered|bought)|didn.t (?:buy|order)|"
        r"two times|by mistake|incorrect amount))\b"
    ),
    "packaging_damage": (
        r"\b(?:crushed (?:box|package|carton)|(?:box|package|packaging) (?:was |were )?"
        r"(?:crushed|torn|ripped|dented|damaged|falling apart)|poor(?:ly)? pack(?:ed|aging)"
        r"|(?:no|without any|lack of) (?:packing material|padding|bubble wrap)"
        r"|damaged (?:outer )?(?:box|packaging)|inadequate pack(?:ing|aging)"
        r"|(?:box|package|packaging)[^.!?]{0,50}(?:ripped|crushed|no padding|bent|torn open))\b"
    ),
    "delivery": (
        r"\b(?:never (?:arrived|shipped|received (?:it|the (?:item|order|product|parcel)))"
        r"|arrived (?:late|\w+ days late)|lost (?:in (?:the )?mail|in transit)"
        r"|delivered to (?:the )?wrong (?:house|address)|tracking (?:number |info )?"
        r"(?:never|didn.t) (?:show|update|work)|delivery (?:was )?late)\b"
    ),
    "refund_return": (
        r"\b(?:still (?:waiting|haven.t (?:received|gotten))[^.!?]{0,80}refund"
        r"|refused (?:to (?:refund|accept|take)|my return)"
        r"|(?:won.t|wouldn.t) (?:refund|accept returns)"
        r"|never (?:got|received|issued) (?:my |a |the )?refund|refund (?:never|was denied)"
        r"|(?:cannot|can.t|unable to) return (?:it|this|the item))\b"
    ),
}


def prepare(raw, pool, output, quota, seed):
    _, existing = read_sheet(pool)
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))["files"]
    rng = random.Random(seed)
    matches = Counter()
    candidates = []
    search = {name: re.compile(query, re.IGNORECASE) for name, query in QUERIES.items()}
    for filename, prefix, source in (
        ("amazon_polarity/train.csv", "ap", "amazon_polarity"),
        ("amazon_polarity/test.csv", "ap-other", "amazon_polarity"),
        ("datafiniti/reviews.csv", "df", "datafiniti"),
    ):
        archive = raw / filename
        if file_hash(archive) != manifest[filename]["sha256"]:
            raise FeedbackLensError(f"Source export {filename} does not match its manifest.")
        with archive.open(encoding="utf-8-sig", newline="") as handle:
            for number, row in enumerate(csv.DictReader(handle), 1):
                value = row["text"]
                if not 20 <= len(value) <= 1500:
                    continue
                hints = tuple(label for label, regex in search.items() if regex.search(value))
                if not hints:
                    continue
                matches.update(hints)
                candidates.append(
                    (
                        {
                            "id": f"rare-{prefix}-{row.get('source_row') or number}",
                            "text": clean_text(value),
                            "product_ids": row.get("product_ids", ""),
                            "source": source,
                        },
                        hints,
                    )
                )
    rng.shuffle(candidates)
    texts = [clean_text(row["text"]) for row in existing] + [row["text"] for row, _ in candidates]
    groups = duplicate_groups([Example(i, value, 0, ()) for i, value in enumerate(texts)])
    used = set(groups[: len(existing)])
    seen = Counter()
    selected = []
    for row_and_hints, group in zip(candidates, groups[len(existing) :], strict=True):
        row, hints = row_and_hints
        if group in used:
            continue
        available = [hint for hint in hints if seen[hint] < quota]
        if not available:
            continue
        # Favor the scarcest matching query so multi-issue reviews fill useful slots.
        query = min(available, key=matches.get)
        used.add(group)
        seen[query] += 1
        selected.append(row)
    rng.shuffle(selected)
    fields = ["id", "text", "product_ids", "source", *LABELS, *REVIEW_FIELDS]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    return {"query_hits": matches, "sampled_per_query": seen, "sampled_total": len(selected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--pool", type=Path, default=Path("data/labelling/pool_review_v1.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-query", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_query < 1:
        parser.error("--per-query must be positive.")
    try:
        report = prepare(args.raw, args.pool, args.out, args.per_query, args.seed)
    except (FeedbackLensError, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
