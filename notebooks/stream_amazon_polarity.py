"""Stream a bounded sample of Amazon Polarity into the local research directory."""

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

from feedbacklens.ingest.cleaning import clean_text

DATASET = "fancyzhx/amazon_polarity"
REVISION = "9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289"
LABELS = {0: "negative", 1: "positive"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000, help="Number of reviews to stream.")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    args = parser.parse_args()
    if not 1 <= args.rows <= 50_000:
        parser.error("--rows must be between 1 and 50,000.")

    folder = Path(__file__).resolve().parents[1] / "data" / "research"
    target = folder / f"amazon-polarity-{args.split}-{args.rows}.csv"
    if target.exists():
        parser.error(f"Output already exists: {target}")
    counts = stream_sample(target, args.split, args.rows)
    print(
        json.dumps(
            {
                "dataset": DATASET,
                "revision": REVISION,
                "split": args.split,
                "requested_rows": args.rows,
                "saved_rows": sum(counts.values()),
                "label_counts": dict(counts),
                "file": str(target),
            },
            indent=2,
        )
    )


def stream_sample(target: Path, split: str, count: int) -> Counter[str]:
    from datasets import load_dataset

    target.parent.mkdir(parents=True, exist_ok=True)
    rows = load_dataset(DATASET, revision=REVISION, split=split, streaming=True, token=False).take(
        count
    )
    counts: Counter[str] = Counter()
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=target.parent, encoding="utf-8", newline="", delete=False
        ) as stream:
            temp = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(["text", "sentiment"])
            for row in rows:
                text = clean_text(row["content"].replace("\\n", "\n"))
                if text:
                    label = LABELS[row["label"]]
                    writer.writerow([text, label])
                    counts[label] += 1
        if not counts:
            raise ValueError("No usable reviews were streamed.")
        temp.rename(target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return counts


if __name__ == "__main__":
    main()
