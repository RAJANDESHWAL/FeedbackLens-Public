"""Compare topic discovery on product reviews across sentiment classes."""

import argparse
import csv
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from prepare_topic_model import REVISION

from .review_model_data import (
    SENTIMENT,
    STARS,
    Corpus,
    save_json,
    sentiment_target,
    stratified_cap,
)
from .sentiment_data import file_hash
from .topic_experiment import SEED, compare, sample_newsgroups

REVIEWS_PER_SENTIMENT = 400
NEWSGROUPS_PER_CLASS = 30
CHECKPOINT_SHA = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"


def reconcile(report, reference):
    """Check that every sampled review is represented in the method's totals."""
    for method in report.values():
        by_sentiment = Counter(method["unclustered_by_sentiment"])
        for topic in method["topics"]:
            if not all(row in reference for row in topic["example_ids"]):
                raise ValueError("Topic references a review outside the sample.")
            if sum(topic["sentiment_counts"].values()) != topic["size"]:
                raise ValueError("Topic sentiment totals do not match its membership.")
            by_sentiment.update(topic["sentiment_counts"])
        if by_sentiment != Counter(reference.values()):
            raise ValueError("Topic assignments do not account for every sampled review.")


def run(data, newsgroups, checkpoint, out):
    if out.exists() or out.is_symlink():
        raise ValueError("Choose a new topic experiment output directory.")
    corpus = Corpus(data)
    weights = file_hash(checkpoint / "model.safetensors")
    if weights != CHECKPOINT_SHA:
        raise ValueError("Local MiniLM weights do not match the pinned checkpoint.")
    raw_manifest = json.loads(
        (newsgroups.parent.parent / "manifest.json").read_text(encoding="utf-8")
    )
    news_hash = file_hash(newsgroups)
    if news_hash != raw_manifest["files"]["20newsgroups/all.csv"]["sha256"]:
        raise ValueError("Newsgroups checksum differs from the local dataset manifest.")

    # Use training rows for this exploratory study. Rating proxies select the mix only.
    review_train = corpus.load("datafiniti", "train")
    sentiments = sentiment_target(review_train.target)
    indices = stratified_cap(sentiments, REVIEWS_PER_SENTIMENT, SEED)
    reviews = [(review_train.source_rows[i], review_train.text[i]) for i in indices]
    review_labels = {review_train.source_rows[i]: SENTIMENT[sentiments[i]] for i in indices}
    known = sample_newsgroups(newsgroups, per_topic=NEWSGROUPS_PER_CLASS)
    news_labels = {row_id: label for row_id, _, label in known}
    settings = {
        "datafiniti": {"clusters": 10, "cluster_size": 15},
        "20newsgroups": {"clusters": 20, "cluster_size": 10},
    }
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with threadpool_limits(limits=4):
        review_report = compare(
            reviews,
            checkpoint=checkpoint,
            strata=review_labels,
            **settings["datafiniti"],
        )
        reconcile(review_report, review_labels)
        news_report = compare(
            [(row_id, text) for row_id, text, _ in known],
            checkpoint=checkpoint,
            reference=news_labels,
            **settings["20newsgroups"],
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="review-topics-", dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        sample = stage / "reviews.csv"
        with sample.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("source_row", "rating", "sentiment_proxy", "text"))
            writer.writerows(
                (
                    review_train.source_rows[i],
                    STARS[review_train.target[i]],
                    SENTIMENT[sentiments[i]],
                    review_train.text[i],
                )
                for i in indices
            )
        save_json(
            stage / "metrics.json",
            {
                "seed": SEED,
                "prepared_manifest_sha256": corpus.digest,
                "newsgroups_sha256": news_hash,
                "sample_sha256": file_hash(sample),
                "minilm_revision": REVISION,
                "minilm_weights_sha256": weights,
                "versions": {
                    name: version(name)
                    for name in (
                        "scikit-learn",
                        "bertopic",
                        "sentence-transformers",
                        "umap-learn",
                        "hdbscan",
                        "torch",
                    )
                },
                "settings": settings,
                "review_split": "train",
                "review_sentiment_counts": dict(Counter(review_labels.values())),
                "newsgroups_sample_ids": list(news_labels),
                "newsgroups_classes": len(set(news_labels.values())),
                "datafiniti": review_report,
                "20newsgroups": news_report,
            },
        )
        if out.exists() or out.is_symlink():
            raise ValueError("Output path appeared during the topic comparison.")
        stage.rename(out)
    print(out / "metrics.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/research/review-analytics-v1"))
    parser.add_argument("--newsgroups", type=Path, default=Path("data/raw/20newsgroups/all.csv"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/pretrained/topic-minilm")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.newsgroups, args.checkpoint, args.out)
