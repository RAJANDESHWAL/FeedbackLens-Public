"""Compare offline KMeans and BERTopic on the same locally stored corpora."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from feedbacklens.annotations import AI_ANNOTATOR, collect, read_sheet
from feedbacklens.ingest.cleaning import clean_text
from feedbacklens.topics import TopicMethod, discover
from prepare_topic_model import REVISION

from .sentiment_data import file_hash

SEED = 42


def compare(rows, *, clusters, checkpoint, reference=None, cluster_size=5, strata=None):
    report = {}
    for method in TopicMethod:
        print(f"Running {method} on {len(rows)} documents", flush=True)
        result = discover(
            rows,
            method,
            clusters=clusters,
            checkpoint=checkpoint,
            min_cluster_size=cluster_size,
            seed=SEED,
        )
        counts = Counter(number for number, _ in result.assignments.values())
        composition = defaultdict(Counter)
        if strata is not None:
            for row_id, (number, _) in result.assignments.items():
                composition[number][strata[row_id]] += 1
        coherence = [topic.coherence for topic in result.topics if topic.coherence is not None]
        top_terms = [keyword for topic in result.topics for keyword in topic.keywords[:6]]
        metrics = {
            "rows": len(rows),
            "distinct_usable_texts": result.distinct_texts,
            "unclustered": counts[None],
            "coverage": (len(rows) - counts[None]) / len(rows),
            "mean_document_npmi": sum(coherence) / len(coherence) if coherence else None,
            "topic_diversity": len(set(top_terms)) / len(top_terms) if top_terms else None,
            "seconds": round(result.seconds, 2),
            "note": result.note,
            "topics": [
                {
                    "number": topic.number,
                    "size": counts[topic.number],
                    "keywords": topic.keywords,
                    "example_ids": topic.representative_rows,
                    "npmi": topic.coherence,
                }
                for topic in result.topics
            ],
        }
        if strata is not None:
            metrics["unclustered_by_sentiment"] = dict(composition[None])
            for topic in metrics["topics"]:
                topic["sentiment_counts"] = dict(composition[topic["number"]])
        if reference is not None:
            eligible = [
                (reference[i], -1 if number is None else number)
                for i, (number, _) in result.assignments.items()
            ]
            known, predicted = zip(*eligible, strict=True)
            metrics["known_class_ari_with_noise_bucket"] = adjusted_rand_score(known, predicted)
            metrics["known_class_nmi_with_noise_bucket"] = normalized_mutual_info_score(
                known, predicted
            )
        report[method.value] = metrics
    return report


def sample_newsgroups(path, *, per_topic=40, seed=SEED):
    by_topic = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        csv.field_size_limit(5_000_000)
        for index, row in enumerate(csv.DictReader(handle), 1):
            by_topic[row["topic"]].append((index, row["text"]))
    rng = random.Random(seed)
    known = [
        (index, text, topic)
        for topic, candidates in sorted(by_topic.items())
        for index, text in rng.sample(candidates, min(per_topic, len(candidates)))
    ]
    rng.shuffle(known)
    return known


def run(complaints, newsgroups, checkpoint, output):
    if output.exists():
        raise FileExistsError("Choose a new report path.")
    _, source = read_sheet(complaints)
    assignments, _ = collect(source)
    sample = [
        (int(row.row_id), clean_text(row.text))
        for row in assignments
        if row.status == "classified" and row.reviewer_id == AI_ANNOTATOR
    ]
    known = sample_newsgroups(newsgroups)
    report = {
        "seed": SEED,
        "minilm_checkpoint": checkpoint.name,
        "expected_minilm_revision": REVISION,
        "minilm_weights_sha256": file_hash(checkpoint / "model.safetensors"),
        "versions": {
            key: version(key)
            for key in (
                "scikit-learn",
                "bertopic",
                "sentence-transformers",
                "umap-learn",
                "hdbscan",
                "torch",
            )
        },
        "sources": {
            "complaint_sha256": file_hash(complaints),
            "newsgroups_sha256": file_hash(newsgroups),
        },
        "complaint_reference": "exploratory, direct AI complaint annotations; no sentiment filter",
        "configured_clusters": {"complaints": 8, "newsgroups": 20},
        "minimum_cluster_size": {"complaints": 5, "newsgroups": 10},
        "complaints": compare(sample, clusters=8, checkpoint=checkpoint),
        "newsgroups": compare(
            [(i, text) for i, text, _ in known],
            clusters=20,
            checkpoint=checkpoint,
            reference={i: topic for i, _, topic in known},
            cluster_size=10,
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complaints", type=Path, default=Path("data/labelling/ai_direct_v1.csv"))
    parser.add_argument("--newsgroups", type=Path, default=Path("data/raw/20newsgroups/all.csv"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/pretrained/topic-minilm")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.complaints, args.newsgroups, args.checkpoint, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
