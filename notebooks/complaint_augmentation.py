"""Measure targeted complaint training examples with frozen evaluation splits."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from feedbacklens.errors import FeedbackLensError

from .complaint_experiment import (
    LABELS,
    RESOLVED,
    evaluate,
    fit_linear,
    reviewed_data,
    split_rows,
    target,
    texts,
    tune_thresholds,
)
from .complaint_tuning import THRESHOLDS
from .sentiment_data import Example, Groups, duplicate_groups, file_hash


def assign_supplement(parts, fresh, seed):
    """Reserve a targeted challenge sample without sharing text or known products."""
    original = [row for part in parts.values() for row in part]
    combined = [*original, *fresh]
    groups = Groups(len(combined))
    duplicate_ids = duplicate_groups(
        [Example(i, value, 0, ()) for i, value in enumerate(texts(combined))]
    )
    for i, other in enumerate(duplicate_ids):
        groups.join(i, other)
    old_duplicate_groups = set(duplicate_ids[: len(original)])
    product_index = {}
    for i, row in enumerate(combined):
        for product in row.product_ids:
            groups.join(i, product_index.setdefault(product, i))
    train_end = len(parts["train"])
    train_groups = {groups.root(i) for i in range(train_end)}
    held_out = {groups.root(i) for i in range(train_end, len(original))}
    training, excluded, novelty = [], [], defaultdict(list)
    for i, row in enumerate(fresh, len(original)):
        group = groups.root(i)
        if duplicate_ids[i] in old_duplicate_groups or group in held_out:
            excluded.append(row.row_id)
        elif group in train_groups:
            training.append(row)
        else:
            novelty[group].append(row)
    group_ids = sorted(novelty)
    random.Random(seed).shuffle(group_ids)
    challenge = []
    for i, group in enumerate(group_ids):
        (challenge if i % 3 == 0 else training).extend(novelty[group])
    return training, challenge, excluded


def run(source, supplement, reference, output, c=30.0):
    if output.exists():
        raise FeedbackLensError("Choose a new report path.")
    rows, _ = reviewed_data(source, allow_partial=True, ai_annotated=True)
    fresh, _ = reviewed_data(supplement, ai_annotated=True)
    if {row.row_id for row in fresh} & {row.row_id for row in rows}:
        raise FeedbackLensError("Supplement IDs must be separate from historical IDs.")
    prior = json.loads(reference.read_text(encoding="utf-8"))
    seed = prior["seed"]
    parts, _ = split_rows(rows, seed)
    if file_hash(source) != prior["source_sha256"] or any(
        [row.row_id for row in part] != prior["splits"][name]["ids"] for name, part in parts.items()
    ):
        raise FeedbackLensError("Reference source hash or split IDs do not match.")
    additions, challenge, excluded = assign_supplement(parts, fresh, seed)
    old_train = [row for row in parts["train"] if row.status in RESOLVED]
    training_additions = [row for row in additions if row.status in RESOLVED]
    if not training_additions or not any(row.status in RESOLVED for row in challenge):
        raise FeedbackLensError("Need distinct resolved additions for training and challenge.")
    validation = parts["validation"]
    val_idx = np.array([row.status in RESOLVED for row in validation])
    val_y = target([row for row in validation if row.status in RESOLVED])
    models, results = {}, {}
    for name, training in (
        ("original", old_train),
        ("augmented", [*old_train, *training_additions]),
    ):
        train_y = target(training)
        active = tuple(bool(3 <= count < len(training)) for count in train_y.sum(axis=0))
        model = fit_linear(texts(training), train_y, ("word", "char"), True, active, c=c)
        scores = model.predict_scores(texts(validation))
        thresholds = tune_thresholds(scores[val_idx], val_y, active, THRESHOLDS)
        models[name] = model
        results[name] = {
            "training_labels": Counter(label for row in training for label in row.labels),
            "training_rows": len(training),
            "inactive": [name for name, enabled in zip(LABELS, active, strict=True) if not enabled],
            "thresholds": thresholds,
            "validation": evaluate(scores, validation, thresholds),
        }
    for name, model in models.items():
        thresholds = results[name]["thresholds"]
        for split, items in (("historical_test", parts["test"]), ("targeted_challenge", challenge)):
            results[name][split] = evaluate(model.predict_scores(texts(items)), items, thresholds)
    report = {
        "source_sha256": file_hash(source),
        "supplement_sha256": file_hash(supplement),
        "seed": seed,
        "logistic_c": c,
        "original_split_ids": {name: [row.row_id for row in part] for name, part in parts.items()},
        "added_to_training_ids": [row.row_id for row in training_additions],
        "challenge_ids": [row.row_id for row in challenge],
        "excluded_to_prevent_overlap": excluded,
        "note": (
            "Direct AI annotations. Challenge examples are query-enriched with rare complaints "
            "and were reserved by groups before fitting."
        ),
        "models": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    for name, details in results.items():
        print(
            name,
            {
                split: round(details[split]["macro_f1"], 4)
                for split in ("validation", "historical_test", "targeted_challenge")
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("annotations", "supplement", "reference", "out"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--logistic-c", default=30.0, type=float)
    args = parser.parse_args()
    try:
        run(args.annotations, args.supplement, args.reference, args.out, args.logistic_c)
    except (FeedbackLensError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
