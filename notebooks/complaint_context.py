"""Compare complaint transformer context lengths on a fixed historical split."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from feedbacklens.errors import FeedbackLensError

from .complaint_experiment import (
    RESOLVED,
    evaluate,
    reviewed_data,
    split_rows,
    target,
    texts,
    tune_thresholds,
)
from .sentiment_data import file_hash

LENGTHS = (72, 192, 256)


@torch.inference_mode()
def predict_context(model, tokenizer, items, limit, active):
    """Score by length to limit padding and restore the original order."""
    sequences = tokenizer(items, truncation=True, max_length=limit)["input_ids"]
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    scores = np.zeros((len(items), model.config.num_labels))
    for offset in range(0, len(order), 24):
        indices = order[offset : offset + 24]
        batch = tokenizer.pad({"input_ids": [sequences[i] for i in indices]}, return_tensors="pt")
        scores[indices] = model(**batch).logits.sigmoid().numpy()
    scores[:, np.logical_not(active)] = 0
    return scores


def run(source, reference_path, output):
    rows, _ = reviewed_data(source, ai_annotated=True, allow_partial=True)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    source_hash = file_hash(source)
    seed = reference["seed"]
    parts, _ = split_rows(rows, seed)
    split_ids = {name: [row.row_id for row in items] for name, items in parts.items()}
    if reference["source_sha256"] != source_hash or any(
        reference["splits"][name]["ids"] != ids for name, ids in split_ids.items()
    ):
        raise FeedbackLensError("Reference source hash or split IDs do not match.")
    if output.exists() and any(output.iterdir()):
        raise FeedbackLensError("Choose an empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    training = [row for row in parts["train"] if row.status in RESOLVED]
    train_y = target(training)
    active = tuple(bool(3 <= count < len(training)) for count in train_y.sum(axis=0))
    checkpoint = reference_path.parent / "distilbert"
    weights = checkpoint / "model.safetensors"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True
    ).eval()
    validation, test = parts["validation"], parts["test"]
    val_text, test_text = texts(validation), texts(test)
    resolved_mask = np.array([row.status in RESOLVED for row in validation])
    resolved_targets = target([row for row in validation if row.status in RESOLVED])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    results = {}
    for limit in LENGTHS:
        print(f"Scoring validation with context length {limit}", flush=True)
        start = time.perf_counter()
        scores = predict_context(model, tokenizer, val_text, limit, active)
        seconds = time.perf_counter() - start
        # Existing thresholds are tuned with the same grid for each context length.
        thresholds = tune_thresholds(scores[resolved_mask], resolved_targets, active)
        results[limit] = {
            "validation": evaluate(scores, validation, thresholds),
            "thresholds": thresholds,
            "cpu_validation_reviews_per_second": len(val_text) / seconds,
        }
        print(
            f"{limit} tokens validation macro F1: {results[limit]['validation']['macro_f1']:.3f}",
            flush=True,
        )
    selected = max(LENGTHS, key=lambda n: results[n]["validation"]["macro_f1"])
    for limit in LENGTHS:
        results[limit]["test"] = evaluate(
            predict_context(model, tokenizer, test_text, limit, active),
            test,
            results[limit]["thresholds"],
        )
    baseline = reference["models"]["distilbert"]
    for split in ("validation", "test"):
        if results[72][split] != baseline[split]:
            raise FeedbackLensError(f"The 72-token baseline does not reproduce {split} metrics.")
    report = {
        "source_sha256": source_hash,
        "seed": seed,
        "split_ids": split_ids,
        "validation_selected_length": selected,
        "checkpoint_sha256": file_hash(weights),
        "experiment": "Fixed weights. Inference context and validation thresholds vary.",
        "evaluation_note": (
            "Historical test split with direct AI labels. Independent accuracy is unmeasured."
        ),
        "models": results,
    }
    with (output / "metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({limit: result["test"]["macro_f1"] for limit, result in results.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        run(args.annotations, args.reference, args.out)
    except (FeedbackLensError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
