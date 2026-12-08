"""Continue local DistilBERT training at 192 tokens and evaluate an optional new holdout."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from feedbacklens.errors import FeedbackLensError
from feedbacklens.taxonomy import ComplaintStatus

from .complaint_context import predict_context
from .complaint_experiment import (
    RESOLVED,
    evaluate,
    reviewed_data,
    split_rows,
    target,
    texts,
    tune_thresholds,
)
from .sentiment_data import Example, duplicate_groups, file_hash

LIMIT = 192
BATCH_SIZE = 16
EPOCHS = 2
LR = 0.00005


def check_holdout(historical, fresh):
    old_ids = {row.row_id for row in historical}
    old_products = {product for row in historical for product in row.product_ids}
    combined = [*historical, *fresh]
    duplicates = duplicate_groups(
        [Example(i, text, 0, ()) for i, text in enumerate(texts(combined))]
    )
    old_groups = set(duplicates[: len(historical)])
    new_groups = duplicates[len(historical) :]
    if (
        old_groups.intersection(new_groups)
        or len(set(new_groups)) != len(new_groups)
        or any(row.row_id in old_ids or old_products.intersection(row.product_ids) for row in fresh)
    ):
        raise FeedbackLensError(
            "Fresh holdout contains an overlapping ID, review, or known product."
        )


def load_checkpoint(checkpoint):
    return AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True
    ).eval()


def run(source, reference_path, output):
    rows, _ = reviewed_data(source, ai_annotated=True, allow_partial=True)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    seed = reference["seed"]
    parts, _ = split_rows(rows, seed)
    if file_hash(source) != reference["source_sha256"] or any(
        [row.row_id for row in items] != reference["splits"][name]["ids"]
        for name, items in parts.items()
    ):
        raise FeedbackLensError("Reference source hash or split IDs do not match.")
    if output.exists() and any(output.iterdir()):
        raise FeedbackLensError("Choose an empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    training = [row for row in parts["train"] if row.status in RESOLVED]
    active = tuple(bool(3 <= count < len(training)) for count in target(training).sum(axis=0))
    validation, test = parts["validation"], parts["test"]
    resolved = np.array([row.status in RESOLVED for row in validation])
    val_targets = target([row for row in validation if row.status in RESOLVED])
    val_text = texts(validation)
    checkpoint = reference_path.parent / "distilbert"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = load_checkpoint(checkpoint)

    def measure():
        scores = predict_context(model, tokenizer, val_text, LIMIT, active)
        thresholds = tune_thresholds(scores[resolved], val_targets, active)
        return {"validation": evaluate(scores, validation, thresholds), "thresholds": thresholds}

    baseline = measure()
    print(f"Warm-start validation macro F1: {baseline['validation']['macro_f1']:.4f}", flush=True)
    model.distilbert.requires_grad_(False)
    model.distilbert.transformer.layer[-1].requires_grad_(True)
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=LR)
    labels = torch.as_tensor(target(training), dtype=torch.float32)
    mask = torch.tensor(active, dtype=torch.bool)
    positives = labels.sum(0).clamp_min(1)
    weights = ((len(labels) - positives) / positives).clamp(1, 15)
    loss = nn.BCEWithLogitsLoss(pos_weight=weights[mask])
    sequences = tokenizer(texts(training), truncation=True, max_length=LIMIT)["input_ids"]
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    batches = [order[i : i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]
    best_state, best_macro, selected_epoch, options = {}, -1.0, None, []
    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        model.train()
        model.distilbert.eval()
        model.distilbert.transformer.layer[-1].train()
        for batch_number in torch.randperm(len(batches)).tolist():
            indices = batches[batch_number]
            batch = tokenizer.pad(
                {"input_ids": [sequences[i] for i in indices]}, return_tensors="pt"
            )
            optimizer.zero_grad(set_to_none=True)
            loss(model(**batch).logits[:, mask], labels[indices][:, mask]).backward()
            optimizer.step()
        seconds = time.perf_counter() - start
        model.eval()
        result = {"epoch": epoch, "fit_seconds": seconds, **measure()}
        options.append(result)
        macro = result["validation"]["macro_f1"]
        print(f"Epoch {epoch} validation macro F1: {macro:.4f}", flush=True)
        if macro > best_macro:
            best_macro, selected_epoch = macro, epoch
            best_state = {name: param.detach().clone() for name, param in trainable.items()}
    with torch.no_grad():
        for name, param in trainable.items():
            param.copy_(best_state[name])
    tuned = options[selected_epoch - 1]
    model.save_pretrained(output / "distilbert", safe_serialization=True)
    tokenizer.save_pretrained(output / "distilbert")
    test_text = texts(test)
    tuned["historical_test"] = evaluate(
        predict_context(model, tokenizer, test_text, LIMIT, active), test, tuned["thresholds"]
    )
    baseline["historical_test"] = evaluate(
        predict_context(load_checkpoint(checkpoint), tokenizer, test_text, LIMIT, active),
        test,
        baseline["thresholds"],
    )
    report = {
        "source_sha256": file_hash(source),
        "baseline_sha256": file_hash(checkpoint / "model.safetensors"),
        "fine_tuned_sha256": file_hash(output / "distilbert" / "model.safetensors"),
        "seed": seed,
        "context_tokens": LIMIT,
        "learning_rate": LR,
        "active": active,
        "selected_epoch": selected_epoch,
        "baseline": baseline,
        "epochs": options,
    }
    with (output / "metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


def score_holdout(source, reference_path, output, holdout):
    history, _ = reviewed_data(source, ai_annotated=True, allow_partial=True)
    rows, _ = reviewed_data(holdout, ai_annotated=True)
    check_holdout(history, rows)
    fresh = [row for row in rows if row.status != ComplaintStatus.UNUSABLE]
    if not any(row.status in RESOLVED for row in fresh):
        raise FeedbackLensError("The holdout has no resolved annotations.")
    checkpoint = reference_path.parent / "distilbert"
    tuned_path = output / "distilbert"
    report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    for path, expected in (
        (source, report["source_sha256"]),
        (checkpoint / "model.safetensors", report["baseline_sha256"]),
        (tuned_path / "model.safetensors", report["fine_tuned_sha256"]),
    ):
        if file_hash(path) != expected:
            raise FeedbackLensError(f"{path} does not match the training report.")
    torch.set_num_threads(4)
    fresh_text = texts(fresh)
    metrics = {}
    for name, model_path, thresholds in (
        ("baseline", checkpoint, report["baseline"]["thresholds"]),
        ("fine_tuned", tuned_path, report["epochs"][report["selected_epoch"] - 1]["thresholds"]),
    ):
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        scores = predict_context(
            load_checkpoint(model_path),
            tokenizer,
            fresh_text,
            report["context_tokens"],
            report["active"],
        )
        metrics[name] = evaluate(scores, fresh, thresholds)
    with (output / "fresh_metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "holdout_sha256": file_hash(holdout),
                "note": "Fresh AI annotations. Thresholds and weights were set before scoring.",
                "evaluated_row_ids": [row.row_id for row in fresh],
                "models": metrics,
            },
            handle,
            indent=2,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-holdout", type=Path)
    args = parser.parse_args()
    try:
        if args.score_holdout:
            score_holdout(args.annotations, args.reference, args.out, args.score_holdout)
        else:
            run(args.annotations, args.reference, args.out)
    except (FeedbackLensError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
