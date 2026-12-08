"""Offline DistilBERT validation experiments for sentiment and stars."""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .review_model_data import (
    SENTIMENT,
    STARS,
    Corpus,
    check_disjoint,
    save_json,
    score,
    sentiment_target,
    stratified_cap,
)
from .sentiment_data import DISTILBERT_REVISION, file_hash

BASE = Path(f"artifacts/pretrained/distilbert-{DISTILBERT_REVISION}")
BASE_SHA = "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063"
MAX_LENGTH = 80
BATCH_SIZE = 24
LEARNING_RATE = 1e-4


def encoded_batches(tokenizer, texts, max_length, batch_size):
    encodings = tokenizer(texts, truncation=True, max_length=max_length, verbose=False)
    order = sorted(range(len(texts)), key=lambda i: len(encodings["input_ids"][i]))
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        batch = tokenizer.pad(
            [{name: values[i] for name, values in encodings.items()} for i in indices],
            return_tensors="pt",
        )
        yield indices, batch


def load_bert(path, *, labels=None):
    config = {}
    if labels is not None:
        names = [str(label) for label in labels]
        config = {
            "id2label": dict(enumerate(names)),
            "label2id": {name: i for i, name in enumerate(names)},
        }
    return AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        **config,
    )


@torch.no_grad()
def frozen_batches(model, tokenizer, texts):
    model.eval()
    result = []
    for indices, batch in encoded_batches(tokenizer, texts, MAX_LENGTH, BATCH_SIZE):
        hidden = model.distilbert.embeddings(batch["input_ids"])
        mask = batch["attention_mask"]
        for layer in model.distilbert.transformer.layer[:-1]:
            hidden = layer(hidden, attn_mask=mask)[0]
        result.append((indices, hidden, mask))
    return result


def logits_from_frozen(model, hidden, mask):
    last = model.distilbert.transformer.layer[-1](hidden, attn_mask=mask)[0]
    return model.classifier(model.dropout(model.pre_classifier(last[:, 0]).relu()))


@torch.inference_mode()
def cached_probabilities(model, batches):
    model.eval()
    result = np.empty((sum(len(indices) for indices, _, _ in batches), model.num_labels))
    for indices, hidden, mask in batches:
        result[indices] = logits_from_frozen(model, hidden, mask).softmax(1).numpy()
    return result


@torch.inference_mode()
def model_probabilities(model, tokenizer, texts, max_length, batch_size=48):
    model.eval()
    result = np.empty((len(texts), model.num_labels))
    for indices, batch in encoded_batches(tokenizer, texts, max_length, batch_size):
        result[indices] = model(**batch).logits.softmax(1).numpy()
    return result


def train_task(
    task, model, tokenizer, training, validation, train_batches, valid_batches, out, seed, epochs
):
    started = time.perf_counter()
    model.distilbert.requires_grad_(False)
    model.distilbert.transformer.layer[-1].requires_grad_(True)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LEARNING_RATE,
    )
    rng = random.Random(seed)
    targets = torch.tensor(
        sentiment_target(training.target) if task == "sentiment" else training.target
    )
    path = out / f"distilbert-{task}"
    best_key, best_metrics, best_epoch = None, None, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_batches)))
        rng.shuffle(order)
        total_loss = 0.0
        for batch_index in order:
            indices, hidden, mask = train_batches[batch_index]
            optimizer.zero_grad(set_to_none=True)
            logits = logits_from_frozen(model, hidden, mask)
            loss = torch.nn.functional.cross_entropy(logits, targets[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        pred = cached_probabilities(model, valid_batches)
        val = score(task, validation.target, pred)
        if task == "sentiment":
            metrics = val["sentiment"]
            key = (metrics["macro_f1"], metrics["accuracy"])
        else:
            metrics = val["rating"]
            key = (-metrics["mae"], metrics["accuracy"])
        history.append(
            {"epoch": epoch, "training_loss": total_loss / len(targets), "validation": val}
        )
        print(f"DistilBERT {task}, epoch {epoch}: selection metrics {key}", flush=True)
        if best_key is None or key > best_key:
            best_key, best_metrics, best_epoch = key, val, epoch
            model.save_pretrained(path, safe_serialization=True)
            tokenizer.save_pretrained(path)
        # Check the cached formulation against the normal forward path on the first epoch.
        if epoch == 1:
            ordinary = model_probabilities(model, tokenizer, validation.text[:32], MAX_LENGTH)
            np.testing.assert_allclose(ordinary, pred[:32], rtol=2e-5, atol=2e-6)
    return {
        "name": path.name,
        "family": "distilbert",
        "task": task,
        "artifact": path.name,
        "training_rows": len(training.text),
        "validation": best_metrics,
        "epoch": best_epoch,
        "history": history,
        "seconds": time.perf_counter() - started,
        "bytes": sum(file.stat().st_size for file in path.iterdir() if file.is_file()),
    }


def train(corpus, out, checkpoint, seed, threads, epochs, cap):
    if file_hash(checkpoint / "model.safetensors") != BASE_SHA:
        raise ValueError("DistilBERT checkpoint does not match the pinned local weights.")
    out.mkdir(parents=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    train_full = corpus.load("datafiniti", "train")
    validation = corpus.load("datafiniti", "validation")
    check_disjoint(train_full, validation)
    training = train_full.subset(stratified_cap(train_full.target, cap, seed))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    first = load_bert(checkpoint, labels=SENTIMENT)
    print(
        f"Caching frozen layers for {len(training.text):,} training and "
        f"{len(validation.text):,} validation texts.",
        flush=True,
    )
    started = time.perf_counter()
    train_batches = frozen_batches(first, tokenizer, training.text)
    valid_batches = frozen_batches(first, tokenizer, validation.text)
    cached_seconds = time.perf_counter() - started
    print(f"Cached frozen DistilBERT layers in {cached_seconds:.1f}s.", flush=True)
    experiments = [
        train_task(
            "sentiment",
            first,
            tokenizer,
            training,
            validation,
            train_batches,
            valid_batches,
            out,
            seed,
            epochs,
        )
    ]
    del first
    torch.manual_seed(seed)
    rating = load_bert(checkpoint, labels=STARS)
    experiments.append(
        train_task(
            "rating",
            rating,
            tokenizer,
            training,
            validation,
            train_batches,
            valid_batches,
            out,
            seed,
            epochs,
        )
    )
    save_json(
        out / "validation.json",
        {
            "dataset_manifest_sha256": corpus.digest,
            "seed": seed,
            "checkpoint": DISTILBERT_REVISION,
            "checkpoint_sha256": BASE_SHA,
            "threads": threads,
            "epochs": epochs,
            "max_length": MAX_LENGTH,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "per_star_train_cap": cap,
            "training_source_rows": training.source_rows,
            "shared_encoder_cache_seconds": cached_seconds,
            "candidates": experiments,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/research/review-analytics-v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=BASE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--per-star-cap", type=int, default=200)
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.per_star_cap) < 1 or args.seed < 0:
        parser.error("Threads, epochs, and cap must be positive and seed nonnegative.")
    train(
        Corpus(args.data),
        args.out,
        args.checkpoint,
        args.seed,
        args.threads,
        args.epochs,
        args.per_star_cap,
    )


if __name__ == "__main__":
    main()
