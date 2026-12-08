"""Train and evaluate custom PyTorch ANN and GRU review classifiers locally."""

import argparse
import json
import platform
import re
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

from feedbacklens.review_features import review_details

from .review_model_data import (
    BINARY,
    DETAILS,
    Corpus,
    check_disjoint,
    classification,
    save_json,
    score,
    sentiment_probabilities,
    sentiment_target,
)
from .review_model_evaluate import key
from .review_model_tuning import DATASETS, time_predictions, transform, tree_matrix

SEED = 42
THREADS = 4
BATCH = 192
MAX_TOKENS = 64
MAX_EPOCHS = 7
TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")
WEIGHTING = ("natural", "inverse_sqrt")


class ReviewANN(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, classes),
        )

    def forward(self, features):
        return self.layers(features)


class ReviewGRU(nn.Module):
    def __init__(self, vocab_size, classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 48, padding_idx=0)
        self.gru = nn.GRU(48, 48, batch_first=True)
        self.output = nn.Sequential(
            nn.Linear(96 + len(DETAILS), 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, classes),
        )

    def forward(self, tokens, lengths, features):
        sequence, _ = self.gru(self.embedding(tokens))
        last = sequence[torch.arange(len(tokens)), lengths - 1]
        valid = torch.arange(tokens.size(1))[None, :] < lengths[:, None]
        pooled = (sequence * valid.unsqueeze(-1)).sum(1) / lengths.unsqueeze(1)
        return self.output(torch.cat((last, pooled, features), dim=1))


def tokenize(text):
    return TOKEN.findall(text.casefold())


def vocabulary(texts):
    counts = Counter(token for text in texts for token in tokenize(text))
    ordered = sorted(
        (token for token, count in counts.items() if count >= 2),
        key=lambda token: (-counts[token], token),
    )
    return {token: index for index, token in enumerate(ordered[:20_000], 2)}


def encode(texts, vocab, details):
    rows = np.zeros((len(texts), MAX_TOKENS), dtype=np.int64)
    lengths = np.empty(len(texts), dtype=np.int64)
    for index, text in enumerate(texts):
        tokens = tokenize(text)
        if len(tokens) > MAX_TOKENS:
            tokens = tokens[: MAX_TOKENS // 2] + tokens[-MAX_TOKENS // 2 :]
        ids = [vocab.get(token, 1) for token in tokens] or [1]
        rows[index, : len(ids)] = ids
        lengths[index] = len(ids)
    return (
        torch.from_numpy(rows),
        torch.from_numpy(lengths),
        torch.as_tensor(details, dtype=torch.float32),
    )


def batches(inputs, rng=None):
    order = np.arange(len(inputs[0]))
    if rng is not None:
        rng.shuffle(order)
    if len(inputs) == 3:
        lengths = inputs[1].numpy()
        order = order[np.argsort(lengths[order], kind="stable")]
    groups = [order[start : start + BATCH] for start in range(0, len(order), BATCH)]
    if rng is not None:
        rng.shuffle(groups)
    for indices in groups:
        chunk = tuple(block[indices] for block in inputs)
        if len(chunk) == 3:
            tokens, lengths, features = chunk
            chunk = tokens[:, : int(lengths.max())].contiguous(), lengths, features
        yield indices, chunk


@torch.inference_mode()
def probabilities(model, inputs):
    model.eval()
    result = None
    for indices, chunk in batches(inputs):
        pred = model(*chunk).softmax(1).numpy()
        if result is None:
            result = np.empty((len(inputs[0]), pred.shape[1]), dtype=np.float32)
        result[indices] = pred
    return result


def model_for(family, input_size, classes):
    return ReviewANN(input_size, classes) if family == "ann" else ReviewGRU(input_size, classes)


def train_trial(
    dataset, task, family, weighting, inputs, val_inputs, training, validation, size, out
):
    name = f"{dataset}-{task}-{family}-{weighting}"
    labels = sentiment_target(training.target) if task == "sentiment" else training.target
    targets = torch.from_numpy(labels)
    counts = targets.bincount().float()
    classes = len(counts)
    weights = (counts.mean() / counts).sqrt() if weighting == "inverse_sqrt" else None
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = model_for(family, size, classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    artifact = f"{name}.safetensors"
    best, history = None, []
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for indices, chunk in batches(inputs, rng):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(*chunk), targets[indices], weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        measured = score(task, validation.target, probabilities(model, val_inputs))
        history.append({"epoch": epoch, "loss": total_loss / len(targets), "validation": measured})
        trial = {"validation": measured, "epoch": epoch}
        if best is None or key(trial, task) > key(best, task):
            best = trial
            save_file(model.state_dict(), out / artifact)
        print(name, f"epoch {epoch}: {key(trial, task)}", flush=True)
        if epoch - best["epoch"] >= 2:
            break
    return {
        **best,
        "name": name,
        "dataset": dataset,
        "family": family,
        "task": task,
        "weighting": weighting,
        "artifact": artifact,
        "input_size": size,
        "classes": classes,
        "training_rows": len(targets),
        "history": history,
        "seconds": time.perf_counter() - started,
        "weights_bytes": (out / artifact).stat().st_size,
    }


def features_for(bundle, family, texts, details=None):
    if details is None:
        details = [[values[key] for key in DETAILS] for values in map(review_details, texts)]
    if family == "gru":
        return encode(texts, bundle["vocabulary"], details)
    matrix = tree_matrix(transform(bundle["lexical"], texts), details)
    scaled = bundle["scaler"].transform(matrix).clip(-5, 5)
    return (torch.as_tensor(scaled, dtype=torch.float32),)


def train_dataset(dataset, corpus, base, out):
    training = corpus.load(dataset, "train", features=True)
    validation = corpus.load(dataset, "validation", features=True)
    check_disjoint(training, validation)
    print(f"Preparing {len(training.text):,} training reviews for {dataset}", flush=True)
    lexical = joblib.load(base / f"{dataset}-features.joblib")
    matrix = tree_matrix(transform(lexical, training.text), training.details)
    scaler = StandardScaler().fit(matrix)
    vocab = vocabulary(training.text)
    bundle = {"lexical": lexical, "scaler": scaler, "vocabulary": vocab}
    joblib.dump(scaler, out / f"{dataset}-scaler.joblib", compress=3)
    save_json(out / f"{dataset}-vocabulary.json", vocab)
    candidates, finalists = [], []
    for family, size in (("ann", matrix.shape[1]), ("gru", len(vocab) + 2)):
        if family == "ann":
            x = (torch.as_tensor(scaler.transform(matrix).clip(-5, 5), dtype=torch.float32),)
        else:
            x = encode(training.text, vocab, training.details)
        vx = features_for(bundle, family, validation.text, validation.details)
        for task in DATASETS[dataset]:
            trials = [
                train_trial(dataset, task, family, weight, x, vx, training, validation, size, out)
                for weight in WEIGHTING
            ]
            candidates.extend(trials)
            finalists.append(max(trials, key=lambda trial: key(trial, task)))
    save_json(out / f"{dataset}-validation.json", {"candidates": candidates})
    return finalists


def load_predictor(out, base, candidate):
    dataset, family = candidate["dataset"], candidate["family"]
    model = model_for(family, candidate["input_size"], candidate["classes"])
    model.load_state_dict(load_file(out / candidate["artifact"]))
    if family == "ann":
        bundle = {
            "lexical": joblib.load(base / f"{dataset}-features.joblib"),
            "scaler": joblib.load(out / f"{dataset}-scaler.joblib"),
        }
    else:
        bundle = {
            "vocabulary": json.loads(
                (out / f"{dataset}-vocabulary.json").read_text(encoding="utf-8")
            )
        }

    def predict(texts, details=None):
        return probabilities(model, features_for(bundle, family, texts, details))

    return predict


def evaluate(corpus, base, out, finalists):
    yelp = corpus.load("uci_yelp", "test")
    test = {dataset: corpus.load(dataset, "test", features=True) for dataset in DATASETS}
    check_disjoint(
        yelp,
        *test.values(),
        *(
            corpus.load(dataset, partition)
            for dataset in DATASETS
            for partition in ("train", "validation")
        ),
    )
    results = []
    for candidate in finalists:
        task = candidate["task"]
        rows = test[candidate["dataset"]]
        predict = load_predictor(out, base, candidate)
        prediction = predict(rows.text, rows.details)
        probe = rows.text[:32]
        np.testing.assert_allclose(predict(probe), prediction[:32], atol=2e-5, rtol=2e-5)
        domain = predict(yelp.text)
        if task == "rating":
            domain = sentiment_probabilities(domain)
        external = (
            classification(yelp.target, domain.argmax(1), BINARY)
            if task == "binary"
            else classification(2 * yelp.target, domain.argmax(1), BINARY, indices=[0, 2])
        )
        measured = score(task, rows.target, prediction)
        results.append(
            {
                **candidate,
                "test": measured,
                "yelp": external,
                "cpu_rows_per_second": time_predictions(predict, rows.text[:64]),
            }
        )
        print(
            candidate["name"],
            "test",
            {
                k: v
                for k, v in measured[task].items()
                if k in ("accuracy", "macro_f1", "mae", "within_one")
            },
            flush=True,
        )
    save_json(out / "evaluation.json", {"finalists": results})


def run(data, base, out):
    corpus = Corpus(data)
    lineage = json.loads((base / "protocol.json").read_text(encoding="utf-8"))
    if lineage["dataset_manifest_sha256"] != corpus.digest:
        raise ValueError("The saved lexical features were fitted for a different dataset manifest.")
    out.mkdir(parents=True)
    save_json(
        out / "protocol.json",
        {
            "seed": SEED,
            "batch_size": BATCH,
            "threads": THREADS,
            "max_tokens": MAX_TOKENS,
            "epochs": MAX_EPOCHS,
            "patience": 2,
            "adamw_lr": 0.002,
            "weighting": WEIGHTING,
            "cpu": platform.processor(),
            "dataset_manifest_sha256": corpus.digest,
            "features_from": str(base),
            "versions": {name: version(name) for name in ("torch", "scikit-learn", "numpy")},
            "selection": "Validation sentiment macro F1 and rating MAE. Reused Part 2 test data.",
        },
    )
    finalists = [
        candidate for dataset in DATASETS for candidate in train_dataset(dataset, corpus, base, out)
    ]
    save_json(out / "selection.json", {"finalists": finalists})
    evaluate(corpus, base, out, finalists)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/research/review-analytics-v1"))
    parser.add_argument(
        "--features", type=Path, default=Path("artifacts/review-analytics-tuned-v1")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=THREADS):
        run(args.data, args.features, args.out)
