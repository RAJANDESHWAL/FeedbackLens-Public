"""Reproducible Part 2 model comparison and local artifact export."""

import json
import os
import platform
import random
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version

import numpy as np
import torch
from safetensors.torch import save_file
from sentiment_data import (
    DATAFINITI_SHA,
    DISTILBERT_ID,
    DISTILBERT_REVISION,
    LABELS,
    UCI_SHA,
    download,
)
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from feedbacklens.sentiment import load_model

CHECKPOINT_FILES = {
    "config.json": "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
    "model.safetensors": "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    train_cap_per_class: int = 1000
    torch_threads: int = 4
    neural_epochs: int = 12
    bert_epochs: int = 2
    bert_train_size: int = 900
    bert_max_length: int = 64


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def token_words(text):
    return re.findall(r"\w+|[^\w\s]", text.casefold())


def vocabulary(texts):
    counts = Counter(word for text in texts for word in token_words(text))
    return {word: i for i, (word, _) in enumerate(counts.most_common(12_000), 2)}


def encode(texts, vocab):
    result = torch.zeros((len(texts), 96), dtype=torch.long)
    for i, text in enumerate(texts):
        indices = [vocab.get(word, 1) for word in token_words(text)[:96]] or [1]
        result[i, : len(indices)] = torch.tensor(indices)
    return result


class TextCNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 48, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(48, 48, k) for k in (2, 3, 4))
        self.output = nn.Sequential(nn.Dropout(0.2), nn.Linear(144, 3))

    def forward(self, tokens):
        x = self.embedding(tokens).transpose(1, 2)
        pooled = [layer(x).relu().amax(dim=2) for layer in self.convolutions]
        return self.output(torch.cat(pooled, dim=1))


class BiGRU(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 48, padding_idx=0)
        self.gru = nn.GRU(48, 48, batch_first=True, bidirectional=True)
        self.output = nn.Sequential(nn.Dropout(0.2), nn.Linear(96, 3))

    def forward(self, tokens):
        x = self.embedding(tokens)
        packed = pack_padded_sequence(
            x, tokens.count_nonzero(dim=1), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        return self.output(torch.cat((hidden[0], hidden[1]), dim=1))


def f1(actual, predicted):
    return float(f1_score(actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0))


def train_nn(model, labels, batches, predict_validation, validation_labels, epochs, lr):
    counts = torch.bincount(torch.tensor(labels), minlength=3).float()
    weights = counts.sum() / (3 * counts.clamp_min(1))
    loss = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_score = -1
    for epoch in range(epochs):
        model.train()
        for logits, targets in batches():
            optimizer.zero_grad(set_to_none=True)
            loss(logits, targets).backward()
            optimizer.step()
        score = f1(validation_labels, predict_validation())
        print(
            f"{type(model).__name__} epoch {epoch + 1}: validation macro-F1 {score:.3f}", flush=True
        )
        if score > best_score:
            best_score = score
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)


def fit_sequence(kind, text, labels, validation, validation_labels, settings):
    vocab = vocabulary(text)
    model = kind(len(vocab) + 2)
    train_ids = encode(text, vocab)
    targets = torch.tensor(labels)
    val_ids = encode(validation, vocab)

    @torch.inference_mode()
    def predict_encoded(ids):
        model.eval()
        return np.concatenate([model(chunk).argmax(1).numpy() for chunk in ids.split(64)])

    def batches():
        for ids in torch.randperm(len(targets)).split(64):
            yield model(train_ids[ids]), targets[ids]

    train_nn(
        model,
        labels,
        batches,
        lambda: predict_encoded(val_ids),
        validation_labels,
        settings.neural_epochs,
        0.002,
    )

    def predict(texts):
        return predict_encoded(encode(texts, vocab))

    return predict, model, vocab


def sequence_sanity(text, labels, seed):
    """Check that both sequence architectures can memorize a tiny training slice."""
    rng = np.random.default_rng(seed)
    subset = np.concatenate([rng.permutation(np.flatnonzero(labels == i))[:6] for i in range(3)])
    texts = [text[i] for i in subset]
    vocab = vocabulary(texts)
    encoded = encode(texts, vocab)
    target = torch.tensor(labels[subset])
    results = {}
    for architecture in (TextCNN, BiGRU):
        seed_all(seed)
        model = architecture(len(vocab) + 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.015)
        for _ in range(60):
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(encoded), target).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            accuracy = float((model(encoded).argmax(1) == target).float().mean())
        results[architecture.__name__] = accuracy
        if accuracy < 0.9:
            raise RuntimeError(f"{architecture.__name__} failed the tiny-training-set sanity check")
    return results


def pretrained(root):
    folder = root / f"distilbert-{DISTILBERT_REVISION}"
    url = f"https://huggingface.co/{DISTILBERT_ID}/resolve/{DISTILBERT_REVISION}"
    for name, digest in CHECKPOINT_FILES.items():
        download(f"{url}/{name}", folder / name, digest)
    return folder


def fit_bert(text, labels, validation, validation_labels, root, settings):
    base = pretrained(root)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)},
    )
    # Tune the final pretrained transformer block and the classification head on CPU.
    model.distilbert.requires_grad_(False)
    model.distilbert.transformer.layer[-1].requires_grad_(True)
    rng = np.random.default_rng(settings.seed)
    selected = np.concatenate(
        [
            rng.permutation(np.flatnonzero(labels == i))[: settings.bert_train_size // 3]
            for i in range(3)
        ]
    )
    labels = labels[selected]
    encoded = tokenizer(
        [text[i] for i in selected], truncation=True, max_length=settings.bert_max_length
    )
    target = torch.tensor(labels)

    @torch.inference_mode()
    def predict(texts):
        model.eval()
        result = []
        for start in range(0, len(texts), 48):
            ids = tokenizer(
                texts[start : start + 48],
                padding=True,
                truncation=True,
                max_length=settings.bert_max_length,
                return_tensors="pt",
            )
            result.extend(model(**ids).logits.argmax(1).tolist())
        return np.array(result)

    def batches():
        for indices in torch.randperm(len(target)).split(24):
            ids = tokenizer.pad(
                [{k: values[i] for k, values in encoded.items()} for i in indices.tolist()],
                return_tensors="pt",
            )
            yield model(**ids).logits, target[indices]

    # Use a deterministic validation slice for checkpoint selection to keep this CPU run small.
    val = np.random.default_rng(settings.seed).permutation(len(validation))[:600]
    train_nn(
        model,
        labels,
        batches,
        lambda: predict([validation[i] for i in val]),
        validation_labels[val],
        settings.bert_epochs,
        3e-4,
    )
    return predict, model, tokenizer, len(selected)


def metrics(actual, predicted, yelp=False):
    indices = [0, 2] if yelp else [0, 1, 2]
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(actual, predicted, labels=indices, average="macro", zero_division=0)
        ),
        "per_class": classification_report(
            actual,
            predicted,
            labels=[0, 1, 2],
            target_names=LABELS,
            zero_division=0,
            output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1, 2]).tolist(),
        "neutral_prediction_count": int(np.sum(predicted == 1)),
    }


def export_linear(path, vectorizer, model):
    payload = {"schema": 1, "labels": LABELS, "use": "noncommercial-research"}
    if vectorizer is None:
        payload.update(kind="majority", prior=model.class_prior_.tolist())
    else:
        payload.update(
            kind="tfidf-logreg",
            vocabulary={term: int(index) for term, index in vectorizer.vocabulary_.items()},
            idf=vectorizer.idf_.tolist(),
            weights=model.coef_.tolist(),
            intercept=model.intercept_.tolist(),
        )
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def run(splits, prep_summary, output, pretrained_root, settings=Settings()):
    output.mkdir(parents=True, exist_ok=True)
    seed_all(settings.seed)
    torch.set_num_threads(settings.torch_threads)
    torch.use_deterministic_algorithms(True)
    train, validation, test, yelp = [
        splits[name] for name in ("train", "validation", "test", "yelp")
    ]
    train_text = [row.text for row in train]
    train_y = np.array([row.label for row in train])
    val_text = [row.text for row in validation]
    val_y = np.array([row.label for row in validation])
    candidates = {}
    sanity = sequence_sanity(train_text, train_y, settings.seed)
    seed_all(settings.seed)
    print(f"Sequence training sanity check (18 examples): {sanity}", flush=True)
    sample = output / "candidate.json"

    def record(name, predict, started, size, n_train):
        cpu_started = time.perf_counter()
        validation_prediction = predict(val_text)
        validation_rate = len(val_text) / (time.perf_counter() - cpu_started)
        candidates[name] = (
            predict,
            {
                "validation": metrics(val_y, validation_prediction),
                "train_seconds": round(size[0] - started, 3),
                "model_bytes": size[1],
                "train_rows": n_train,
                "validation_cpu_rows_per_second": round(validation_rate, 1),
            },
        )
        print(f"{name}: validation macro-F1 {f1(val_y, validation_prediction):.3f}", flush=True)

    with threadpool_limits(limits=settings.torch_threads, user_api="blas"):
        started = time.perf_counter()
        majority = DummyClassifier(strategy="prior").fit(np.zeros(len(train_y)), train_y)
        done = time.perf_counter()
        export_linear(sample, None, majority)
        record(
            "majority",
            lambda texts: majority.predict(np.zeros(len(texts))),
            started,
            (done, sample.stat().st_size),
            len(train),
        )

        started = time.perf_counter()
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20_000)
        x = vectorizer.fit_transform(train_text)
        linear = LogisticRegression(
            C=4, max_iter=400, class_weight="balanced", random_state=settings.seed
        ).fit(x, train_y)
        done = time.perf_counter()
        export_linear(sample, vectorizer, linear)
        record(
            "tfidf-logreg",
            lambda texts: linear.predict(vectorizer.transform(texts)),
            started,
            (done, sample.stat().st_size),
            len(train),
        )

        started = time.perf_counter()
        mlp = MLPClassifier(
            hidden_layer_sizes=(48,),
            max_iter=40,
            random_state=settings.seed,
            early_stopping=False,
            n_iter_no_change=8,
        ).fit(x, train_y)
        done = time.perf_counter()
        mlp_size = sum(p.nbytes for p in (*mlp.coefs_, *mlp.intercepts_)) + sample.stat().st_size
        record(
            "mlp",
            lambda texts: mlp.predict(vectorizer.transform(texts)),
            started,
            (done, mlp_size),
            len(train),
        )

        for name, architecture in (("text-cnn", TextCNN), ("bigru", BiGRU)):
            seed_all(settings.seed)
            started = time.perf_counter()
            predict, net, vocab = fit_sequence(
                architecture, train_text, train_y, val_text, val_y, settings
            )
            done = time.perf_counter()
            weights = output / f"{name}.safetensors"
            save_file(net.state_dict(), weights)
            vocab_file = output / f"{name}-vocab.json"
            vocab_file.write_text(json.dumps(vocab), encoding="utf-8")
            record(
                name,
                predict,
                started,
                (done, weights.stat().st_size + vocab_file.stat().st_size),
                len(train),
            )

        seed_all(settings.seed)
        pretrained(pretrained_root)
        started = time.perf_counter()
        predict, net, tokenizer, bert_count = fit_bert(
            train_text, train_y, val_text, val_y, pretrained_root, settings
        )
        done = time.perf_counter()
        bert_export = output / "distilbert"
        net.save_pretrained(bert_export, safe_serialization=True)
        tokenizer.save_pretrained(bert_export)
        record(
            "distilbert",
            predict,
            started,
            (done, sum(file.stat().st_size for file in bert_export.iterdir())),
            bert_count,
        )

        # Select on validation before reading test outcomes.
        eligible = ("majority", "tfidf-logreg")
        best = max(candidates[name][1]["validation"]["macro_f1"] for name in eligible)
        deployment = max(
            (
                name
                for name in eligible
                if candidates[name][1]["validation"]["macro_f1"] >= best - 0.01
            ),
            key=lambda name: candidates[name][1]["validation_cpu_rows_per_second"],
        )
        export_linear(
            output / "sentiment.json",
            vectorizer if deployment == "tfidf-logreg" else None,
            linear if deployment == "tfidf-logreg" else majority,
        )
        sample.unlink()
        results = evaluate(candidates, test, yelp, settings.seed)

    chosen = load_model(output / "sentiment.json")
    test_text = [row.text for row in test]
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        local = [chosen.predict(text) for text in test_text]
        timings.append(time.perf_counter() - start)
    assert [row.sentiment for row in local] == [
        LABELS[i] for i in candidates[deployment][0](test_text)
    ]

    report = {
        "settings": asdict(settings),
        "dataset_preparation": prep_summary,
        "deployment": deployment,
        "deployment_profile": (
            "No Torch in app. Among TF-IDF and majority, select the fastest validation model "
            "within 0.01 macro-F1 of the best eligible model."
        ),
        "sequence_overfit_sanity_accuracy": sanity,
        "deployed_cpu_rows_per_second": round(len(test_text) / statistics.median(timings), 1),
        "deployed_model_version": chosen.version,
        "inputs": {
            "datafiniti_zip_sha256": DATAFINITI_SHA,
            "uci_zip_sha256": UCI_SHA,
            "distilbert": DISTILBERT_ID,
            "distilbert_revision": DISTILBERT_REVISION,
            "distilbert_file_sha256": CHECKPOINT_FILES,
        },
        "environment": {
            "platform": platform.platform(),
            "cpu": os.getenv("PROCESSOR_IDENTIFIER"),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "versions": {
                name: version(name)
                for name in (
                    "torch",
                    "transformers",
                    "numpy",
                    "scipy",
                    "scikit-learn",
                )
            },
        },
        "results": results,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate(candidates, test, yelp, seed):
    texts = [row.text for row in test]
    test_y = np.array([row.label for row in test])
    yelp_y = np.array([row.label for row in yelp])
    report = {}
    for name, (predict, result) in candidates.items():
        times = []
        for _ in range(3):
            start = time.perf_counter()
            predicted = predict(texts)
            times.append(time.perf_counter() - start)
        mistakes = np.flatnonzero(predicted != test_y)
        review = np.random.default_rng(seed).permutation(mistakes)[:50]
        report[name] = {
            **result,
            "test": metrics(test_y, predicted),
            "yelp": metrics(yelp_y, predict([row.text for row in yelp]), yelp=True),
            "cpu_rows_per_second": round(len(texts) / statistics.median(times), 1),
            "error_sample": [
                {
                    "row": test[i].row,
                    "expected": LABELS[test_y[i]],
                    "predicted": LABELS[predicted[i]],
                }
                for i in review
            ],
        }
        print(f"{name}: test macro-F1 {report[name]['test']['macro_f1']:.3f}", flush=True)
    return report
