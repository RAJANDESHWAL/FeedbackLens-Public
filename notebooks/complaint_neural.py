"""CPU comparison models for the complaint benchmark."""

import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from feedbacklens.errors import FeedbackLensError

from .complaint_experiment import LABEL_COUNT, LABELS, Candidate
from .sentiment_data import DISTILBERT_REVISION

ROOT = Path(__file__).resolve().parents[1]
TOKEN_LIMIT = 72


class SequenceClassifier(nn.Module):
    def __init__(self, size, kind):
        super().__init__()
        self.embedding = nn.Embedding(size, 48, padding_idx=0)
        self.kind = kind
        if kind == "text-cnn":
            self.encoder = nn.ModuleList(nn.Conv1d(48, 32, k) for k in (2, 3, 4))
        else:
            self.encoder = nn.LSTM(48, 48, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(96, LABEL_COUNT))

    def forward(self, tokens):
        embedded = self.embedding(tokens)
        if self.kind == "text-cnn":
            features = torch.cat(
                [layer(embedded.transpose(1, 2)).relu().amax(2) for layer in self.encoder], dim=1
            )
        else:
            packed = pack_padded_sequence(
                embedded, tokens.count_nonzero(1), batch_first=True, enforce_sorted=False
            )
            _, (hidden, _) = self.encoder(packed)
            features = torch.cat((hidden[0], hidden[1]), dim=1)
        return self.head(features)


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.casefold())[:TOKEN_LIMIT]


def train(model, targets, active, forward, epochs, batch_size, learning_rate):
    weights = (len(targets) - targets.sum(0)) / targets.sum(0).clamp_min(1)
    loss = nn.BCEWithLogitsLoss(pos_weight=weights.clamp(1, 15), reduction="none")
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=learning_rate
    )
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(targets)).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            value = loss(forward(indices), targets[indices])[:, active].mean()
            value.backward()
            optimizer.step()
    model.eval()


def fit_neural(texts, y, output, seed, active, synthetic):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    targets = torch.from_numpy(y).float()
    mask = torch.tensor(active, dtype=torch.bool)
    if not mask.any():
        raise FeedbackLensError("Training split has no variable complaint labels.")
    counts = Counter(word for text in texts for word in tokenize(text))
    vocab = {word: i for i, (word, _) in enumerate(counts.most_common(12_000), 2)}

    def to_ids(items):
        result = torch.zeros((len(items), TOKEN_LIMIT), dtype=torch.long)
        for i, text in enumerate(items):
            ids = [vocab.get(word, 1) for word in tokenize(text)] or [1]
            result[i, : len(ids)] = torch.tensor(ids)
        return result

    train_ids = to_ids(texts)
    models = []
    for kind in ("text-cnn", "bilstm"):
        print(f"Training {kind}", flush=True)
        torch.manual_seed(seed)
        started = time.perf_counter()
        model = SequenceClassifier(len(vocab) + 2, kind)
        train(
            model,
            targets,
            mask,
            lambda ids, model=model: model(train_ids[ids]),
            2 if synthetic else 12,
            32,
            0.002,
        )
        seconds = time.perf_counter() - started
        weights = output / f"{kind}.safetensors"
        save_file(model.state_dict(), weights)
        vocab_path = output / f"{kind}-vocab.json"
        vocab_path.write_text(json.dumps(vocab), encoding="utf-8")

        @torch.inference_mode()
        def predict(items, model=model):
            score = torch.cat([model(chunk).sigmoid() for chunk in to_ids(items).split(32)])
            score[:, ~mask] = 0
            return score.numpy()

        models.append(
            Candidate(
                kind, predict, seconds, weights.stat().st_size + vocab_path.stat().st_size, active
            )
        )
    models.append(fit_bert(texts, targets, mask, output, seed, active, synthetic))
    return models


def fit_bert(texts, targets, mask, output, seed, active, synthetic):
    checkpoint = ROOT / "artifacts" / "pretrained" / f"distilbert-{DISTILBERT_REVISION}"
    if not (checkpoint / "model.safetensors").is_file():
        raise FeedbackLensError(
            "Prepare the pinned DistilBERT checkpoint with the Part 2 notebook."
        )
    print("Fine-tuning DistilBERT final block and head", flush=True)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    started = time.perf_counter()
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        local_files_only=True,
        use_safetensors=True,
        problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    )
    model.distilbert.requires_grad_(False)
    model.distilbert.transformer.layer[-1].requires_grad_(True)

    def forward(items):
        batch = tokenizer(
            items, padding=True, truncation=True, max_length=TOKEN_LIMIT, return_tensors="pt"
        )
        return model(**batch).logits

    train(
        model,
        targets,
        mask,
        lambda ids: forward([texts[i] for i in ids.tolist()]),
        1 if synthetic else 3,
        16,
        0.0002,
    )
    seconds = time.perf_counter() - started
    folder = output / "distilbert"
    model.save_pretrained(folder, safe_serialization=True)
    tokenizer.save_pretrained(folder)

    @torch.inference_mode()
    def predict(items):
        score = torch.cat([forward(items[i : i + 24]).sigmoid() for i in range(0, len(items), 24)])
        score[:, ~mask] = 0
        return score.numpy()

    size = sum(path.stat().st_size for path in folder.iterdir())
    return Candidate("distilbert", predict, seconds, size, active)
