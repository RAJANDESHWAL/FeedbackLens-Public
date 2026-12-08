"""Group-safe multi-label training and validation-only threshold selection."""

import json
import platform
import time
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss, precision_recall_fscore_support

from feedbacklens.annotations import AI_ANNOTATOR, LABELS, collect, read_sheet
from feedbacklens.complaint_text import prepare_complaint_text, text_profile
from feedbacklens.complaints import ANALYZERS, decode, keyword_scores, load_complaint_model
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.cleaning import clean_text
from feedbacklens.taxonomy import ComplaintStatus

from .sentiment_data import Example, Groups, duplicate_groups, file_hash

RESOLVED = {ComplaintStatus.CLASSIFIED, ComplaintStatus.NONE}
SEED = 42
LABEL_COUNT = len(LABELS)


@dataclass
class Candidate:
    name: str
    predict_scores: object
    seconds: float
    size: int
    active: tuple[bool, ...]
    artifact: dict | None = None


def reviewed_data(path: Path, *, allow_partial=False, ai_annotated=False):
    _, raw = read_sheet(path)
    rows, remaining = collect(raw)
    if rows and (
        (ai_annotated and any(row.reviewer_id != AI_ANNOTATOR for row in rows))
        or (not ai_annotated and any(row.reviewer_id.startswith("ai-") for row in rows))
    ):
        raise FeedbackLensError(
            "Use --ai-annotated only with the direct AI annotation sheet. "
            "Predictor-generated rows cannot be benchmark targets."
        )
    if not rows or (remaining and not allow_partial):
        raise FeedbackLensError(
            f"{len(rows)} reviewed and {remaining} unreviewed. Complete human review before "
            "training, or explicitly use --allow-partial for an exploratory run."
        )
    return rows, remaining


def target(rows):
    return np.array([[label in row.labels for label in LABELS] for row in rows], dtype=int)


def split_rows(rows, seed=SEED):
    rows = [row for row in rows if row.status != ComplaintStatus.UNUSABLE]
    resolved = [row for row in rows if row.status in RESOLVED]
    if len(resolved) < 30 or len({label for row in resolved for label in row.labels}) < 3:
        raise FeedbackLensError("Need at least 30 resolved examples and three represented labels.")
    groups = Groups(len(rows))
    duplicate_ids = duplicate_groups(
        [Example(i, clean_text(row.text), 0, ()) for i, row in enumerate(rows)]
    )
    for i, duplicate in enumerate(duplicate_ids):
        groups.join(i, duplicate)
    product_index = {}
    for i, row in enumerate(rows):
        for product in row.product_ids:
            groups.join(i, product_index.setdefault(product, i))
    group_ids = np.array([groups.root(i) for i in range(len(rows))])
    unique, position = np.unique(group_ids, return_inverse=True)
    if len(unique) < 3:
        raise FeedbackLensError("Too few disjoint duplicate/product groups for three splits.")
    class_counts = np.zeros((len(unique), LABEL_COUNT + 1), dtype=int)
    all_targets = target(rows)
    for i, row in enumerate(rows):
        if row.status in RESOLVED:
            class_counts[position[i], :-1] += all_targets[i]
            class_counts[position[i], -1] += 1
    rng = np.random.default_rng(seed)
    proportion = np.array([0.6, 0.2, 0.2])
    desired = proportion[:, None] * class_counts.sum(0)
    supported_groups = np.count_nonzero(class_counts[:, :-1], axis=0)
    best = None
    loss_best = float("inf")
    for _ in range(2000):
        roles = rng.choice(3, len(unique), p=proportion)
        actual = np.array([class_counts[roles == i].sum(0) for i in range(3)])
        if np.min(actual[:, -1]) < 5 or actual[0, -1] < 15:
            continue
        if np.any(actual[0, :-1][supported_groups > 0] == 0):
            continue
        missing = np.count_nonzero(actual[:, :-1][:, supported_groups >= 3] == 0)
        loss = float(np.square((actual - desired) / np.maximum(1, desired)).sum()) + 4 * missing
        if loss < loss_best:
            best, loss_best = roles, loss
    if best is None:
        raise FeedbackLensError(
            "Unable to form viable disjoint train, validation, and test groups. "
            "Collect more reviewed examples from additional products."
        )
    partitions = {}
    for i, name in enumerate(("train", "validation", "test")):
        idx = np.flatnonzero(best[position] == i)
        partitions[name] = [rows[j] for j in idx]
    return partitions, len(unique)


def fit_linear(texts, y, kinds, balanced, active, max_df=1.0, *, c=3):
    started = time.perf_counter()
    vectorizers = [
        TfidfVectorizer(analyzer=ANALYZERS[kind], max_features=12_000, min_df=2, max_df=max_df)
        for kind in kinds
    ]
    x = hstack([vectorizer.fit_transform(texts) for vectorizer in vectorizers], format="csr")
    models = [
        LogisticRegression(C=c, class_weight="balanced" if balanced else None, max_iter=400).fit(
            x, y[:, i]
        )
        if active[i]
        else None
        for i in range(LABEL_COUNT)
    ]
    seconds = time.perf_counter() - started
    artifact = {
        "schema": 1,
        "kind": "complaint-logreg",
        "labels": LABELS,
        "active": active,
        "training_preprocessing": {"min_df": 2, "max_df": max_df, "analyzers": kinds},
        "features": [
            {
                "kind": kind,
                "vocabulary": {k: int(v) for k, v in vec.vocabulary_.items()},
                "idf": vec.idf_.tolist(),
            }
            for kind, vec in zip(kinds, vectorizers, strict=True)
        ],
        "weights": [
            [0.0] * x.shape[1] if model is None else model.coef_[0].tolist() for model in models
        ],
        "intercept": [0.0 if model is None else float(model.intercept_[0]) for model in models],
    }

    def scores(items):
        features = hstack([v.transform(items) for v in vectorizers], format="csr")
        return np.column_stack(
            [
                model.predict_proba(features)[:, 1] if model is not None else np.zeros(len(items))
                for model in models
            ]
        )

    name = "logreg-" + "-".join(kinds) + ("-balanced" if balanced else "")
    if max_df != 1.0:
        name += f"-maxdf{max_df}"
    return Candidate(name, scores, seconds, len(json.dumps(artifact).encode()), active, artifact)


def tune_thresholds(scores, y, active, choices=(0.15, 0.25, 0.35, 0.5, 0.65, 0.8)):
    thresholds = {}
    for i, label in enumerate(LABELS):
        if not active[i]:
            thresholds[label] = 1.0
        elif not y[:, i].any() or y[:, i].all():
            thresholds[label] = 0.5
        else:
            thresholds[label] = max(
                choices,
                key=lambda t: (
                    f1_score(y[:, i], scores[:, i] >= t, zero_division=0),
                    -abs(t - 0.5),
                    t,
                ),
            )
    return thresholds


def evaluate(scores, rows, thresholds):
    result = [
        decode(dict(zip(LABELS, map(float, score), strict=True)), thresholds) for score in scores
    ]
    resolved_idx = [i for i, row in enumerate(rows) if row.status in RESOLVED]
    y = target([rows[i] for i in resolved_idx])
    predicted = np.array([[label in result[i].labels for label in LABELS] for i in resolved_idx])
    p, r, f, support = precision_recall_fscore_support(y, predicted, zero_division=0)
    open_set = [i for i, row in enumerate(rows) if row.status not in RESOLVED]
    return {
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, predicted, average="micro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y, predicted)),
        "exact_match": float(np.mean(np.all(y == predicted, axis=1))),
        "resolved_rows": len(resolved_idx),
        "uncertain_on_resolved": sum(result[i].status == "uncertain" for i in resolved_idx),
        "out_of_taxonomy_or_uncertain_reference_rows": len(open_set),
        "abstained_on_open_set": sum(result[i].status == "uncertain" for i in open_set),
        "per_label": {
            label: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
        "error_row_ids": [
            rows[i].row_id
            for i, proposed in enumerate(result)
            if set(proposed.labels) != set(rows[i].labels)
        ][:50],
    }


def texts(rows):
    return [clean_text(row.text) for row in rows]


def run(
    rows,
    output,
    *,
    seed=SEED,
    source=None,
    remaining=0,
    deep=True,
    synthetic=False,
    ai_annotated=False,
    cleaning_comparison=False,
):
    if output.exists() and any(output.iterdir()):
        raise FeedbackLensError("Choose an empty output directory for a new benchmark run.")
    parts, group_count = split_rows(rows, seed)
    output.mkdir(parents=True, exist_ok=True)
    train = [row for row in parts["train"] if row.status in RESOLVED]
    validation, test = parts["validation"], parts["test"]
    train_x, train_y = texts(train), target(train)
    val_x, test_x = texts(validation), texts(test)
    val_idx = [i for i, row in enumerate(validation) if row.status in RESOLVED]
    val_y = target([validation[i] for i in val_idx])
    active = tuple(
        bool(train_y[:, i].sum() >= (3 if ai_annotated else 1) and not train_y[:, i].all())
        for i in range(LABEL_COUNT)
    )

    def keywords(items):
        return np.array([list(keyword_scores(text).values()) for text in items])

    candidates = [Candidate("keywords", keywords, 0, 0, (True,) * LABEL_COUNT)]
    for kinds, balanced in ((("word",), False), (("word",), True), (("word", "char"), True)):
        candidates.append(fit_linear(train_x, train_y, kinds, balanced, active))
    if cleaning_comparison:
        for kinds, max_df in (
            (("word", "char"), 0.95),
            (("clean-word-v1", "clean-char-v1"), 1.0),
            (("clean-word-v1", "clean-char-v1"), 0.95),
        ):
            candidates.append(fit_linear(train_x, train_y, kinds, True, active, max_df))
    if deep:
        from .complaint_neural import fit_neural

        candidates += fit_neural(train_x, train_y, output, seed, active, synthetic)
    measurements = {}
    for model in candidates:
        val = model.predict_scores(val_x)
        thresholds = (
            dict.fromkeys(LABELS, 0.5)
            if model.name == "keywords"
            else tune_thresholds(val[val_idx], val_y, model.active)
        )
        # Precompute a warm result, then measure CPU batched scoring separately.
        start = time.perf_counter()
        model.predict_scores(val_x)
        rate = len(val_x) / max(1e-9, time.perf_counter() - start)
        measurements[model.name] = {
            "thresholds": thresholds,
            "validation": evaluate(val, validation, thresholds),
            "seconds_to_fit": round(model.seconds, 4),
            "artifact_bytes": model.size,
            "validation_cpu_rows_per_second": round(rate, 1),
        }
    linear = max(
        (m for m in candidates if m.artifact is not None),
        key=lambda m: measurements[m.name]["validation"]["macro_f1"],
    )
    artifact_path = output / "complaints.json"
    thresholds = measurements[linear.name]["thresholds"]
    artifact_path.write_text(
        json.dumps(
            {
                **linear.artifact,
                "thresholds": [thresholds[label] for label in LABELS],
                "provenance": (
                    "synthetic_smoke"
                    if synthetic
                    else "ai_annotated_exploratory"
                    if ai_annotated
                    else "reviewed_research"
                ),
                "source_sha256": file_hash(source) if source is not None else None,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    deployed = load_complaint_model(artifact_path)
    expected = linear.predict_scores(test_x)
    observed = [deployed.predict(text) for text in test_x]
    assert np.allclose(expected, [list(item.scores.values()) for item in observed])
    for model in candidates:
        measured = measurements[model.name]
        measured["test"] = evaluate(model.predict_scores(test_x), test, measured["thresholds"])
    provenance = (
        "synthetic pipeline smoke only"
        if synthetic
        else "exploratory agreement with AI annotations"
        if ai_annotated
        else "reviewed research inputs"
    )
    report = {
        "provenance": provenance,
        "seed": seed,
        "unreviewed_rows_excluded": remaining,
        "inactive_labels": [
            name for name, enabled in zip(LABELS, active, strict=True) if not enabled
        ],
        "source_sha256": file_hash(source) if source is not None else None,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "sklearn": version("scikit-learn"),
        },
        "rows_by_status": Counter(row.status for row in rows),
        "group_count": group_count,
        "splits": {
            name: {
                "ids": [row.row_id for row in items],
                "rows_by_status": Counter(row.status for row in items),
                "label_counts": Counter(label for row in items for label in row.labels),
            }
            for name, items in parts.items()
        },
        "candidate_for_local_inference": linear.name,
        "model_version": deployed.version,
        "models": measurements,
    }
    if cleaning_comparison:
        report["cleaning_audit"] = cleaning_audit(parts)
        report["evaluation_note"] = (
            "Validation selects the model. This test partition was already examined in v1; "
            "the comparison is exploratory and needs a fresh independent test set."
        )
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def cleaning_audit(parts):
    train_lengths = [len(row.text) for row in parts["train"]]
    thresholds = {str(q): float(np.quantile(train_lengths, q)) for q in (0.96, 0.99)}
    report = {"length_thresholds_from_train": thresholds, "length_policy": "flag and retain"}
    for split, rows in parts.items():
        profiles = [text_profile(row.text) for row in rows]
        report[split] = {
            "rows": len(rows),
            "empty_text": sum(not row.text.strip() for row in rows),
            "changed_by_cleaning": sum(
                prepare_complaint_text(row.text) != clean_text(row.text) for row in rows
            ),
            "html_rows": sum(item["contains_html"] for item in profiles),
            "url_rows": sum(item["contains_url"] for item in profiles),
            "length_flag_ids": {
                q: [row.row_id for row in rows if len(row.text) > threshold]
                for q, threshold in thresholds.items()
            },
            "profiles": {row.row_id: profile for row, profile in zip(rows, profiles, strict=True)},
        }
    return report
