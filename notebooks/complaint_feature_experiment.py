"""Fixed six-candidate feature ablation; grouped training OOF threshold fitting."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from feedbacklens.complaints import ANALYZERS, load_complaint_model
from feedbacklens.ingest.cleaning import clean_text
from feedbacklens.review_features import DETAIL_KINDS, review_details

from .complaint_experiment import LABELS, RESOLVED, evaluate, reviewed_data, target, tune_thresholds
from .model_quality_audit import measure, verify_partitions
from .sentiment_data import Example, Groups, duplicate_groups, file_hash

SETTINGS = [
    (kind, c) for kind in (None, "review-structure-v1", "review-details-v1") for c in (3, 10)
]


def training_groups(rows):
    groups = Groups(len(rows))
    duplicates = duplicate_groups(
        [Example(i, clean_text(row.text), 0, ()) for i, row in enumerate(rows)]
    )
    products = {}
    for i, (row, duplicate) in enumerate(zip(rows, duplicates, strict=True)):
        groups.join(i, duplicate)
        for product in row.product_ids:
            groups.join(i, products.setdefault(product, i))
    return np.array([groups.root(i) for i in range(len(rows))])


def fit(x, y, kind, c):
    vectorizers = [
        TfidfVectorizer(analyzer=ANALYZERS[k], min_df=2, max_features=12000)
        for k in ("word", "char")
    ]
    blocks = [v.fit_transform(x) for v in vectorizers]
    names = list(review_details("", domains=DETAIL_KINDS[kind])) if kind else []

    def numeric(items):
        details = (review_details(text, domains=DETAIL_KINDS[kind]) for text in items)
        return csr_matrix([[row[name] * 0.5 for name in names] for row in details])

    if kind:
        blocks.append(numeric(x))
    matrix = hstack(blocks, format="csr")
    active = [bool(y[:, i].any() and not y[:, i].all()) for i in range(len(LABELS))]
    models = [
        LogisticRegression(
            C=c, class_weight="balanced", max_iter=800, solver="liblinear", random_state=42
        ).fit(matrix, y[:, i])
        if active[i]
        else None
        for i in range(len(LABELS))
    ]

    def scores(items):
        matrices = [v.transform(items) for v in vectorizers]
        if kind:
            matrices.append(numeric(items))
        transformed = hstack(matrices, format="csr")
        return np.column_stack(
            [
                m.predict_proba(transformed)[:, 1] if m is not None else np.zeros(len(items))
                for m in models
            ]
        )

    feature_blocks = [
        {
            "kind": k,
            "vocabulary": {name: int(i) for name, i in v.vocabulary_.items()},
            "idf": v.idf_.tolist(),
        }
        for k, v in zip(("word", "char"), vectorizers, strict=True)
    ]
    if kind:
        feature_blocks.append(
            {
                "kind": kind,
                "vocabulary": {name: i for i, name in enumerate(names)},
                "idf": [0.5] * len(names),
            }
        )
    artifact = {
        "schema": 1,
        "kind": "complaint-logreg",
        "labels": LABELS,
        "features": feature_blocks,
        "weights": [
            m.coef_[0].tolist() if m is not None else [0.0] * matrix.shape[1] for m in models
        ],
        "intercept": [float(m.intercept_[0]) if m is not None else 0.0 for m in models],
        "active": active,
        "training_preprocessing": {
            "min_df": 2,
            "max_features_per_tfidf_block": 12000,
            "detail_scale": 0.5,
            "feature_kind": kind,
            "C": c,
        },
    }
    return scores, artifact


def run(args):
    if args.out.exists():
        raise ValueError("Choose a new output directory.")
    reference = json.loads(args.reference.read_text())
    if file_hash(args.annotations) != reference["source_sha256"]:
        raise ValueError("Annotation checksum mismatch.")
    rows, remaining = reviewed_data(args.annotations, ai_annotated=True, allow_partial=True)
    verify_partitions(rows, reference["splits"])
    by_id = {row.row_id: row for row in rows}
    parts = {name: [by_id[i] for i in part["ids"]] for name, part in reference["splits"].items()}
    train = [r for r in parts["train"] if r.status in RESOLVED]
    x, y = [clean_text(r.text) for r in train], target(train)
    validation = parts["validation"]
    val_x = [clean_text(r.text) for r in validation]
    active = (y.sum(0) >= 3) & ~y.all(0)
    groups = training_groups(train)
    folds = list(GroupKFold(n_splits=3).split(x, y, groups))
    args.out.mkdir(parents=True)
    protocol = {
        "settings": SETTINGS,
        "primary_selection": "validation macro F1; micro F1 tie-break",
        "thresholds": "3-fold grouped training OOF; fewer than 5 positives/negatives fixes 0.5",
        "numeric_scaling": "fixed bounded features multiplied by 0.5; no outlier row deletion",
        "promotion_gate": (
            "validation macro +0.01, micro >= baseline-0.01; open abstentions >= baseline"
        ),
        "historical_test": "selected candidate and incumbent only, after selection file is written",
        "source_sha256": file_hash(args.annotations),
        "reference_sha256": file_hash(args.reference),
        "training_ids": [r.row_id for r in train],
        "seed": 42,
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    roles = {r.row_id: name for name, part in parts.items() for r in part}
    with (args.out / "engineered_features.csv").open("w", encoding="utf-8", newline="") as stream:
        names = list(review_details(""))
        writer = csv.DictWriter(stream, fieldnames=["id", "partition", "text_clean", *names])
        writer.writeheader()
        for row in rows:
            text = clean_text(row.text)
            writer.writerow(
                {
                    "id": row.row_id,
                    "partition": roles.get(row.row_id, "excluded"),
                    "text_clean": text,
                    **review_details(text),
                }
            )
    incumbent = load_complaint_model(args.incumbent)
    incumbent_val = measure(incumbent, validation)
    measurements, finalists = {}, {}
    for kind, c in SETTINGS:
        name = f"{kind or 'tfidf-only'}-C{c}"
        started = time.perf_counter()
        oof = np.zeros_like(y, dtype=float)
        for fit_idx, score_idx in folds:
            predict, _ = fit([x[i] for i in fit_idx], y[fit_idx], kind, c)
            oof[score_idx] = predict([x[i] for i in score_idx])
        thresholds = tune_thresholds(oof, y, active)
        for i, label in enumerate(LABELS):
            if min(y[:, i].sum(), len(y) - y[:, i].sum()) < 5 and active[i]:
                thresholds[label] = 0.5
        predict, artifact = fit(x, y, kind, c)
        artifact["active"] = active.tolist()
        artifact["thresholds"] = [thresholds[label] for label in LABELS]
        artifact["provenance"] = "ai_annotated_exploratory_feature_engineering"
        artifact["source_sha256"] = file_hash(args.annotations)
        for i, enabled in enumerate(active):
            if not enabled:
                artifact["weights"][i] = [0.0] * len(artifact["weights"][i])
                artifact["intercept"][i] = 0.0
        artifact_path = args.out / (name + ".json")
        artifact_path.write_text(json.dumps(artifact, separators=(",", ":")))
        restored = load_complaint_model(artifact_path)
        expected = predict(val_x)
        expected[:, ~active] = 0
        actual = np.array([list(restored.predict(t).scores.values()) for t in val_x])
        if not np.allclose(actual, expected, atol=1e-10):
            raise AssertionError("Exported runtime does not match research inference.")
        oof[:, ~active] = 0
        measurement = {
            "validation": measure(restored, validation),
            "training_oof_threshold_fit_diagnostic": evaluate(oof, train, thresholds),
            "seconds": time.perf_counter() - started,
            "bytes": artifact_path.stat().st_size,
            "thresholds": thresholds,
        }
        measurements[name] = measurement
        finalists[name] = restored
        print(
            name,
            json.dumps(
                {
                    "macro": measurement["validation"]["macro_f1_all_ten_labels"],
                    "micro": measurement["validation"]["micro_f1"],
                }
            ),
            flush=True,
        )
    chosen = max(
        measurements,
        key=lambda n: (
            measurements[n]["validation"]["macro_f1_all_ten_labels"],
            measurements[n]["validation"]["micro_f1"],
        ),
    )
    best = measurements[chosen]["validation"]
    promote = (
        best["macro_f1_all_ten_labels"] >= incumbent_val["macro_f1_all_ten_labels"] + 0.01
        and best["micro_f1"] >= incumbent_val["micro_f1"] - 0.01
        and best["abstained_on_open"] >= incumbent_val["abstained_on_open"]
    )
    result = {
        "chosen": chosen,
        "validation_promotion_gate_passed": promote,
        "incumbent_validation": incumbent_val,
        "candidates": measurements,
        "data_audit": {
            "annotated": len(rows),
            "unreviewed_excluded": remaining,
            "resolved_training": len(train),
            "label_support": dict(zip(LABELS, map(int, y.sum(0)), strict=True)),
            "missing_training_text": sum(not t.strip() for t in x),
            "maximum_training_chars": max(map(len, x)),
            "rows_trimmed_for_length": 0,
        },
        "limitation": (
            "AI labels and previously examined splits; not an independent accuracy study."
        ),
    }
    (args.out / "selection.json").write_text(json.dumps(result, indent=2))
    # Record the winner before test prediction. Do not select a runner-up from test scores.
    if args.include_historical_test:
        result["historical_test"] = {
            "incumbent": measure(incumbent, parts["test"]),
            "selected": measure(finalists[chosen], parts["test"]),
        }
    samples = val_x * 4
    start = time.perf_counter()
    for text in samples:
        finalists[chosen].predict(text)
    result["selected_cpu_reviews_per_second"] = len(samples) / (time.perf_counter() - start)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                "chosen": chosen,
                "gate": promote,
                "validation": {
                    "before": incumbent_val["macro_f1_all_ten_labels"],
                    "after": best["macro_f1_all_ten_labels"],
                },
                "historical_test": {
                    k: v["macro_f1_all_ten_labels"]
                    for k, v in result.get("historical_test", {}).items()
                },
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/labelling/ai_direct_v1.csv"))
    parser.add_argument(
        "--reference", type=Path, default=Path("artifacts/complaints-cleaning-v2/metrics.json")
    )
    parser.add_argument(
        "--incumbent", type=Path, default=Path("artifacts/complaints-cleaning-v2/complaints.json")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-historical-test", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args)


if __name__ == "__main__":
    main()
