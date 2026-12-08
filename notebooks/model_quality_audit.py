"""Audit a frozen complaint artifact on saved partitions without fitting or tuning.

Historical tests are opt-in and explicitly identified as previously examined.
This is not a new independent accuracy estimate.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from feedbacklens.annotations import LABELS
from feedbacklens.complaints import load_complaint_model
from feedbacklens.ingest.cleaning import clean_text

from .complaint_experiment import RESOLVED, reviewed_data
from .sentiment_data import Example, duplicate_groups, file_hash


def verify_partitions(rows, splits):
    roles = {}
    for name, partition in splits.items():
        for identity in partition["ids"]:
            if identity in roles:
                raise ValueError("Saved partitions contain repeated row IDs.")
            roles[identity] = name
    by_id = {row.row_id: row for row in rows}
    if len(by_id) != len(rows) or set(roles) - set(by_id):
        raise ValueError("Annotation IDs are duplicated or missing from the source.")
    selected = [by_id[identity] for identity in roles]
    groups = duplicate_groups(
        [Example(i, clean_text(row.text), 0, ()) for i, row in enumerate(selected)]
    )
    group_roles, product_roles = {}, {}
    for row, group in zip(selected, groups, strict=True):
        role = roles[row.row_id]
        group_roles.setdefault(group, set()).add(role)
        for product in row.product_ids:
            product_roles.setdefault(product, set()).add(role)
    if any(len(value) > 1 for value in group_roles.values()):
        raise ValueError("Duplicate or near-duplicate texts cross saved partitions.")
    if any(len(value) > 1 for value in product_roles.values()):
        raise ValueError("Known product IDs cross saved partitions.")


def measure(model, rows):
    predictions = [model.predict(clean_text(row.text)) for row in rows]
    resolved = [i for i, row in enumerate(rows) if row.status in RESOLVED]
    if not resolved:
        raise ValueError("Partition has no resolved reference labels.")
    truth = np.array([[label in rows[i].labels for label in LABELS] for i in resolved])
    proposed = np.array([[label in predictions[i].labels for label in LABELS] for i in resolved])
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, proposed, zero_division=0
    )
    open_rows = [i for i, row in enumerate(rows) if row.status not in RESOLVED]
    return {
        "rows": len(rows),
        "resolved_rows": len(resolved),
        "macro_f1_all_ten_labels": float(
            f1_score(truth, proposed, average="macro", zero_division=0)
        ),
        "micro_f1": float(f1_score(truth, proposed, average="micro", zero_division=0)),
        "exact_match": float(np.mean(np.all(truth == proposed, axis=1))),
        "abstained_on_resolved": sum(predictions[i].status == "uncertain" for i in resolved),
        "open_reference_rows": len(open_rows),
        "abstained_on_open": sum(predictions[i].status == "uncertain" for i in open_rows),
        "per_label": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "reference_positives": int(support[i]),
                "predicted_positives": int(proposed[:, i].sum()),
                "has_reference_positives": bool(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-historical-test", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Choose a new audit output filename.")
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if file_hash(args.annotations) != reference["source_sha256"]:
        raise ValueError("Annotation checksum differs from the frozen split reference.")
    rows, _ = reviewed_data(args.annotations, ai_annotated=True, allow_partial=True)
    verify_partitions(rows, reference["splits"])
    by_id = {row.row_id: row for row in rows}
    model = load_complaint_model(args.model)
    partitions = ["validation", "test"] if args.include_historical_test else ["validation"]
    result = {
        "protocol": "Frozen artifact and thresholds; no training or selection in this audit.",
        "limitation": "Direct AI annotations; previously examined historical partitions. "
        "Not independent human-validated accuracy. Zero-support labels cannot "
        "establish quality; fixed-label macro F1 includes them as zero.",
        "model_version": model.version,
        "artifact_sha256": file_hash(args.model),
        "annotations_sha256": file_hash(args.annotations),
        "split_integrity": "No repeated IDs, duplicate groups, or known products cross partitions.",
        "inactive_labels": [
            label for label, active in zip(LABELS, model.active, strict=True) if not active
        ],
        "partitions": {
            name: measure(model, [by_id[identity] for identity in reference["splits"][name]["ids"]])
            for name in partitions
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
