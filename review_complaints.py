"""Validate, merge or compare human complaint annotations."""

import argparse
import json
from collections import Counter
from pathlib import Path

from feedbacklens.annotations import LABELS, REVIEW_FIELDS, collect, read_sheet
from feedbacklens.errors import FeedbackLensError
from prepare_complaints import write_rows


def verified(path):
    fields, rows = read_sheet(path)
    reviewed, remaining = collect(rows)
    return fields, rows, reviewed, remaining


def summary(path):
    _, _, reviewed, remaining = verified(path)
    labels = Counter(label for row in reviewed for label in row.labels)
    return {
        "reviewed": len(reviewed),
        "unreviewed": remaining,
        "statuses": Counter(row.status for row in reviewed),
        "label_counts": {label: labels[label] for label in LABELS},
    }


def merge(master, batch, target):
    fields, rows, reviewed, _ = verified(master)
    _, updates, new, _ = verified(batch)
    if target.resolve() in {master.resolve(), batch.resolve()} or target.exists():
        raise FeedbackLensError("Choose a new output to preserve both input workbooks.")
    by_id = {row["id"]: row for row in rows}
    already = {row.row_id for row in reviewed}
    changed = {row.row_id for row in new}
    for update in updates:
        identifier = update["id"]
        if identifier not in by_id or by_id[identifier]["text"] != update["text"]:
            raise FeedbackLensError(f"Batch has an unknown ID or changed text at ID {identifier}.")
        if identifier in changed:
            annotation = {key: update.get(key, "") for key in (*LABELS, *REVIEW_FIELDS)}
            existing = by_id[identifier]
            if identifier in already and any(
                existing.get(key, "") != v for key, v in annotation.items()
            ):
                raise FeedbackLensError(
                    f"Conflicting review at ID {identifier}. Resolve it explicitly."
                )
            existing.update(annotation)
    verified_fields = [*fields, *(field for field in REVIEW_FIELDS if field not in fields)]
    write_rows(
        target,
        verified_fields,
        [{key: row.get(key, "") for key in verified_fields} for row in rows],
    )
    return summary(target)


def agreement(first, second):
    _, _, reviewed_a, _ = verified(first)
    _, _, reviewed_b, _ = verified(second)
    a = {row.row_id: row for row in reviewed_a}
    b = {row.row_id: row for row in reviewed_b}
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise FeedbackLensError("No commonly reviewed IDs.")
    if any(a[key].text != b[key].text for key in shared):
        raise FeedbackLensError("A shared ID has different review text.")
    usable = {"classified", "none"}
    resolved = [key for key in shared if a[key].status in usable and b[key].status in usable]
    details = {}
    for label in LABELS:
        pair = Counter((label in a[key].labels, label in b[key].labels) for key in resolved)
        n = len(resolved)
        observed = (pair[True, True] + pair[False, False]) / n if n else None
        p_a = (pair[True, True] + pair[True, False]) / n if n else 0
        p_b = (pair[True, True] + pair[False, True]) / n if n else 0
        expected = p_a * p_b + (1 - p_a) * (1 - p_b)
        details[label] = {
            "positive_both": pair[True, True],
            "positive_first_only": pair[True, False],
            "positive_second_only": pair[False, True],
            "negative_both": pair[False, False],
            "agreement": observed,
            "cohen_kappa": (
                (observed - expected) / (1 - expected)
                if observed is not None and expected < 1
                else None
            ),
        }
    same_reviewer = sum(a[key].reviewer_id == b[key].reviewer_id for key in shared)
    return {
        "common_reviewed": len(shared),
        "resolved_by_both": len(resolved),
        "same_reviewer_ids": same_reviewer,
        "different_reviewer_ids": len(shared) - same_reviewer,
        "status_agreement": sum(a[key].status == b[key].status for key in shared) / len(shared),
        "per_label": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("file", type=Path)
    combine = commands.add_parser("merge")
    compare = commands.add_parser("agreement")
    for sub in (combine, compare):
        sub.add_argument("first", type=Path)
        sub.add_argument("second", type=Path)
    combine.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "check":
            result = summary(args.file)
        elif args.command == "merge":
            result = merge(args.first, args.second, args.out)
        else:
            result = agreement(args.first, args.second)
    except (OSError, FeedbackLensError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
