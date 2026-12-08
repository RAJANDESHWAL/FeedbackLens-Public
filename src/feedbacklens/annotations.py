"""Read and validate complaint annotations without inferring missing decisions."""

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from feedbacklens.errors import FeedbackLensError
from feedbacklens.taxonomy import ComplaintLabel, ComplaintStatus, validate_annotation

LABELS = tuple(label.value for label in ComplaintLabel)
REVIEW_FIELDS = ("review_status", "reviewer_id", "annotation_notes")
AI_ANNOTATOR = "ai-codex-v1"


@dataclass(frozen=True)
class Annotation:
    row_id: str
    text: str
    status: ComplaintStatus
    labels: tuple[str, ...]
    reviewer_id: str
    source: str
    product_ids: tuple[str, ...]


def read_sheet(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        if len(fields) != len(set(fields)) or not {"id", "text", *LABELS}.issubset(fields):
            raise FeedbackLensError("Annotation CSV is missing required headers or has duplicates.")
        rows: list[dict[str, str]] = []
        ids = set()
        for number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise FeedbackLensError(f"CSV record {number} does not match the header.")
            identifier = row["id"].strip()
            if (
                identifier != row["id"]
                or not identifier
                or identifier in ids
                or not row["text"].strip()
            ):
                raise FeedbackLensError(f"CSV record {number} needs unique ID and nonempty text.")
            ids.add(identifier)
            rows.append({field: str(row[field]) for field in fields})
        return fields, rows


def collect(rows: Iterable[dict[str, str]]) -> tuple[list[Annotation], int]:
    reviewed = []
    remaining = 0
    for row in rows:
        try:
            status = row.get("review_status", "").strip()
            reviewer = row.get("reviewer_id", "").strip()
            values = {label: row[label].strip() for label in LABELS}
            if not status and not reviewer and not any(values.values()):
                remaining += 1
                continue
            if not status or not reviewer or set(values.values()) - {"0", "1"}:
                raise ValueError("Set review status, reviewer ID, and every label to 0 or 1.")
            state = ComplaintStatus(status)
            labels = validate_annotation(
                state, [key for key, value in values.items() if value == "1"]
            )
            if (
                state
                in {
                    ComplaintStatus.UNCERTAIN,
                    ComplaintStatus.OUT_OF_TAXONOMY,
                    ComplaintStatus.UNUSABLE,
                }
                and not row.get("annotation_notes", "").strip()
            ):
                raise ValueError("Add a brief note for this review status.")
        except ValueError as error:
            raise FeedbackLensError(f"Annotation ID {row['id']}: {error}") from None
        reviewed.append(
            Annotation(
                row["id"],
                row["text"],
                state,
                labels,
                reviewer,
                row.get("source", ""),
                tuple(filter(None, row.get("product_ids", "").split("|"))),
            )
        )
    return reviewed, remaining
