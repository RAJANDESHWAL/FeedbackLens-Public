"""Row validation; optional missing dates and supplied invalid dates are distinct."""

import math
import re
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from feedbacklens.ingest.cleaning import clean_text, detect_language
from feedbacklens.ingest.readers import SourceTable
from feedbacklens.ingest.schema import (
    ColumnMapping,
    FeedbackRecord,
    ImportConfig,
    ValidationIssue,
)

ISO_DATE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?"
    r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?)?"
)


def is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def parse_timestamp(value: Any, config: ImportConfig) -> str | None:
    if is_missing(value):
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, datetime.min.time())
    elif isinstance(value, str):
        value = value.strip()
        if config.date_format:
            parsed = datetime.strptime(value, config.date_format)
        elif ISO_DATE.fullmatch(value):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        else:
            raise ValueError("Use an ISO date/time or supply --date-format explicitly.")
    else:
        raise ValueError("Dates must be ISO strings or Excel date cells, not numeric serials.")
    if parsed.tzinfo is None:
        zone = ZoneInfo(config.timezone)
        first, second = parsed.replace(tzinfo=zone, fold=0), parsed.replace(tzinfo=zone, fold=1)
        if first.utcoffset() != second.utcoffset():
            raise ValueError("Ambiguous or nonexistent local time; supply an explicit UTC offset.")
        parsed = first
    return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")


def validate_rows(
    table: SourceTable, mapping: ColumnMapping, config: ImportConfig
) -> tuple[list[FeedbackRecord], list[ValidationIssue]]:
    mapping.validate(table.headers)
    records = []
    issues: list[ValidationIssue] = []
    for number, source in table.rows:
        row = {canonical: source.get(column) for canonical, column in mapping.columns.items()}
        row_issues: list[ValidationIssue] = []

        def issue(
            field: str,
            code: str,
            message: str,
            number: int = number,
            row_issues: list[ValidationIssue] = row_issues,
        ) -> None:
            row_issues.append(ValidationIssue(number, field, code, message))

        text = row.get("text")
        cleaned = ""
        if is_missing(text):
            issue("text", "missing_text", "Feedback text is required.")
        elif not isinstance(text, str):
            issue("text", "invalid_text", "Feedback text must be a string.")
        elif len(text) > config.max_text_chars:
            issue("text", "text_too_long", "Feedback text exceeds the configured character limit.")
        else:
            cleaned = clean_text(text)
            if not cleaned or not any(not c.isspace() and c.isprintable() for c in cleaned):
                issue("text", "missing_text", "Feedback text is empty after cleaning.")
        timestamp = None
        try:
            timestamp = parse_timestamp(row.get("timestamp"), config)
        except (ValueError, OverflowError):
            issue(
                "timestamp",
                "invalid_timestamp",
                "Invalid supplied date. Use ISO dates or --date-format. "
                "DST conflicts need an offset.",
            )
        rating = None
        value = row.get("rating")
        if not is_missing(value):
            try:
                if isinstance(value, bool) or not isinstance(value, str | int | float):
                    raise ValueError
                rating = float(value)
                if not math.isfinite(rating) or not 1 <= rating <= 5:
                    raise ValueError
            except (ValueError, TypeError, OverflowError):
                issue("rating", "invalid_rating", "Rating must be a finite number from 1 to 5.")
        metadata: dict[str, str | None] = {}
        for field in ("product_id", "product_name", "source"):
            value = row.get(field)
            metadata[field] = None
            if is_missing(value):
                continue
            if isinstance(value, bool) or not isinstance(value, str | int | float):
                issue(field, "invalid_metadata", "Expected text or a finite numeric identifier.")
            elif isinstance(value, float) and not math.isfinite(value):
                issue(field, "invalid_metadata", "Metadata numbers must be finite.")
            elif len(str(value)) > 500:
                issue(field, "metadata_too_long", "Metadata exceeds the 500-character limit.")
            else:
                # Keep ordinary numeric SKU strings distinct. Use only product identifiers here.
                metadata[field] = (
                    str(value).strip() if field == "product_id" else clean_text(str(value))
                ) or None
        if row_issues:
            issues.extend(row_issues)
        else:
            records.append(
                FeedbackRecord(
                    source_row=number,
                    text_clean=cleaned,
                    timestamp=timestamp,
                    rating=rating,
                    language=detect_language(cleaned),
                    **metadata,
                )
            )
    return records, issues
