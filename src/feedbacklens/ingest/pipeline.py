"""Prepare and import local feedback without depending on any user interface."""

from dataclasses import asdict
from pathlib import Path

from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.cleaning import clean_text
from feedbacklens.ingest.duplicates import identify_duplicates
from feedbacklens.ingest.readers import read_table
from feedbacklens.ingest.schema import (
    ColumnMapping,
    ImportConfig,
    ImportResult,
    PreparedImport,
    ValidationFailure,
)
from feedbacklens.ingest.validation import validate_rows
from feedbacklens.store.sqlite import persist_import


def prepare_import(path: Path, mapping: ColumnMapping, config: ImportConfig) -> PreparedImport:
    table = read_table(path, config)
    records, issues = validate_rows(table, mapping, config)
    if issues and (config.on_invalid == "reject" or not records):
        raise ValidationFailure(issues)
    links = identify_duplicates(records, config)
    return PreparedImport(
        records=records,
        issues=issues,
        links=links,
        input_count=len(table.rows),
        metadata={
            **asdict(config),
            "sheet": clean_text(table.sheet) if table.sheet else None,
            "format": path.suffix.lower().lstrip("."),
            "rating_scale": [1, 5],
            "duplicate_algorithm": "clean-text-casefold-token-jaccard-prefix-v2",
            "language_algorithm": "local-english-hinglish-heuristics-v1",
        },
    )


def import_file(
    path: Path,
    database: Path,
    mapping: ColumnMapping,
    *,
    name: str = "Feedback import",
    config: ImportConfig | None = None,
) -> ImportResult:
    if not name.strip() or len(name) > 200:
        raise FeedbackLensError("Dataset name must be between 1 and 200 characters.")
    try:
        same_file = database.resolve() == path.resolve() or (
            database.exists() and path.exists() and database.samefile(path)
        )
    except OSError:
        raise FeedbackLensError("Could not compare the input and database paths.") from None
    if same_file:
        raise FeedbackLensError("Input file and database must be different paths.")
    prepared = prepare_import(path, mapping, config or ImportConfig())
    return persist_import(database, clean_text(name), mapping, prepared)
