"""Canonical ingestion schema and configuration."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from feedbacklens.errors import FeedbackLensError

CANONICAL_FIELDS = frozenset(
    {"text", "timestamp", "product_id", "product_name", "rating", "source"}
)


@dataclass(frozen=True)
class ColumnMapping:
    """Maps canonical names to source header names; text must be explicit."""

    columns: dict[str, str]

    def validate(self, headers: list[str]) -> None:
        if "text" not in self.columns:
            raise FeedbackLensError("Column mapping must include text=<source column>.")
        if set(self.columns) - CANONICAL_FIELDS:
            raise FeedbackLensError("Mapping contains an unsupported canonical field.")
        if any(not isinstance(value, str) or not value for value in self.columns.values()):
            raise FeedbackLensError("Mapped source columns must be nonempty strings.")
        if len(set(self.columns.values())) != len(self.columns):
            raise FeedbackLensError("Each source column can map to only one canonical field.")
        if set(self.columns.values()) - set(headers):
            raise FeedbackLensError("A mapped column is absent. Use 'columns' to inspect headers.")


@dataclass(frozen=True)
class ImportConfig:
    timezone: str = "UTC"
    date_format: str | None = None
    on_invalid: str = "reject"
    duplicate_mode: str = "near"
    near_threshold: float = 0.9
    sheet: str | None = None
    max_rows: int = 10_000
    max_file_bytes: int = 25 * 1024 * 1024
    max_text_chars: int = 20_000
    max_near_comparisons: int = 500_000

    def validate(self) -> None:
        if self.on_invalid not in {"reject", "skip"}:
            raise FeedbackLensError("on_invalid must be reject or skip.")
        if self.duplicate_mode not in {"near", "exact"}:
            raise FeedbackLensError("duplicate_mode must be near or exact.")
        if not 0.5 <= self.near_threshold <= 1.0:
            raise FeedbackLensError("near_threshold must be between 0.5 and 1.0.")
        limits = self.max_rows, self.max_file_bytes, self.max_text_chars, self.max_near_comparisons
        if min(limits) < 1:
            raise FeedbackLensError("Import resource limits must be positive.")
        if self.date_format is not None and not all(
            token in self.date_format for token in ("%Y", "%m", "%d")
        ):
            raise FeedbackLensError("date_format must contain %Y, %m, and %d.")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError):
            raise FeedbackLensError(
                "Unknown timezone. Use an IANA name such as Asia/Kolkata."
            ) from None


@dataclass(frozen=True)
class ValidationIssue:
    source_row: int
    field: str
    code: str
    message: str


class ValidationFailure(FeedbackLensError):
    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = issues
        super().__init__(f"Validation failed for {len({i.source_row for i in issues})} row(s).")


@dataclass
class FeedbackRecord:
    source_row: int
    text_clean: str
    timestamp: str | None = None
    product_id: str | None = None
    product_name: str | None = None
    rating: float | None = None
    source: str | None = None
    language: str = "und"
    dup_group_id: str | None = None


@dataclass(frozen=True)
class DuplicateLink:
    source_row: int
    matched_source_row: int
    kind: Literal["exact", "near"]
    score: float


@dataclass
class PreparedImport:
    records: list[FeedbackRecord]
    issues: list[ValidationIssue]
    links: list[DuplicateLink]
    input_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImportResult:
    dataset_id: str
    input_count: int
    imported_count: int
    rejected_count: int
    missing_date_count: int
    duplicate_group_count: int
    duplicate_link_count: int
    issues: list[ValidationIssue]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
