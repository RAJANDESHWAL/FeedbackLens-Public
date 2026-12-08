"""SQLite tables for imported feedback and local predictions and corrections."""

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)

metadata = MetaData()

reports = Table(
    "reports",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("dataset_id", ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False),
    Column("created_at", String, nullable=False),
    Column("period_start", String(10), nullable=False),
    Column("period_end", String(10), nullable=False),
    Column("metrics_json", JSON, nullable=False),
    Column("report_text", Text, nullable=False),
    Column("narration_status", String, nullable=False),
)

datasets = Table(
    "datasets",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("name", Text, nullable=False),
    Column("created_at", String, nullable=False),
    Column("column_mapping_json", JSON, nullable=False),
    Column("import_metadata_json", JSON, nullable=False),
    Column("input_count", Integer, nullable=False),
    Column("imported_count", Integer, nullable=False),
    Column("rejected_count", Integer, nullable=False),
    Column("missing_date_count", Integer, nullable=False),
    Column("duplicate_group_count", Integer, nullable=False),
    Column("duplicate_link_count", Integer, nullable=False),
    CheckConstraint("input_count = imported_count + rejected_count"),
)

feedback = Table(
    "feedback",
    metadata,
    Column("dataset_id", ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True),
    Column("source_row", Integer, primary_key=True),
    Column("text_clean", Text, nullable=False),
    Column("timestamp", String),
    Column("product_id", Text),
    Column("product_name", Text),
    Column("rating", Float),
    Column("source", Text),
    Column("language", String, nullable=False),
    Column("dup_group_id", String),
    CheckConstraint("source_row > 0"),
    CheckConstraint("rating IS NULL OR rating BETWEEN 1 AND 5"),
)

duplicate_links = Table(
    "duplicate_links",
    metadata,
    Column("dataset_id", String(32), primary_key=True),
    Column("source_row", Integer, primary_key=True),
    Column("matched_source_row", Integer, primary_key=True),
    Column("kind", String, nullable=False),
    Column("score", Float, nullable=False),
    ForeignKeyConstraint(
        ["dataset_id", "source_row"],
        ["feedback.dataset_id", "feedback.source_row"],
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["dataset_id", "matched_source_row"],
        ["feedback.dataset_id", "feedback.source_row"],
        ondelete="CASCADE",
    ),
    CheckConstraint("matched_source_row < source_row"),
    CheckConstraint("kind IN ('exact', 'near')"),
    CheckConstraint("score BETWEEN 0 AND 1"),
)

import_issues = Table(
    "import_issues",
    metadata,
    Column("dataset_id", ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True),
    Column("source_row", Integer, primary_key=True),
    Column("field", String, primary_key=True),
    Column("code", String, nullable=False),
    Column("message", Text, nullable=False),
)

predictions = Table(
    "predictions",
    metadata,
    Column("dataset_id", String(32), primary_key=True),
    Column("source_row", Integer, primary_key=True),
    Column("model_version", String, primary_key=True),
    Column("sentiment", String, nullable=False),
    Column("sentiment_conf", Float, nullable=False),
    Column("created_at", String, nullable=False),
    ForeignKeyConstraint(
        ["dataset_id", "source_row"],
        ["feedback.dataset_id", "feedback.source_row"],
        ondelete="CASCADE",
    ),
    CheckConstraint("sentiment IN ('negative', 'neutral', 'positive')"),
    CheckConstraint("sentiment_conf BETWEEN 0 AND 1"),
)

review_scores = Table(
    "review_scores",
    metadata,
    Column("dataset_id", String(32), primary_key=True),
    Column("source_row", Integer, primary_key=True),
    Column("model_version", String, primary_key=True),
    Column("model_name", String, nullable=False),
    Column("sentiment", String, nullable=False),
    Column("sentiment_confidence", Float, nullable=False),
    Column("predicted_stars", Integer),
    Column("sentiment_rating_agree", Integer),
    ForeignKeyConstraint(
        ["dataset_id", "source_row"],
        ["feedback.dataset_id", "feedback.source_row"],
        ondelete="CASCADE",
    ),
    CheckConstraint("sentiment IN ('negative', 'neutral', 'positive')"),
    CheckConstraint("sentiment_confidence BETWEEN 0 AND 1"),
    CheckConstraint("predicted_stars BETWEEN 1 AND 5"),
    CheckConstraint("sentiment_rating_agree IN (0, 1)"),
    CheckConstraint("(predicted_stars IS NULL) = (sentiment_rating_agree IS NULL)"),
)

complaint_predictions = Table(
    "complaint_predictions",
    metadata,
    Column("dataset_id", String(32), primary_key=True),
    Column("source_row", Integer, primary_key=True),
    Column("model_version", String, primary_key=True),
    Column("status", String, nullable=False),
    Column("labels", JSON, nullable=False),
    Column("scores", JSON, nullable=False),
    Column("created_at", String, nullable=False),
    ForeignKeyConstraint(
        ["dataset_id", "source_row"],
        ["feedback.dataset_id", "feedback.source_row"],
        ondelete="CASCADE",
    ),
    CheckConstraint("status IN ('classified', 'none', 'uncertain')"),
)

complaint_corrections = Table(
    "complaint_corrections",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("dataset_id", String(32), nullable=False, index=True),
    Column("source_row", Integer, nullable=False),
    Column("model_version", String),
    Column("old_status", String),
    Column("old_labels", JSON, nullable=False),
    Column("new_status", String, nullable=False),
    Column("new_labels", JSON, nullable=False),
    Column("note", Text, nullable=False),
    Column("created_at", String, nullable=False),
    ForeignKeyConstraint(
        ["dataset_id", "source_row"],
        ["feedback.dataset_id", "feedback.source_row"],
        ondelete="CASCADE",
    ),
    CheckConstraint(
        "new_status IN ('classified', 'none', 'out_of_taxonomy', 'uncertain', 'unusable')"
    ),
)

topic_runs = Table(
    "topic_runs",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("dataset_id", ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("method", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("settings", JSON, nullable=False),
    Column("summary", JSON, nullable=False),
    UniqueConstraint("id", "dataset_id"),
)

topics = Table(
    "topics",
    metadata,
    Column("run_id", ForeignKey("topic_runs.id", ondelete="CASCADE"), primary_key=True),
    Column("number", Integer, primary_key=True),
    Column("suggested_name", Text, nullable=False),
    Column("approved_name", Text),
    Column("approved_at", String),
    Column("keywords", JSON, nullable=False),
    Column("representative_rows", JSON, nullable=False),
    Column("coherence", Float),
)

feedback_topics = Table(
    "feedback_topics",
    metadata,
    Column("run_id", String(32), primary_key=True),
    Column("dataset_id", String(32), nullable=False),
    Column("source_row", Integer, primary_key=True),
    Column("topic_number", Integer),
    Column("score", Float),
    ForeignKeyConstraint(
        ["run_id", "dataset_id"], ["topic_runs.id", "topic_runs.dataset_id"], ondelete="CASCADE"
    ),
    ForeignKeyConstraint(
        ["dataset_id", "source_row"],
        ["feedback.dataset_id", "feedback.source_row"],
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["run_id", "topic_number"], ["topics.run_id", "topics.number"], ondelete="CASCADE"
    ),
    CheckConstraint(
        "(topic_number IS NULL AND score IS NULL) OR "
        "(topic_number IS NOT NULL AND score IS NOT NULL AND score BETWEEN 0 AND 1)"
    ),
)

order_volumes = Table(
    "order_volumes",
    metadata,
    Column("dataset_id", ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True),
    Column("day", String(10), primary_key=True),
    # Empty product ID means an explicitly supplied dataset-wide order count.
    Column("product_scope", Text, primary_key=True),
    Column("order_count", Integer, nullable=False),
    CheckConstraint("order_count >= 0"),
)

trend_runs = Table(
    "trend_runs",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("dataset_id", ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("created_at", String, nullable=False),
    Column("settings", JSON, nullable=False),
    Column("summary", JSON, nullable=False),
)

daily_metrics = Table(
    "daily_metrics",
    metadata,
    Column("run_id", ForeignKey("trend_runs.id", ondelete="CASCADE"), primary_key=True),
    Column("label", String, primary_key=True),
    Column("day", String(10), primary_key=True),
    Column("complaint_count", Integer),
    Column("denominator", Integer),
    Column("feedback_count", Integer, nullable=False),
    Column("eligible_count", Integer, nullable=False),
    Column("excluded_count", Integer, nullable=False),
    Column("duplicates_omitted", Integer, nullable=False),
    Column("status", String, nullable=False),
    Column("rate", Float),
    Column("baseline", Float),
    Column("score", Float),
    Column("detection_status", String, nullable=False),
)

alerts = Table(
    "alerts",
    metadata,
    Column("run_id", ForeignKey("trend_runs.id", ondelete="CASCADE"), primary_key=True),
    Column("label", String, primary_key=True),
    Column("start_date", String(10), primary_key=True),
    Column("end_date", String(10), nullable=False),
    Column("peak_date", String(10), nullable=False),
    Column("baseline", Float, nullable=False),
    Column("peak_rate", Float, nullable=False),
    Column("absolute_increase", Float, nullable=False),
    Column("relative_increase", Float),
    Column("affected_products", JSON, nullable=False),
    Column("unknown_product_complaints", Integer, nullable=False),
    Column("evidence_source_rows", JSON, nullable=False),
    Column("status", String, nullable=False),
)
