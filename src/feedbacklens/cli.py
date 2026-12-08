"""FeedbackLens command line interface."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from feedbacklens.complaints import KeywordModel, load_complaint_model
from feedbacklens.demo import create_demo
from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.pipeline import import_file
from feedbacklens.ingest.readers import read_table
from feedbacklens.ingest.schema import ColumnMapping, ImportConfig, ValidationFailure
from feedbacklens.report import create_report, get_report, list_reports
from feedbacklens.review_demo import create_review_demo
from feedbacklens.review_predictor import load_review_model
from feedbacklens.review_report import KIND, create_review_report
from feedbacklens.sentiment import load_model
from feedbacklens.store.review_analytics import (
    review_evidence,
    review_summary,
    score_reviews,
    versions,
)
from feedbacklens.store.sqlite import (
    View,
    correct_complaints,
    initialize,
    inspect_dataset,
    list_datasets,
    score_complaints,
    score_dataset,
)
from feedbacklens.store.topic_runs import (
    approve_topic,
    inspect_topic_run,
    list_topic_runs,
    run_topics,
)
from feedbacklens.store.trend_runs import (
    TrendRequest,
    create_trend_run,
    import_order_volumes,
    inspect_trend_run,
    list_trend_runs,
)
from feedbacklens.taxonomy import ComplaintStatus
from feedbacklens.topics import TopicMethod
from feedbacklens.trends import Counting, Detector, Measure, SpikeConfig, utc_day

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
Database = Annotated[Path, typer.Option("--db", help="Local SQLite database path.")]
InputFile = Annotated[Path, typer.Argument(help="Path to a local CSV, XLSX, or JSON file.")]
Sheet = Annotated[str | None, typer.Option(help="Excel worksheet name. Defaults to the first.")]
DEFAULT_DB = Path("feedbacklens.sqlite3")


class InvalidRows(StrEnum):
    REJECT = "reject"
    SKIP = "skip"


class DuplicateMode(StrEnum):
    NEAR = "near"
    EXACT = "exact"


def _json(payload: Any, *, err: bool = False) -> None:
    typer.echo(json.dumps(payload, indent=2), err=err)


@contextmanager
def _handle_errors() -> Iterator[None]:
    try:
        yield
    except ValidationFailure as error:
        _json({"error": str(error), "issues": [asdict(issue) for issue in error.issues]}, err=True)
        raise typer.Exit(2) from None
    except FeedbackLensError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from None


def _mapping(pairs: list[str]) -> ColumnMapping:
    columns: dict[str, str] = {}
    for pair in pairs:
        canonical, separator, header = pair.partition("=")
        if not separator or not canonical or not header:
            raise FeedbackLensError("Use --map canonical_field=source_header for each field.")
        if canonical in columns:
            raise FeedbackLensError("A canonical field was mapped more than once.")
        columns[canonical] = header
    return ColumnMapping(columns)


@app.command()
def init(db: Database = DEFAULT_DB) -> None:
    """Initialize an empty FeedbackLens database."""
    with _handle_errors():
        initialize(db)
        typer.echo("FeedbackLens database is ready.")


@app.command("demo")
def demo_command(
    out: Annotated[Path, typer.Option(help="New directory for synthetic demo files.")],
) -> None:
    """Create synthetic data, a scored database, trends, and a weekly report locally."""
    with _handle_errors():
        _json(create_demo(out))


@app.command()
def columns(path: InputFile, sheet: Sheet = None) -> None:
    """Show source headers to help build a mapping."""
    with _handle_errors():
        table = read_table(path, ImportConfig(sheet=sheet))
        _json({"columns": table.headers, "worksheet": table.sheet})


@app.command("review-demo")
def review_demo(
    out: Annotated[Path, typer.Option()],
) -> None:
    """Create a synthetic review dashboard database with example scores and a report."""
    with _handle_errors():
        _json(create_review_demo(out))


@app.command("review-score")
def review_score(
    dataset_id: str,
    model: Annotated[Path, typer.Option(help="Local review model JSON.")],
    db: Database = DEFAULT_DB,
) -> None:
    """Score sentiment and estimate stars for unrated reviews locally."""
    with _handle_errors():
        _json(score_reviews(db, dataset_id, load_review_model(model)))


@app.command("review-models")
def review_models(dataset_id: str, db: Database = DEFAULT_DB) -> None:
    """List stored model versions for the review analytics dataset."""
    with _handle_errors():
        _json(versions(db, dataset_id))


@app.command("review-summary")
def review_summary_command(
    dataset_id: str,
    db: Database = DEFAULT_DB,
    version: str | None = None,
    product: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> None:
    """Show sentiment counts and separate star summaries by date and product."""
    with _handle_errors():
        _json(
            review_summary(
                db,
                dataset_id,
                version,
                product_id=product,
                start=utc_day(start) if start else None,
                end=utc_day(end) if end else None,
            )
        )


@app.command("review-evidence")
def review_evidence_command(
    dataset_id: str,
    db: Database = DEFAULT_DB,
    version: str | None = None,
    product: str | None = None,
    start: str | None = None,
    end: str | None = None,
    sentiment: str | None = None,
    disagreements: bool = False,
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 50,
    offset: Annotated[int, typer.Option(min=0)] = 0,
) -> None:
    """Read the reviews behind sentiment, rating, and disagreement findings."""
    with _handle_errors():
        if sentiment not in (None, "negative", "neutral", "positive"):
            raise FeedbackLensError("Choose negative, neutral, or positive sentiment.")
        _json(
            review_evidence(
                db,
                dataset_id,
                version,
                product_id=product,
                start=utc_day(start) if start else None,
                end=utc_day(end) if end else None,
                sentiment=sentiment,
                disagreements=disagreements,
                limit=limit,
                offset=offset,
            )
        )


@app.command("review-report")
def review_report_command(
    dataset_id: str,
    week: Annotated[str, typer.Option(help="UTC start date (YYYY-MM-DD).")],
    db: Database = DEFAULT_DB,
    version: str | None = None,
    product: str | None = None,
    topic_run: str | None = None,
) -> None:
    """Store a weekly review report and print its text, figures, and evidence as JSON."""
    with _handle_errors():
        _json(
            create_review_report(
                db, dataset_id, utc_day(week), version, product_id=product, topic_run=topic_run
            )
        )


@app.command("review-reports")
def review_reports_command(dataset_id: str, db: Database = DEFAULT_DB) -> None:
    """List saved weekly review analytics reports."""
    with _handle_errors():
        _json(list_reports(db, dataset_id, kind=KIND))


@app.command("import")
def import_command(
    path: InputFile,
    mapping: Annotated[list[str], typer.Option("--map", help="Repeat field=source_header.")],
    db: Database = DEFAULT_DB,
    name: Annotated[str, typer.Option(help="Dataset display name.")] = "Feedback import",
    timezone: Annotated[str, typer.Option(help="IANA zone for dates without offsets.")] = "UTC",
    date_format: Annotated[str | None, typer.Option(help="Explicit strptime format.")] = None,
    sheet: Sheet = None,
    on_invalid: Annotated[InvalidRows, typer.Option()] = InvalidRows.REJECT,
    duplicates: Annotated[DuplicateMode, typer.Option()] = DuplicateMode.NEAR,
    near_threshold: Annotated[float, typer.Option(min=0.5, max=1.0)] = 0.9,
) -> None:
    """Validate, clean, and store feedback as a new dataset."""
    with _handle_errors():
        result = import_file(
            path,
            db,
            _mapping(mapping),
            name=name,
            config=ImportConfig(
                timezone=timezone,
                date_format=date_format,
                sheet=sheet,
                on_invalid=on_invalid,
                duplicate_mode=duplicates,
                near_threshold=near_threshold,
            ),
        )
        _json(result.as_dict())


@app.command("datasets")
def datasets_command(db: Database = DEFAULT_DB) -> None:
    """List dataset IDs, import configuration, and counts."""
    with _handle_errors():
        _json(list_datasets(db))


@app.command()
def sentiment(
    dataset_id: Annotated[str, typer.Argument(help="Dataset ID from 'import' or 'datasets'.")],
    model_path: Annotated[Path, typer.Option("--model", help="Local sentiment artifact JSON.")],
    db: Database = DEFAULT_DB,
) -> None:
    """Score a dataset using a local sentiment model."""
    with _handle_errors():
        model = load_model(model_path)
        count = score_dataset(db, dataset_id, model)
        _json({"dataset_id": dataset_id, "model_version": model.version, "scored_count": count})


@app.command()
def complaints(
    dataset_id: str,
    model_path: Annotated[
        Path | None, typer.Option("--model", help="Local complaint JSON.")
    ] = None,
    keywords: Annotated[bool, typer.Option(help="Use the untrained keyword baseline.")] = False,
    db: Database = DEFAULT_DB,
) -> None:
    """Score imported feedback for multiple complaint categories."""
    with _handle_errors():
        if (model_path is None) == (not keywords):
            raise FeedbackLensError("Choose either --model or --keywords.")
        model = load_complaint_model(model_path) if model_path is not None else KeywordModel()
        count = score_complaints(db, dataset_id, model)
        _json(
            {
                "dataset_id": dataset_id,
                "model_version": model.version,
                "model_provenance": model.provenance,
                "scored_count": count,
            }
        )


@app.command("correct-complaint")
def correct_complaint(
    dataset_id: str,
    source_row: Annotated[int, typer.Argument(min=1)],
    status: Annotated[ComplaintStatus, typer.Option()],
    labels: Annotated[
        list[str] | None, typer.Option("--label", help="Repeat to add labels.")
    ] = None,
    note: Annotated[str, typer.Option(help="Optional reason for the correction.")] = "",
    db: Database = DEFAULT_DB,
) -> None:
    """Record a reviewed decision and preserve its previous state."""
    with _handle_errors():
        number = correct_complaints(db, dataset_id, source_row, status, labels or [], note=note)
        _json({"dataset_id": dataset_id, "source_row": source_row, "correction_id": number})


@app.command()
def topics(
    dataset_id: str,
    method: Annotated[TopicMethod, typer.Option()] = TopicMethod.KMEANS,
    clusters: Annotated[int, typer.Option(min=2, max=50)] = 8,
    min_cluster_size: Annotated[int, typer.Option(min=3, max=1000)] = 5,
    checkpoint: Annotated[Path, typer.Option()] = Path("artifacts/pretrained/topic-minilm"),
    complaint_model_version: Annotated[
        str | None, typer.Option(help="Use classified complaints from this model plus corrections.")
    ] = None,
    db: Database = DEFAULT_DB,
) -> None:
    """Discover topics in the selected feedback and save the assignments."""
    with _handle_errors():
        _json(
            run_topics(
                db,
                dataset_id,
                method,
                clusters=clusters,
                min_cluster_size=min_cluster_size,
                checkpoint=checkpoint,
                complaint_model_version=complaint_model_version,
            )
        )


@app.command("topic-runs")
def topic_runs_command(dataset_id: str, db: Database = DEFAULT_DB) -> None:
    """List saved topic runs for a dataset."""
    with _handle_errors():
        _json(list_topic_runs(db, dataset_id))


@app.command("show-topics")
def show_topics(
    run_id: str,
    topic: Annotated[int | None, typer.Option(min=0)] = None,
    unclustered: Annotated[bool, typer.Option()] = False,
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 20,
    offset: Annotated[int, typer.Option(min=0)] = 0,
    db: Database = DEFAULT_DB,
) -> None:
    """Show topic names, representative feedback, or an assignment page."""
    with _handle_errors():
        if topic is not None and unclustered:
            raise FeedbackLensError("Choose either --topic or --unclustered.")
        _json(
            inspect_topic_run(
                db, run_id, topic=topic, unclustered=unclustered, limit=limit, offset=offset
            )
        )


@app.command("approve-topic")
def approve_topic_command(
    run_id: str,
    topic: Annotated[int, typer.Argument(min=0)],
    name: Annotated[str, typer.Option()],
    db: Database = DEFAULT_DB,
) -> None:
    """Approve the name of an existing topic."""
    with _handle_errors():
        _json(
            {
                "run_id": run_id,
                "topic": topic,
                "approved_name": approve_topic(db, run_id, topic, name),
            }
        )


@app.command("import-orders")
def import_orders(dataset_id: str, path: InputFile, db: Database = DEFAULT_DB) -> None:
    """Attach independent daily order counts from a CSV."""
    with _handle_errors():
        _json(import_order_volumes(db, dataset_id, path))


@app.command()
def trends(
    dataset_id: str,
    model_version: Annotated[
        str | None, typer.Option(help="Complaint scoring model version.")
    ] = None,
    corrections_only: Annotated[
        bool, typer.Option(help="Use explicitly corrected labels only.")
    ] = False,
    measure: Annotated[Measure, typer.Option()] = Measure.FEEDBACK,
    counting: Annotated[Counting, typer.Option()] = Counting.ALL,
    product_id: Annotated[str | None, typer.Option(help="Restrict to an exact product ID.")] = None,
    label: Annotated[str | None, typer.Option(help="Run only this complaint category.")] = None,
    start: Annotated[str | None, typer.Option(help="First UTC date, YYYY-MM-DD.")] = None,
    end: Annotated[str | None, typer.Option(help="Last UTC date, YYYY-MM-DD.")] = None,
    method: Annotated[Detector, typer.Option()] = Detector.Z,
    window: Annotated[int, typer.Option(min=2, max=366)] = 28,
    min_history: Annotated[int, typer.Option(min=2, max=366)] = 14,
    min_volume: Annotated[int, typer.Option(min=1)] = 30,
    min_complaints: Annotated[int, typer.Option(min=1)] = 3,
    threshold: Annotated[float, typer.Option()] = 3.0,
    min_increase: Annotated[float, typer.Option()] = 0.01,
    min_coverage: Annotated[float, typer.Option(min=0, max=1)] = 0.8,
    db: Database = DEFAULT_DB,
) -> None:
    """Save a snapshot of daily complaint rates and spike alerts."""
    with _handle_errors():
        if (model_version is None) == (not corrections_only):
            raise FeedbackLensError("Choose either --model-version or --corrections-only.")
        request = TrendRequest(
            model_version=model_version,
            measure=measure,
            counting=counting,
            product_id=product_id,
            label=label,
            start=utc_day(start) if start is not None else None,
            end=utc_day(end) if end is not None else None,
            spike=SpikeConfig(
                method,
                window,
                min_history,
                min_volume,
                min_complaints,
                threshold,
                min_increase,
                min_coverage,
            ),
        )
        _json(create_trend_run(db, dataset_id, request))


@app.command("trend-runs")
def trend_runs_command(dataset_id: str, db: Database = DEFAULT_DB) -> None:
    """List saved trend snapshots for a dataset."""
    with _handle_errors():
        _json(list_trend_runs(db, dataset_id))


@app.command("show-trends")
def show_trends(
    run_id: str,
    label: Annotated[str | None, typer.Option()] = None,
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 20,
    offset: Annotated[int, typer.Option(min=0)] = 0,
    db: Database = DEFAULT_DB,
) -> None:
    """Inspect daily rates, baselines, and missing data for a saved run."""
    with _handle_errors():
        _json(
            inspect_trend_run(
                db, run_id, show_alerts=False, label=label, limit=limit, offset=offset
            )
        )


@app.command("show-alerts")
def show_alerts_command(
    run_id: str,
    label: Annotated[str | None, typer.Option()] = None,
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 20,
    offset: Annotated[int, typer.Option(min=0)] = 0,
    evidence: Annotated[
        bool, typer.Option(help="Include stored masked feedback for each alert.")
    ] = False,
    db: Database = DEFAULT_DB,
) -> None:
    """Inspect saved alerts and their supporting feedback row numbers."""
    with _handle_errors():
        _json(
            inspect_trend_run(
                db,
                run_id,
                show_alerts=True,
                label=label,
                limit=limit,
                offset=offset,
                include_evidence=evidence,
            )
        )


@app.command()
def show(
    dataset_id: Annotated[str, typer.Argument(help="Dataset ID from 'import' or 'datasets'.")],
    db: Database = DEFAULT_DB,
    view: Annotated[View, typer.Option()] = View.FEEDBACK,
    limit: Annotated[int, typer.Option(min=1, max=1_000)] = 20,
    offset: Annotated[int, typer.Option(min=0)] = 0,
) -> None:
    """Inspect stored rows, issues, predictions, or complaint corrections."""
    with _handle_errors():
        _json(inspect_dataset(db, dataset_id, view, limit=limit, offset=offset))


@app.command("report")
def report_command(
    dataset_id: str,
    start: Annotated[str, typer.Option(help="First day of a seven-day UTC report.")],
    model_version: Annotated[str | None, typer.Option()] = None,
    sentiment_version: Annotated[str | None, typer.Option()] = None,
    product_id: Annotated[str | None, typer.Option()] = None,
    ollama_model: Annotated[str | None, typer.Option(help="Opt-in installed local model.")] = None,
    db: Database = DEFAULT_DB,
) -> None:
    """Save a weekly report; omitted model version uses complaint corrections only."""
    with _handle_errors():
        _json(
            create_report(
                db,
                dataset_id,
                utc_day(start),
                complaint_version=model_version,
                sentiment_version=sentiment_version,
                product_id=product_id,
                ollama_model=ollama_model,
            )
        )


@app.command("reports")
def reports_command(dataset_id: str, db: Database = DEFAULT_DB) -> None:
    """List saved weekly report snapshots."""
    with _handle_errors():
        _json(list_reports(db, dataset_id))


@app.command("show-report")
def show_report_command(report_id: str, db: Database = DEFAULT_DB) -> None:
    """Return report text, metrics, evidence, and narration status."""
    with _handle_errors():
        _json(get_report(db, report_id))


if __name__ == "__main__":
    app()
