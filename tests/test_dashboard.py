from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def widget(elements, label):
    return next(item for item in elements if item.label == label)


def test_dashboard_upload_analysis_corrections_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACKLENS_DB", str(tmp_path / "ui.sqlite3"))
    app = AppTest.from_file(Path("app/streamlit_app.py").resolve(), default_timeout=40).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Import").run()
    app.file_uploader[0].set_value(
        (
            "reviews.csv",
            (
                b"Review,Date,SKU\narrived late,2026-01-08,A\nworks great,2026-01-08,A\n"
                b"battery dies fast,2026-01-09,B\n"
            ),
            "text/csv",
        )
    ).run()
    widget(app.selectbox, "Text").set_value("Review")
    widget(app.selectbox, "Timestamp").set_value("Date")
    widget(app.selectbox, "Product id").set_value("SKU")
    widget(app.button, "Validate and import").click().run()
    assert not app.exception and not app.error
    assert "Imported 3 reviews" in app.success[0].value
    app.sidebar.radio[0].set_value("Analysis").run()
    widget(app.selectbox, "Complaint method").set_value("Keyword baseline (demo)")
    widget(app.button, "Run complaints").click().run()
    assert not app.exception and not app.error
    app.sidebar.radio[0].set_value("Overview").run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "3"
    app.sidebar.radio[0].set_value("Reviews").run()
    widget(app.selectbox, "Reviewed decision").set_value("none")
    widget(app.button, "Save correction").click().run()
    assert not app.exception and not app.error
    assert "Correction saved" in app.success[0].value
    app.sidebar.radio[0].set_value("Reports").run()
    widget(app.date_input, "Week starting (UTC)").set_value(date(2026, 1, 8))
    widget(app.button, "Generate weekly report").click().run()
    assert not app.exception and not app.error
    assert "Observed reviews: 3" in app.text[0].value
    assert len(app.get("download_button")) == 2
    app.sidebar.radio[0].set_value("Trends").run()
    widget(app.button, "Compute trends").click().run()
    assert not app.exception and not app.error
    assert "0 alerts" in app.success[0].value
    app.sidebar.radio[0].set_value("Topics").run()
    assert not app.exception


def test_dashboard_invalid_upload_visible_and_sample_button(tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACKLENS_DB", str(tmp_path / "invalid.sqlite3"))
    app = AppTest.from_file(Path("app/streamlit_app.py").resolve(), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Import").run()
    app.file_uploader[0].set_value(("bad.csv", b"Text,Date\nhello,not-a-date", "text/csv")).run()
    widget(app.selectbox, "Text").set_value("Text")
    widget(app.selectbox, "Timestamp").set_value("Date")
    widget(app.button, "Validate and import").click().run()
    assert not app.exception
    assert "Validation failed" in app.error[0].value
    app.file_uploader[0].clear().run()
    widget(app.button, "Import synthetic sample").click().run()
    assert not app.exception and not app.error
    assert "synthetic reviews" in app.success[0].value


def test_dashboard_topic_approval(tmp_path, monkeypatch):
    from feedbacklens.ingest.pipeline import import_file
    from feedbacklens.ingest.schema import ColumnMapping

    db = tmp_path / "topics.sqlite3"
    import_file(Path("data/samples/topics.csv"), db, ColumnMapping({"text": "Review"}))
    monkeypatch.setenv("FEEDBACKLENS_DB", str(db))
    app = AppTest.from_file(Path("app/streamlit_app.py").resolve(), default_timeout=60).run()
    app.sidebar.radio[0].set_value("Topics").run()
    widget(app.button, "Discover topics").click().run()
    assert not app.exception and not app.error
    widget(app.text_input, "Topic name").set_value("Reviewed delivery topic")
    widget(app.button, "Approve name").click().run()
    assert not app.exception and not app.error
    assert "Topic name approved" in app.success[0].value


def test_overview_handles_extreme_dates_without_losing_totals(tmp_path, monkeypatch):
    from feedbacklens.ingest.pipeline import import_file
    from feedbacklens.ingest.schema import ColumnMapping

    db = tmp_path / "old-dates.sqlite3"
    source = tmp_path / "dated.csv"
    source.write_text("text,date\nold,0001-01-01\npast,1700-01-01\nfuture,2200-01-01\n")
    import_file(source, db, ColumnMapping({"text": "text", "timestamp": "date"}))
    monkeypatch.setenv("FEEDBACKLENS_DB", str(db))
    app = AppTest.from_file(Path("app/streamlit_app.py").resolve(), default_timeout=30).run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "3"
    assert "outside the chart" in app.warning[0].value
    assert any("3,660" in item.value for item in app.info)
