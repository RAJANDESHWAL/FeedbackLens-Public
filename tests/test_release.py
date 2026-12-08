import json
import socket

import pytest
from typer.testing import CliRunner

from feedbacklens.cli import app
from feedbacklens.store.trend_runs import inspect_trend_run
from scripts.build_release import inspect_members


def test_packaged_demo_is_local_and_preserves_existing_directories(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Synthetic demo must not use a network connection")

    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    output = tmp_path / "demo"
    runner = CliRunner()
    result = runner.invoke(app, ["demo", "--out", str(output)])
    assert result.exit_code == 0, result.output
    saved = json.loads(result.stdout)
    assert saved["reviews"] == 1680 and saved["synthetic"] is True
    for run_id in saved["trend_runs"]:
        alerts = inspect_trend_run(
            output / "feedbacklens.sqlite3",
            run_id,
            show_alerts=True,
            label=None,
            limit=20,
            offset=0,
        )["alerts"]
        assert len(alerts) == 1
        assert (alerts[0]["start_date"], alerts[0]["end_date"]) == ("2026-02-03", "2026-02-05")
    before = (output / "demo.json").read_bytes()
    again = runner.invoke(app, ["demo", "--out", str(output)])
    assert again.exit_code == 2
    assert (output / "demo.json").read_bytes() == before


def test_release_archive_rejects_private_files():
    inspect_members(["feedbacklens-0.1.0/src/feedbacklens/cli.py", "data/samples/feedback.csv"])
    for name in (
        "../secret",
        "/root/private",
        "data/raw/reviews.csv",
        "artifacts/model.json",
        ".env",
        ".venv/site.py",
        "local.sqlite3",
        "weights.safetensors",
    ):
        with pytest.raises(ValueError):
            inspect_members([name])
