"""Capture a real local synthetic dashboard; requires optional Playwright and Chromium."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from feedbacklens.demo import create_demo
from feedbacklens.review_demo import create_review_demo


def capture(out, demo, browser_path=None, *, review=False):
    from playwright.sync_api import sync_playwright

    root = Path(__file__).resolve().parents[1]
    saved = create_review_demo(demo) if review else create_demo(demo)
    entry = "review_app.py" if review else "streamlit_app.py"
    out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    database = Path(saved["database"])
    display_path = database.relative_to(root) if database.is_relative_to(root) else database
    env = dict(os.environ, FEEDBACKLENS_DB=str(display_path))
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    with (demo / "dashboard.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(root / "app" / entry),
                "--server.address=127.0.0.1",
                f"--server.port={port}",
                "--browser.gatherUsageStats=false",
                "--server.headless=true",
            ],
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(60):
                if process.poll() is not None:
                    raise RuntimeError("Dashboard stopped; inspect the demo dashboard.log")
                try:
                    with urllib.request.urlopen(address + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.5)
            else:
                raise RuntimeError("Dashboard did not become healthy")
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=browser_path, headless=True)
                page = browser.new_page(viewport={"width": 1440, "height": 1100})
                external = []

                def local_only(route):
                    url = route.request.url
                    if url.startswith((address + "/", "data:", "blob:")):
                        route.continue_()
                    else:
                        external.append(url)
                        route.abort()

                page.route("**/*", local_only)
                page.goto(address)
                page.get_by_role("heading", name="FeedbackLens", exact=True).wait_for()
                page.locator('[data-testid="stMetricValue"]').first.wait_for()
                print(
                    "Dashboard metrics:",
                    page.locator('[data-testid="stMetricValue"]').all_text_contents(),
                )
                if review:
                    page.get_by_text("Predicted star average", exact=True).wait_for()
                    page.locator('[data-testid="stDataFrame"]').first.wait_for()
                    page.wait_for_load_state("networkidle")
                    page.screenshot(path=str(out / "review-overview.png"), full_page=True)
                    page.get_by_text("Reports", exact=True).click()
                    report = page.get_by_role("heading", name="Weekly review reports")
                    report.wait_for()
                    button = page.get_by_role("button", name="Download report", exact=True)
                    button.wait_for()
                    page.screenshot(path=str(out / "review-report.png"), full_page=True)
                    with page.expect_download() as download:
                        button.click()
                    assert download.value.suggested_filename == "weekly-reviews.md"
                    assert (
                        download.value.path()
                        .read_text(encoding="utf-8")
                        .startswith("# Weekly review report")
                    )
                    with page.expect_download() as download:
                        page.get_by_role("button", name="Download metrics and evidence").click()
                    assert download.value.suggested_filename == "weekly-review-metrics.json"
                    metrics = json.loads(download.value.path().read_text(encoding="utf-8"))
                    assert (
                        metrics["kind"] == "review-analytics-v1" and metrics["current"]["reviews"]
                    )
                else:
                    page.get_by_text("Decision coverage", exact=True).wait_for(timeout=60000)
                    page.locator('[data-testid="stDataFrame"]').first.wait_for()
                    page.wait_for_load_state("networkidle")
                    page.screenshot(path=str(out / "overview.png"), full_page=True)
                    page.get_by_text("Trends", exact=True).click()
                    page.get_by_role("heading", name="Trends and spike alerts").wait_for()
                    alert = page.get_by_text("delivery · 2026-02-03 to 2026-02-05", exact=True)
                    alert.wait_for()
                    alert.scroll_into_view_if_needed()
                    page.wait_for_load_state("networkidle")
                    page.screenshot(path=str(out / "trends.png"), full_page=True)
                if page.locator('[data-testid="stException"]').count():
                    raise RuntimeError("Dashboard displayed an exception")
                browser.close()
                print(json.dumps({"screenshots": str(out), "external_requests_blocked": external}))
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    process.terminate()
                process.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/assets"))
    parser.add_argument("--demo", type=Path, required=True, help="New directory for synthetic data")
    parser.add_argument("--browser", help="Optional existing Chromium executable")
    parser.add_argument("--review", action="store_true", help="Capture the review analytics app")
    args = parser.parse_args()
    capture(args.out, args.demo, args.browser, review=args.review)
