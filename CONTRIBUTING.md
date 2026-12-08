# Contributing

FeedbackLens is an early research application. Keep the reusable Python core independent of Streamlit, and keep customer data local by default. Contributions should include a small reproducible example, meaningful tests, and documentation of changed behavior.

## Development setup

Use Python 3.11. From the source directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ui,analysis,release]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests app scripts
.\.venv\Scripts\python.exe -m ruff format --check src tests app scripts
.\.venv\Scripts\python.exe -m mypy
```

On Linux/macOS, replace `.venv\Scripts\python.exe` with `.venv/bin/python`. Research extras are optional and large; some research tests skip when those dependencies are absent. Never download datasets or model weights as part of ordinary unit tests.

## Changes and evidence

- Use synthetic fixtures; do not submit customer text, databases, secrets, model weights, or dataset caches.
- Preserve schema migrations and test both new databases and supported upgrades. Back up databases before experimenting with migrations.
- Keep raw feedback meaning, negation, and traceable duplicate records. Distinguish missing observations from zero counts.
- Fit learned transformations on training partitions only. Choose candidates and thresholds without using test results. Report label support and annotation provenance alongside F1.
- Do not describe AI annotations as human review. Do not present synthetic spike results as real incident detection accuracy.
- Review dependency and source-data terms before introducing artifacts. The MIT code license does not license external data or trained weights.
- Describe the problem, changed behavior, validation, and remaining limits in a proposed change. Follow the [code of conduct](CODE_OF_CONDUCT.md).

## Suggested starter issues

1. Add synthetic regression cases for ambiguous dates and phone masking false positives.
2. Improve keyboard navigation and labels in the dashboard, with an accessibility check.
3. Add a documented dependency lock/update process for a specific deployment platform.
4. Measure inference speed with reproducible hardware and batch-size records.
5. Improve annotation coverage for delivery, packaging, and billing with independently reviewed examples and verified source terms.
