# Changelog

## 0.2.0 — local review analytics candidate (2026-12-02)

- Added the review workspace for sentiment by date and product, observed and predicted stars, and recurring topics with supporting reviews.
- Exported the selected Logistic Regression pair to portable JSON for local inference. The release includes a separate synthetic demo.
- Added weekly review report snapshots and Markdown and JSON exports. SQLite schema 7 stores the new predictions alongside existing data.

## 0.1.0 — local release candidate (2026-12-01)

- CSV, XLSX, and flat JSON ingestion with column mapping, validation, local cleaning/masking, language heuristics, and duplicate links.
- SQLite schema migrations, local sentiment and multi-label complaint inference, corrections, topic approval, complaint rates, spike alerts, and saved weekly reports.
- Local Streamlit dashboard and optional local Ollama narration.
- Research scripts and notebooks with measured comparisons and explicit annotation/evaluation limitations; external datasets and trained weights are excluded from release archives.
- Self-contained `feedbacklens demo`, synthetic screenshots, MIT code license, contribution/security guidance, Docker/Compose files, and CI configuration.
- Allowlisted distribution build, archive-content checks, hashes, and installation verification. This candidate has not been published.
