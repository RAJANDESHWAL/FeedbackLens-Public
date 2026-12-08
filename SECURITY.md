# Security and privacy

FeedbackLens is an early local application. Use the dashboard on loopback, where it is reachable from your own machine. The supplied Compose configuration publishes only `127.0.0.1:8501`. The app has no login or tenant isolation.

- The normal ingestion, local scoring, clustering, trend, and deterministic reporting paths process data locally. Dependency/model downloads require network access and are separate from feedback processing.
- Ollama narration is optional and explicitly invoked. It sends the prepared report context to a local Ollama service. No hosted narration provider is configured by default.
- Regex masking is limited PII masking, not anonymization. Keep uploaded files, databases, exports, backups, and model research artifacts private. Product IDs and mapped headers can still contain sensitive information.
- SQLite is not encrypted by the application. Use appropriate filesystem permissions and storage encryption. Back up the database while the application is stopped before upgrades.
- Use only trusted model artifacts and Python dependencies. Do not execute untrusted notebooks or load untrusted pickle/joblib files.
- Streamlit telemetry is disabled in the checked-in configuration and Docker environment. No cloud experiment tracking is configured.

There is no public security reporting address configured for this local candidate. A public release requires a private reporting channel and a dependency vulnerability review. Do not include private feedback, credentials, or a working exploit against another person's system in public issues. Automated tests and package checks are not a security audit.
