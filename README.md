# FeedbackLens

FeedbackLens is a local dashboard and CLI for customer review analytics. Import CSV, XLSX, or flat JSON, inspect sentiment by date and product, explore recurring topics, and export weekly reports. The dashboard keeps customer ratings separate from model estimates.

## Run the synthetic demo

Use Python 3.11 from the repository root.

```text
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on PowerShell or `source .venv/bin/activate` on Linux or macOS, then run:

```text
python -m pip install -e ".[ui,analysis]"
python -m streamlit run app/review_app.py
```

Open http://127.0.0.1:8501 and choose **Import ? Load scored synthetic demo**. Explore **Overview**, **Reviews**, **Topics**, and **Reports**. The demo works with the included synthetic scoring logic. For your own data, use **Import** to map your columns and **Score** with a compatible local model JSON. Trained models and external datasets are kept in local research storage.

## Development

Install the development dependencies with `python -m pip install -e ".[dev,ui,analysis]"`, then run `python -m pytest -q`. The `topics` extra supports optional BERTopic with a locally prepared MiniLM checkpoint. KMeans is available through the `analysis` extra.

FeedbackLens is released under the [MIT license](LICENSE). See [NOTICE](NOTICE) for third-party materials and [SECURITY](SECURITY.md) for local-use guidance.
