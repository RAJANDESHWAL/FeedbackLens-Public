# FeedbackLens

**Local review analytics for customer feedback.** See how sentiment changes by product and date, find recurring themes, and open the reviews behind each finding.

| Workspace | What you can do |
| --- | --- |
| **Overview** | Compare sentiment counts across dates and products. See customer ratings and predicted stars separately. |
| **Reviews** | Filter the underlying feedback and spot cases where predicted sentiment and stars disagree. |
| **Topics** | Find recurring themes, inspect representative reviews, and approve or rename a topic. |
| **Reports** | Save a weekly snapshot and download it as Markdown or JSON with supporting review references. |

## Try the demo

From the repository root, create a virtual environment with Python 3.11.

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install and start the dashboard.

```sh
python -m pip install -e ".[ui,analysis]"
python -m streamlit run app/review_app.py
```

Open the [local dashboard](http://127.0.0.1:8501). In **Import**, click **Load scored synthetic demo** to add 34 invented reviews. Try **Topics → Discover topics**, then generate a report in **Reports** for the week starting **2026-02-02**. Select the saved topic run to include its findings. The demo includes its own illustrative scorer. Press Ctrl+C in the terminal to stop the app.

## Use your own reviews

Import a CSV, Excel `.xlsx` sheet, or flat JSON array. Map the review text and any available date, product, and customer rating columns. Dates enable trends and weekly reporting. Use **Score** with a compatible local model JSON to predict sentiment and estimate stars for unrated reviews. Trained research weights and external datasets are kept separately. The app processes feedback locally.

Topic discovery defaults to KMeans through the `analysis` extra. BERTopic is available with the `topics` extra and a local MiniLM checkpoint.

## Development

```sh
python -m pip install -e ".[dev,ui,analysis]"
python -m pytest -q
```

The [Python core](src/feedbacklens/) handles ingestion, scoring, topics, and reports. The [Streamlit app](app/review_app.py) and [Typer CLI](src/feedbacklens/cli.py) use the same local SQLite storage.

FeedbackLens is released under the [MIT license](LICENSE). See [NOTICE](NOTICE) for third-party materials and [SECURITY](SECURITY.md) for local-use guidance.
