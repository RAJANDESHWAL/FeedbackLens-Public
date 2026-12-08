FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    FEEDBACKLENS_DB=/data/feedbacklens.sqlite3
WORKDIR /opt/feedbacklens
COPY pyproject.toml README.md LICENSE NOTICE MANIFEST.in ./
COPY src/feedbacklens ./src/feedbacklens
COPY app ./app
COPY .streamlit ./.streamlit
COPY data/samples ./data/samples
RUN python -m pip install --no-cache-dir ".[ui,analysis]" \
    && useradd --create-home --uid 10001 feedbacklens \
    && mkdir /data \
    && chown feedbacklens:feedbacklens /data
USER feedbacklens
VOLUME ["/data"]
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"
CMD ["python", "-m", "streamlit", "run", "app/review_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
