FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    BLOG_AGENT_HOST=0.0.0.0 \
    BLOG_AGENT_DB=/app/data/blog_agent.db \
    LOG_LEVEL=INFO

WORKDIR /app

# Create non-root runtime user and writable data directory
RUN groupadd --system appgroup && useradd --system --gid appgroup appuser \
    && mkdir -p /app/data && chown -R appuser:appgroup /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY blog_agent ./blog_agent
COPY static ./static
COPY evals ./evals
COPY run.py ./run.py

RUN chown -R appuser:appgroup /app
USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python3 -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/api/health', timeout=3)"

CMD ["python3", "run.py"]
