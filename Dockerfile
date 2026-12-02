FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

COPY --from=ghcr.io/astral-sh/uv:0.9.28 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

COPY migrations ./migrations
COPY seed ./seed
COPY evals ./evals
COPY examples ./examples

# Run as an unprivileged user. /models holds the downloaded embedding and
# reranking models and is a volume in compose, so they are fetched once.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /models \
    && chown app:app /models
USER app

# Tracing here is the service's own. The A2A SDK's deprecated automatic
# tracing is switched off the way the SDK asks.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    MODEL_CACHE_DIR=/models \
    OTEL_INSTRUMENTATION_A2A_SDK_ENABLED=false

EXPOSE 8080
CMD ["python", "-m", "yatendi", "serve"]
