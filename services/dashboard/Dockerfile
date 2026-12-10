FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY packages/common/pyproject.toml packages/common/pyproject.toml
COPY packages/features/pyproject.toml packages/features/pyproject.toml
COPY services/ingestion/pyproject.toml services/ingestion/pyproject.toml
COPY services/engine/pyproject.toml services/engine/pyproject.toml
COPY services/llm/pyproject.toml services/llm/pyproject.toml
COPY services/dashboard/pyproject.toml services/dashboard/pyproject.toml

RUN uv sync --frozen --no-dev --no-install-workspace --package trading-dashboard

COPY packages/common/src packages/common/src
COPY services/dashboard/src services/dashboard/src
COPY config config

RUN uv sync --frozen --no-dev --no-editable --package trading-dashboard

EXPOSE 8501

CMD ["streamlit", "run", "services/dashboard/src/dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
