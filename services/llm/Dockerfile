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

RUN uv sync --frozen --no-dev --no-install-workspace --package trading-llm

COPY packages/common/src packages/common/src
COPY services/llm/src services/llm/src
COPY services/llm/prompts services/llm/prompts
COPY config config
COPY eval eval

RUN uv sync --frozen --no-dev --no-editable --package trading-llm

EXPOSE 8002

CMD ["uvicorn", "llm.app:app", "--host", "0.0.0.0", "--port", "8002"]
