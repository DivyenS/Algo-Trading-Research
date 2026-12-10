ENV_FILE := $(if $(wildcard .env),--env-file .env,)
COMPOSE := docker compose $(ENV_FILE) -f infra/docker-compose.yml -f infra/docker-compose.override.yml

.PHONY: up down logs test test-int lint format migrate seed backfill backtest eval-llm

up:
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f

test:
	uv run pytest -m "not integration and not slow and not llm"

test-int:
	$(COMPOSE) up -d db
	uv run pytest -m integration

lint:
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy --strict packages/features/src
	uv run mypy packages/common/src services/ingestion/src services/engine/src services/llm/src services/dashboard/src

format:
	uv run ruff format .
	uv run ruff check --fix .

migrate:
	uv run alembic -c db/alembic.ini upgrade head

seed:
	uv run python -m common.seed

backfill:
	uv run python -m ingestion backfill --timeframe 1Day

backtest:
	@test -n "$(S)" || (echo "Usage: make backtest S=<strategy>" && exit 1)
	uv run python -m engine backtest --strategy "$(S)"

eval-llm:
	uv run python -m llm eval
