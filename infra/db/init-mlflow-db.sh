#!/usr/bin/env bash
set -euo pipefail

# Create a dedicated database for MLflow so its internal Alembic tables
# do not collide with the trading platform's Alembic migrations in POSTGRES_DB.
MLFLOW_DB_NAME="${MLFLOW_DB:-mlflow}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    SELECT 'CREATE DATABASE ${MLFLOW_DB_NAME}'
    WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '${MLFLOW_DB_NAME}')\gexec
EOSQL
