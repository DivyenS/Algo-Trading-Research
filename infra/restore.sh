#!/usr/bin/env bash
set -euo pipefail

# Restore a custom-format TimescaleDB pg_dump file into a target database.
# Follows TimescaleDB's required pre/post restore procedure:
#   CREATE EXTENSION timescaledb + vector -> timescaledb_pre_restore()
#   -> pg_restore -> timescaledb_post_restore().
#
# Usage:
#   bash infra/restore.sh <backup_file> [target_db]
#
# Environment variables:
#   BACKUP_MODE       auto (default) | docker | direct
#   COMPOSE_FILE      infra/docker-compose.yml (used in docker mode)
#   POSTGRES_HOST     localhost (used in direct mode)
#   POSTGRES_PORT     5432
#   POSTGRES_USER     postgres
#   POSTGRES_PASSWORD change-me
#   RECREATE_TARGET   false (set true to drop and recreate target_db; refuses 'trading')

if [[ $# -lt 1 ]]; then
    echo "Usage: bash infra/restore.sh <backup_file> [target_db]" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BACKUP_FILE="$1"
TARGET_DB="${2:-${POSTGRES_DB:-trading}}"
POSTGRES_HOST="${POSTGRES_HOST:-localhost}"
POSTGRES_PORT="${POSTGRES_PORT:-5432}"
POSTGRES_USER="${POSTGRES_USER:-postgres}"
POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-change-me}"
COMPOSE_FILE="${COMPOSE_FILE:-${REPO_ROOT}/infra/docker-compose.yml}"
BACKUP_MODE="${BACKUP_MODE:-auto}"
RECREATE_TARGET="${RECREATE_TARGET:-false}"

if [[ ! -f "${BACKUP_FILE}" ]]; then
    echo "Error: backup file not found: ${BACKUP_FILE}" >&2
    exit 1
fi

if [[ "${TARGET_DB}" =~ [^a-zA-Z0-9_] ]]; then
    echo "Error: invalid target database name: ${TARGET_DB}" >&2
    exit 1
fi

if [[ "${BACKUP_MODE}" == "auto" ]]; then
    if command -v pg_restore >/dev/null 2>&1 && command -v psql >/dev/null 2>&1; then
        BACKUP_MODE="direct"
    else
        BACKUP_MODE="docker"
    fi
fi

run_psql() {
    local db="$1"
    local sql="$2"
    if [[ "${BACKUP_MODE}" == "direct" ]]; then
        PGPASSWORD="${POSTGRES_PASSWORD}" psql \
            -v ON_ERROR_STOP=1 \
            --host="${POSTGRES_HOST}" \
            --port="${POSTGRES_PORT}" \
            --username="${POSTGRES_USER}" \
            --dbname="${db}" \
            -c "${sql}"
    else
        docker compose -f "${COMPOSE_FILE}" exec -T db \
            psql -v ON_ERROR_STOP=1 --username="${POSTGRES_USER}" --dbname="${db}" -c "${sql}"
    fi
}

echo "Restoring '${BACKUP_FILE}' into database '${TARGET_DB}' (mode=${BACKUP_MODE})"

if [[ "${RECREATE_TARGET}" == "true" ]]; then
    if [[ "${TARGET_DB}" == "trading" ]]; then
        echo "Refusing RECREATE_TARGET=true on primary database 'trading'" >&2
        exit 1
    fi
    run_psql "postgres" "DROP DATABASE IF EXISTS ${TARGET_DB};"
fi

# Create target DB if it does not already exist
if [[ "${BACKUP_MODE}" == "direct" ]]; then
    EXISTS="$(PGPASSWORD="${POSTGRES_PASSWORD}" psql -tAc \
        "SELECT 1 FROM pg_database WHERE datname = '${TARGET_DB}'" \
        --host="${POSTGRES_HOST}" --port="${POSTGRES_PORT}" \
        --username="${POSTGRES_USER}" --dbname="postgres")"
else
    EXISTS="$(docker compose -f "${COMPOSE_FILE}" exec -T db \
        psql -tAc "SELECT 1 FROM pg_database WHERE datname = '${TARGET_DB}'" \
        --username="${POSTGRES_USER}" --dbname="postgres" | tr -d '\r\n')"
fi

if [[ "${EXISTS}" != "1" ]]; then
    run_psql "postgres" "CREATE DATABASE ${TARGET_DB};"
fi

# Prepare TimescaleDB + pgvector extensions and enter pre-restore mode
run_psql "${TARGET_DB}" "CREATE EXTENSION IF NOT EXISTS timescaledb;"
run_psql "${TARGET_DB}" "CREATE EXTENSION IF NOT EXISTS vector;"
run_psql "${TARGET_DB}" "SELECT timescaledb_pre_restore();"

# TimescaleDB restores may emit benign non-zero notices when skipping pre-created
# extension statements; capture and allow pg_restore to complete before post_restore.
set +e
if [[ "${BACKUP_MODE}" == "direct" ]]; then
    PGPASSWORD="${POSTGRES_PASSWORD}" pg_restore \
        --host="${POSTGRES_HOST}" \
        --port="${POSTGRES_PORT}" \
        --username="${POSTGRES_USER}" \
        --dbname="${TARGET_DB}" \
        --no-owner \
        --no-privileges \
        "${BACKUP_FILE}"
    RESTORE_RC=$?
else
    docker compose -f "${COMPOSE_FILE}" exec -T db \
        pg_restore \
        --username="${POSTGRES_USER}" \
        --dbname="${TARGET_DB}" \
        --no-owner \
        --no-privileges \
        < "${BACKUP_FILE}"
    RESTORE_RC=$?
fi
set -e

run_psql "${TARGET_DB}" "SELECT timescaledb_post_restore();"

echo "Restore finished (pg_restore exit code=${RESTORE_RC}) into database '${TARGET_DB}'"
