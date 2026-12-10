#!/usr/bin/env bash
set -euo pipefail

# Backup the TimescaleDB trading database to a dated custom-format pg_dump file.
#
# Usage:
#   bash infra/backup.sh [output_dir]
#
# Environment variables:
#   BACKUP_MODE       auto (default) | docker | direct
#   COMPOSE_FILE      infra/docker-compose.yml (used in docker mode)
#   POSTGRES_HOST     localhost (used in direct mode)
#   POSTGRES_PORT     5432
#   POSTGRES_DB       trading
#   POSTGRES_USER     postgres
#   POSTGRES_PASSWORD change-me

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUTPUT_DIR="${1:-${REPO_ROOT}/backups}"
POSTGRES_HOST="${POSTGRES_HOST:-localhost}"
POSTGRES_PORT="${POSTGRES_PORT:-5432}"
POSTGRES_DB="${POSTGRES_DB:-trading}"
POSTGRES_USER="${POSTGRES_USER:-postgres}"
POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-change-me}"
COMPOSE_FILE="${COMPOSE_FILE:-${REPO_ROOT}/infra/docker-compose.yml}"
BACKUP_MODE="${BACKUP_MODE:-auto}"

mkdir -p "${OUTPUT_DIR}"
TIMESTAMP="$(date -u +%Y%m%d_%H%M%SZ)"
BACKUP_FILE="${OUTPUT_DIR}/${POSTGRES_DB}_${TIMESTAMP}.dump"

if [[ "${BACKUP_MODE}" == "auto" ]]; then
    if command -v pg_dump >/dev/null 2>&1; then
        BACKUP_MODE="direct"
    else
        BACKUP_MODE="docker"
    fi
fi

echo "Backing up database '${POSTGRES_DB}' (mode=${BACKUP_MODE}) -> ${BACKUP_FILE}"

if [[ "${BACKUP_MODE}" == "direct" ]]; then
    PGPASSWORD="${POSTGRES_PASSWORD}" pg_dump \
        --host="${POSTGRES_HOST}" \
        --port="${POSTGRES_PORT}" \
        --username="${POSTGRES_USER}" \
        --format=custom \
        --no-owner \
        --no-privileges \
        "${POSTGRES_DB}" > "${BACKUP_FILE}"
elif [[ "${BACKUP_MODE}" == "docker" ]]; then
    docker compose -f "${COMPOSE_FILE}" exec -T db \
        pg_dump \
        --username="${POSTGRES_USER}" \
        --format=custom \
        --no-owner \
        --no-privileges \
        "${POSTGRES_DB}" > "${BACKUP_FILE}"
else
    echo "Unsupported BACKUP_MODE='${BACKUP_MODE}' (expected auto, docker, or direct)" >&2
    exit 1
fi

if [[ ! -s "${BACKUP_FILE}" ]]; then
    echo "Error: backup file is empty: ${BACKUP_FILE}" >&2
    rm -f "${BACKUP_FILE}"
    exit 1
fi

echo "Backup complete: ${BACKUP_FILE} ($(wc -c < "${BACKUP_FILE}") bytes)"
