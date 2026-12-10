"""Integration tests for PostgreSQL/TimescaleDB connectivity (requires DB via Docker)."""

import os

import pytest
from sqlalchemy import text

from common.db import check_db_connection, create_db_engine
from common.settings import BaseAppSettings


@pytest.mark.integration
def test_db_connection_and_available_extensions() -> None:
    """Verify TimescaleDB and pgvector extensions are available in the DB container."""
    settings = BaseAppSettings(
        _env_file=None,  # type: ignore[call-arg]
        postgres_host=os.environ.get("POSTGRES_HOST", "localhost"),
        postgres_port=int(os.environ.get("POSTGRES_PORT", "5432")),
        postgres_db=os.environ.get("POSTGRES_DB", "trading"),
        postgres_user=os.environ.get("POSTGRES_USER", "postgres"),
        postgres_password=os.environ.get("POSTGRES_PASSWORD", "change-me"),
    )
    engine = create_db_engine(settings)
    try:
        assert check_db_connection(engine) is True
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT name FROM pg_available_extensions "
                    "WHERE name IN ('timescaledb', 'vector')"
                )
            ).scalars()
            available = set(rows)
        assert "timescaledb" in available
        assert "vector" in available
    finally:
        engine.dispose()
