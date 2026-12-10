"""Unit tests for the ingestion service /health endpoint."""

import pytest
from fastapi.testclient import TestClient

from ingestion.app import create_app
from ingestion.settings import IngestionSettings


@pytest.mark.unit
def test_ingestion_health_ok() -> None:
    """Returns 200 and ok payload when DB check succeeds."""
    settings = IngestionSettings(_env_file=None)  # type: ignore[call-arg]
    client = TestClient(create_app(settings, db_health_check=lambda: True))
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "service": "ingestion", "db_ok": True}


@pytest.mark.unit
def test_ingestion_health_degraded_when_db_down() -> None:
    """Returns 503 when DB check fails."""
    settings = IngestionSettings(_env_file=None)  # type: ignore[call-arg]
    client = TestClient(create_app(settings, db_health_check=lambda: False))
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json() == {"status": "degraded", "service": "ingestion", "db_ok": False}
