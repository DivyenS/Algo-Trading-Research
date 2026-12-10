"""Unit tests for the engine service /health endpoint."""

import pytest
from fastapi.testclient import TestClient

from engine.app import create_app
from engine.settings import EngineSettings


@pytest.mark.unit
def test_engine_health_ok() -> None:
    """Returns 200 with mode and feature_set_version when DB check succeeds."""
    settings = EngineSettings(_env_file=None)  # type: ignore[call-arg]
    client = TestClient(create_app(settings, db_health_check=lambda: True))
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "service": "engine",
        "mode": "backtest",
        "feature_set_version": 1,
        "db_ok": True,
    }


@pytest.mark.unit
def test_engine_health_degraded_when_db_down() -> None:
    """Returns 503 when DB check fails."""
    settings = EngineSettings(_env_file=None)  # type: ignore[call-arg]
    client = TestClient(create_app(settings, db_health_check=lambda: False))
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"
    assert resp.json()["db_ok"] is False
