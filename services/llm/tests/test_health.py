"""Unit tests for the LLM service /health endpoint."""

import pytest
from fastapi.testclient import TestClient

from llm.app import create_app
from llm.settings import LLMSettings


@pytest.mark.unit
def test_llm_health_ok() -> None:
    """Returns 200 with provider and budget metadata when DB check succeeds."""
    settings = LLMSettings(_env_file=None)  # type: ignore[call-arg]
    client = TestClient(create_app(settings, db_health_check=lambda: True))
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "service": "llm",
        "provider": "anthropic",
        "provider_reachable": False,
        "provider_status": "missing_llm_api_key",
        "daily_budget_usd": 5.0,
        "spent_today_usd": 0.0,
        "remaining_usd": 5.0,
        "db_ok": True,
    }


@pytest.mark.unit
def test_llm_health_degraded_when_db_down() -> None:
    """Returns 503 when DB check fails."""
    settings = LLMSettings(_env_file=None)  # type: ignore[call-arg]
    client = TestClient(create_app(settings, db_health_check=lambda: False))
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"
    assert resp.json()["db_ok"] is False
