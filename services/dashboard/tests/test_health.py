"""Unit tests for dashboard settings and health helper."""

import pytest

from dashboard.settings import DashboardSettings


@pytest.mark.unit
def test_dashboard_settings_defaults() -> None:
    """Dashboard settings resolve internal service URLs by default."""
    settings = DashboardSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.engine_url == "http://engine:8000"
    assert settings.ingestion_url == "http://ingestion:8001"
    assert settings.llm_url == "http://llm:8002"
