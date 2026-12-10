"""Smoke tests for services/dashboard."""

import pytest

import dashboard


@pytest.mark.unit
def test_dashboard_importable() -> None:
    """Verify the dashboard package imports."""
    assert dashboard.__version__ == "0.1.0"
