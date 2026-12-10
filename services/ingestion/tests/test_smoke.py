"""Smoke tests for services/ingestion."""

import pytest

import ingestion


@pytest.mark.unit
def test_ingestion_importable() -> None:
    """Verify the ingestion package imports."""
    assert ingestion.__version__ == "0.1.0"
