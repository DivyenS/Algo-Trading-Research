"""Smoke tests for services/engine."""

import pytest

import engine


@pytest.mark.unit
def test_engine_importable() -> None:
    """Verify the engine package imports."""
    assert engine.__version__ == "0.1.0"
