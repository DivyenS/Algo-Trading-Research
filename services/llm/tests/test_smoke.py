"""Smoke tests for services/llm."""

import pytest

import llm


@pytest.mark.unit
def test_llm_importable() -> None:
    """Verify the llm package imports."""
    assert llm.__version__ == "0.1.0"
