"""Smoke tests for packages/common."""

import pytest

import common


@pytest.mark.unit
def test_common_package_importable() -> None:
    """Verify the common package imports."""
    assert common.__version__ == "0.1.0"
