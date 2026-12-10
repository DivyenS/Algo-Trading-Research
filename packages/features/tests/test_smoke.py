"""Smoke test for packages/features."""

import pytest

import features


@pytest.mark.unit
def test_features_package_importable() -> None:
    """Verify the features package imports and exposes a version string."""
    assert isinstance(features.__version__, str)
    assert features.__version__
