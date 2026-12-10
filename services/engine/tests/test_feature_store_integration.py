"""Integration tests for feature matrix persistence and reload."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, text

from common.db import create_db_engine
from common.settings import BaseAppSettings
from engine.feature_store import load_stored_features, store_feature_frame
from features.feature_set import build_feature_set


def _test_settings() -> BaseAppSettings:
    return BaseAppSettings(
        _env_file=None,  # type: ignore[call-arg]
        postgres_host=os.environ.get("POSTGRES_HOST", "localhost"),
        postgres_port=int(os.environ.get("POSTGRES_PORT", "5432")),
        postgres_db=os.environ.get("POSTGRES_DB", "trading"),
        postgres_user=os.environ.get("POSTGRES_USER", "postgres"),
        postgres_password=os.environ.get("POSTGRES_PASSWORD", "change-me"),
    )


@pytest.fixture
def db_engine() -> Iterator[Engine]:
    """Provide a SQLAlchemy engine pointing at local TimescaleDB."""
    engine = create_db_engine(_test_settings())
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.mark.integration
def test_store_and_reload_features_is_idempotent(db_engine: Engine) -> None:
    """Storing the same feature frame twice leaves exact row counts and round-trips cleanly."""
    sym = "_TEST_FEAT"
    test_version = 999
    dates = [datetime(2024, 1, 2, 21, 0, tzinfo=UTC) + timedelta(days=i) for i in range(40)]
    idx = pd.MultiIndex.from_arrays([[sym] * 40, dates], names=["symbol", "ts"])
    prices = np.linspace(100.0, 120.0, 40)
    bars = pd.DataFrame(
        {
            "open": prices - 0.5,
            "high": prices + 1.0,
            "low": prices - 1.0,
            "close": prices,
            "volume": np.full(40, 1_000_000.0),
        },
        index=idx,
    )
    feats = build_feature_set(bars, version=1)

    try:
        n1 = store_feature_frame(db_engine, feats, version=test_version)
        n2 = store_feature_frame(db_engine, feats, version=test_version)
        assert n1 == 40
        assert n2 == 40

        with db_engine.connect() as conn:
            cnt = conn.execute(
                text(
                    "SELECT count(*) FROM features WHERE symbol = :s AND feature_set_version = :v"
                ),
                {"s": sym, "v": test_version},
            ).scalar_one()
        assert cnt == 40

        reloaded = load_stored_features(db_engine, version=test_version, symbols=[sym])
        assert len(reloaded) == 40
        assert reloaded["sma_10"].iloc[-1] == pytest.approx(feats["sma_10"].iloc[-1], rel=1e-9)

        # Universe isolation: storing under 'sp500_pit' must NOT touch 'core' rows
        feats_pit = feats.copy()
        feats_pit["sma_10"] = feats_pit["sma_10"] * 2.0
        n_pit = store_feature_frame(
            db_engine, feats_pit, version=test_version, universe="sp500_pit"
        )
        assert n_pit == 40

        reloaded_core = load_stored_features(
            db_engine, version=test_version, universe="core", symbols=[sym]
        )
        reloaded_pit = load_stored_features(
            db_engine, version=test_version, universe="sp500_pit", symbols=[sym]
        )
        assert reloaded_core["sma_10"].iloc[-1] == pytest.approx(feats["sma_10"].iloc[-1], rel=1e-9)
        assert reloaded_pit["sma_10"].iloc[-1] == pytest.approx(
            feats["sma_10"].iloc[-1] * 2.0, rel=1e-9
        )
    finally:
        with db_engine.begin() as conn:
            conn.execute(
                text("DELETE FROM features WHERE symbol = :s AND feature_set_version = :v"),
                {"s": sym, "v": test_version},
            )
