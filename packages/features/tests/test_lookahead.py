"""Look-ahead bias tests for EVERY feature in packages/features."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.feature_set import build_feature_set
from features.indicators import session_vwap
from features.lookahead import assert_no_lookahead

FIXTURE_PATH = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "bars_sample.parquet"

FIXTURE_SECTOR_MAP = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NVDA": "Technology",
    "JPM": "Financials",
    "XOM": "Energy",
    "JNJ": "Health Care",
}

FIXTURE_SECTOR_ETF_MAP = {
    "AAPL": "XLK",
    "MSFT": "XLK",
    "NVDA": "XLK",
    "JPM": "XLF",
    "XOM": "XLE",
    "JNJ": "XLV",
}


@pytest.fixture(scope="module")
def sample_bars() -> pd.DataFrame:
    """Load the frozen pre-holdout fixture dataset."""
    return pd.read_parquet(FIXTURE_PATH).sort_index()


@pytest.mark.unit
def test_build_feature_set_v1_has_zero_lookahead(sample_bars: pd.DataFrame) -> None:
    """All ~102 features in build_feature_set(version=1) pass 50-sample look-ahead."""
    assert_no_lookahead(
        sample_bars,
        lambda b: build_feature_set(
            b,
            version=1,
            sector_map=FIXTURE_SECTOR_MAP,
            sector_etf_map=FIXTURE_SECTOR_ETF_MAP,
        ),
        n_samples=50,
        seed=42,
        atol=1e-12,
    )


@pytest.mark.unit
def test_session_vwap_has_zero_lookahead() -> None:
    """Intraday session VWAP and rolling VWAP z-score pass the 50-sample look-ahead harness."""
    rng = np.random.default_rng(7)
    times = [datetime(2024, 6, 10, 13, 30, tzinfo=UTC) + timedelta(minutes=m) for m in range(60)]
    times += [datetime(2024, 6, 11, 13, 30, tzinfo=UTC) + timedelta(minutes=m) for m in range(60)]
    tuples = [(sym, t) for sym in ("SPY", "AAPL") for t in times]
    idx = pd.MultiIndex.from_tuples(tuples, names=["symbol", "ts"])
    n = len(tuples)
    base = 100.0 + rng.normal(0.0, 1.0, size=n).cumsum() * 0.05
    df = pd.DataFrame(
        {
            "open": base,
            "high": base + 0.5,
            "low": base - 0.5,
            "close": base + rng.uniform(-0.2, 0.2, size=n),
            "volume": rng.uniform(1000.0, 50_000.0, size=n),
        },
        index=idx,
    ).sort_index()

    assert_no_lookahead(df, lambda b: session_vwap(b, zscore_window=15), n_samples=50, seed=11)


@pytest.mark.unit
def test_deliberately_leaky_future_shift_fails_harness(sample_bars: pd.DataFrame) -> None:
    """A deliberately leaky feature (shift(-1)) must fail assert_no_lookahead."""

    def leaky_next_close(b: pd.DataFrame) -> pd.Series[float]:
        return b["close"].groupby(level="symbol", sort=False).shift(-1).astype("float64")

    with pytest.raises(AssertionError, match="Look-ahead leak detected"):
        assert_no_lookahead(sample_bars, leaky_next_close, n_samples=10, seed=42)


@pytest.mark.unit
def test_deliberately_leaky_global_standardisation_fails_harness(
    sample_bars: pd.DataFrame,
) -> None:
    """A feature using full-history mean/std must fail assert_no_lookahead."""

    def leaky_global_z(b: pd.DataFrame) -> pd.Series[float]:
        c = b["close"].astype("float64")
        return ((c - c.mean()) / c.std()).astype("float64")

    with pytest.raises(AssertionError, match="Look-ahead leak detected"):
        assert_no_lookahead(sample_bars, leaky_global_z, n_samples=10, seed=42)
