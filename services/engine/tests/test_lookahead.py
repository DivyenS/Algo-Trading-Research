"""Strategy look-ahead test suite.

Uses the shared ``features.lookahead.assert_no_lookahead`` harness to verify every
registered daily strategy produces bit-for-bit identical signals at 50 random ``(symbol, t)``
pairs when all bars strictly after ``t`` are replaced with random noise.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from engine.strategies import STRATEGIES, PairsKalmanStrategy, Strategy
from features.feature_set import build_feature_set
from features.lookahead import assert_no_lookahead

FIXTURE_PATH = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "bars_sample.parquet"


def _strategy_signal_matrix(
    strategy: Strategy, bars: pd.DataFrame, feats: pd.DataFrame
) -> pd.DataFrame:
    sig = strategy.generate(bars, feats)
    if sig.empty:
        return pd.DataFrame({"side": 0.0, "strength": 0.0}, index=bars.index, dtype="float64")
    indexed = sig.set_index(["symbol", "ts"])[["side", "strength"]].astype("float64")
    return indexed.reindex(bars.index).fillna(0.0)


@pytest.mark.unit
def test_all_registered_daily_strategies_have_no_lookahead() -> None:
    """Verify every registered 1Day strategy together using one shared v1 feature recompute."""
    daily_strategies = [
        STRATEGIES[name] for name in sorted(STRATEGIES) if STRATEGIES[name].timeframe == "1Day"
    ]
    assert len(daily_strategies) >= 6  # buy_and_hold + 5 rule-based strategies

    bars = pd.read_parquet(FIXTURE_PATH)

    def compute_all_strategies(df: pd.DataFrame) -> pd.DataFrame:
        feats = build_feature_set(df, version=1)
        blocks: list[pd.DataFrame] = []
        for strat in daily_strategies:
            mat = _strategy_signal_matrix(strat, df, feats)
            mat.columns = [f"{strat.name}__side", f"{strat.name}__strength"]
            blocks.append(mat)
        return pd.concat(blocks, axis=1)

    assert_no_lookahead(bars, compute_all_strategies, n_samples=50, seed=42, atol=1e-12)


@pytest.mark.unit
def test_pairs_kalman_non_vacuous_lookahead_on_cointegrated_pair() -> None:
    """Explicit 50-sample look-ahead test on active cointegrated pair data."""
    rng = np.random.default_rng(7)
    days = trading_days(date(2021, 1, 4), date(2023, 6, 30))
    ts = pd.DatetimeIndex([daily_bar_ts(d) for d in days])
    n = len(ts)

    log_x = math.log(100.0) + np.cumsum(rng.normal(0.0002, 0.012, size=n))
    phi = math.exp(-math.log(2.0) / 8.0)
    spread = np.zeros(n, dtype="float64")
    for t in range(1, n):
        spread[t] = phi * spread[t - 1] + rng.normal(0.0, 0.015)
    log_y = 0.2 + 1.15 * log_x + spread

    rows = []
    for sym, px in (("PA", np.exp(log_y)), ("PB", np.exp(log_x))):
        for t_val, c in zip(ts, px, strict=True):
            cf = float(c)
            rows.append(
                {
                    "symbol": sym,
                    "ts": t_val,
                    "open": cf,
                    "high": cf * 1.005,
                    "low": cf * 0.995,
                    "close": cf,
                    "volume": 500_000,
                }
            )
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()
    strat = PairsKalmanStrategy(pair_candidates=(("PA", "PB"),))

    empty_feats = pd.DataFrame(index=bars.index)
    # Confirm strategy is actually active before checking look-ahead
    base_sig = _strategy_signal_matrix(strat, bars, empty_feats)
    assert (base_sig["side"] != 0.0).any()

    assert_no_lookahead(
        bars,
        lambda df: _strategy_signal_matrix(strat, df, pd.DataFrame(index=df.index)),
        n_samples=50,
        seed=42,
        atol=1e-12,
    )
