"""Unit tests for triple-barrier labelling and purged walk-forward CV."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features.labels import (
    ewm_vol,
    forward_vol_adjusted_return_rank,
    purged_walk_forward_splits,
    triple_barrier,
)


def _make_close_series(prices: list[float], symbol: str = "AAA") -> pd.Series[float]:
    dates = pd.date_range("2024-01-02 21:00", periods=len(prices), freq="B", tz="UTC")
    idx = pd.MultiIndex.from_product([[symbol], dates], names=["symbol", "ts"])
    return pd.Series(prices, index=idx, dtype="float64", name="close")


@pytest.mark.unit
def test_triple_barrier_all_three_outcomes_synthetic() -> None:
    """Verify profit-take, stop-loss, and vertical timeout outcomes for long & short sides."""
    # Fixed daily vol = 0.01 -> pt_mult=2.0 (+2%), sl_mult=1.0 (-1%), max_holding=4
    dates = pd.date_range("2024-01-02 21:00", periods=10, freq="B", tz="UTC")
    rows = []
    # Path 1 (PT): starts 100, hits +2.5% on day 2
    p_pt = [100.0, 100.5, 102.5, 103.0, 104.0, 104.0, 104.0, 104.0, 104.0, 104.0]
    # Path 2 (SL): starts 100, drops -1.5% on day 1 before bouncing
    p_sl = [100.0, 98.5, 103.0, 104.0, 105.0, 105.0, 105.0, 105.0, 105.0, 105.0]
    # Path 3 (VERT): flat inside [-1%, +2%] for 4 days
    p_vt = [100.0, 100.3, 99.6, 100.8, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5]

    for sym, arr in (("UP", p_pt), ("DN", p_sl), ("FLAT", p_vt)):
        for ts, px in zip(dates, arr, strict=True):
            rows.append({"symbol": sym, "ts": ts, "close": px, "vol": 0.01})

    df = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()
    events = pd.DataFrame(
        [
            {"symbol": "UP", "ts": dates[0], "side": 1},
            {"symbol": "DN", "ts": dates[0], "side": 1},
            {"symbol": "FLAT", "ts": dates[0], "side": 1},
            # Short on DN should hit PT on day 1? (-1.5% price -> +1.5% short < 2% PT, then bounces
            # to 103 -> -3% short -> SL hit on day 2!)
            {"symbol": "DN", "ts": dates[0], "side": -1},
        ]
    )
    # Run long events first (unique index)
    out_long = triple_barrier(
        events.iloc[:3],
        df["close"],
        pt_mult=2.0,
        sl_mult=1.0,
        max_holding=4,
        vol=df["vol"],
    )
    assert out_long.loc[("UP", dates[0]), "barrier"] == "pt"
    assert out_long.loc[("UP", dates[0]), "label"] == 1
    assert out_long.loc[("UP", dates[0]), "label_3class"] == 1
    assert out_long.loc[("UP", dates[0]), "t1"] == dates[2]
    assert math.isclose(float(out_long.loc[("UP", dates[0]), "ret"]), 0.025, rel_tol=1e-9)

    assert out_long.loc[("DN", dates[0]), "barrier"] == "sl"
    assert out_long.loc[("DN", dates[0]), "label"] == 0
    assert out_long.loc[("DN", dates[0]), "label_3class"] == -1
    assert out_long.loc[("DN", dates[0]), "t1"] == dates[1]
    assert math.isclose(float(out_long.loc[("DN", dates[0]), "ret"]), -0.015, rel_tol=1e-9)

    assert out_long.loc[("FLAT", dates[0]), "barrier"] == "vertical"
    assert out_long.loc[("FLAT", dates[0]), "label"] == 0
    assert out_long.loc[("FLAT", dates[0]), "label_3class"] == 0
    assert out_long.loc[("FLAT", dates[0]), "t1"] == dates[4]

    # Short on DN: drops to 98.5 (+1.5% < +2% PT), then jumps to 103 (-3% -> SL)
    out_short = triple_barrier(
        events.iloc[[3]],
        df["close"],
        pt_mult=2.0,
        sl_mult=1.0,
        max_holding=4,
        vol=df["vol"],
    )
    assert out_short.loc[("DN", dates[0]), "barrier"] == "sl"
    assert out_short.loc[("DN", dates[0]), "label"] == 0
    assert out_short.loc[("DN", dates[0]), "t1"] == dates[2]


@pytest.mark.unit
def test_ewm_vol_is_strictly_causal() -> None:
    prices = [100.0 * (1.0 + 0.005 * np.sin(i)) for i in range(60)]
    c = _make_close_series(prices)
    v_full = ewm_vol(c, span=10)
    cut = c.index.get_level_values("ts")[35]
    v_trunc = ewm_vol(c.loc[c.index.get_level_values("ts") <= cut], span=10)
    pd.testing.assert_series_equal(
        v_full.loc[v_trunc.index], v_trunc, check_exact=False, atol=1e-12
    )


@pytest.mark.unit
def test_purged_walk_forward_splits_respect_purge_gap() -> None:
    dates = pd.date_range("2020-01-02 21:00", periods=400, freq="B", tz="UTC")
    splits = purged_walk_forward_splits(
        dates, n_splits=4, purge_days=5, embargo_days=5, min_train_days=200
    )
    assert len(splits) == 4
    for train_d, test_d in splits:
        assert train_d.max() < test_d.min()
        # Verify 5 trading dates exist between train_d.max() and test_d.min()
        pos_train_end = int(dates.get_loc(train_d.max()))
        pos_test_start = int(dates.get_loc(test_d.min()))
        assert pos_test_start - pos_train_end - 1 == 5


@pytest.mark.unit
def test_forward_vol_adjusted_return_rank_range() -> None:
    dates = pd.date_range("2024-01-02 21:00", periods=40, freq="B", tz="UTC")
    rng = np.random.default_rng(7)
    rows = []
    for sym, drift in (("A", 0.001), ("B", 0.005), ("C", -0.002)):
        px = 100.0 * np.cumprod(1.0 + rng.normal(drift, 0.01, size=len(dates)))
        for t, p in zip(dates, px, strict=True):
            rows.append(
                {"symbol": sym, "ts": t, "open": p, "high": p, "low": p, "close": p, "volume": 1000}
            )
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()
    target = forward_vol_adjusted_return_rank(bars, horizon=5, vol_window=10).dropna()
    assert not target.empty
    assert float(target.min()) > 0.0
    assert float(target.max()) <= 1.0
