"""Unit & look-ahead tests for equal-risk portfolio combiner."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from engine.portfolio import combine_strategies, compute_inverse_vol_allocations


@pytest.mark.unit
def test_inverse_vol_allocations_exact_equal_risk_ratio() -> None:
    """A strategy with 2x volatility must receive exactly half the allocation (1/3 vs 2/3)."""
    dates = pd.date_range("2024-01-02 21:00", periods=80, freq="B", tz="UTC")
    # Alternating returns give exact known std ratio = 2.0
    base = np.where(np.arange(80) % 2 == 0, 0.01, -0.01)
    ret_low = pd.Series(base, index=dates)
    ret_high = pd.Series(2.0 * base, index=dates)

    alloc, vols = compute_inverse_vol_allocations(
        {"low_vol": ret_low, "high_vol": ret_high},
        vol_window=60,
        min_periods=20,
        vol_floor_ann=0.0,
    )

    # During warm-up (< 20 bars), equal weight 0.50 / 0.50
    assert math.isclose(alloc.iloc[5]["low_vol"], 0.50, rel_tol=1e-12)
    assert math.isclose(alloc.iloc[5]["high_vol"], 0.50, rel_tol=1e-12)

    # After warm-up: low_vol has half the vol -> 2/3 allocation; high_vol gets 1/3
    assert math.isclose(alloc.iloc[-1]["low_vol"], 2.0 / 3.0, rel_tol=1e-10)
    assert math.isclose(alloc.iloc[-1]["high_vol"], 1.0 / 3.0, rel_tol=1e-10)
    assert math.isclose(vols.iloc[-1]["high_vol"] / vols.iloc[-1]["low_vol"], 2.0, rel_tol=1e-10)


@pytest.mark.unit
def test_combine_strategies_with_regime_weights_and_cap() -> None:
    dates = pd.date_range("2024-01-02 21:00", periods=40, freq="B", tz="UTC")
    base = np.where(np.arange(40) % 2 == 0, 0.01, -0.01)
    rets = {
        "trend": pd.Series(base, index=dates),
        "meanrev": pd.Series(base, index=dates),  # equal vol
    }
    w_trend = pd.DataFrame({"AAPL": 0.60, "MSFT": 0.0}, index=dates)
    w_meanrev = pd.DataFrame({"AAPL": 0.0, "MSFT": 0.40}, index=dates)

    # Regime tilts 3:1 in favor of trend -> allocations 0.75 trend, 0.25 meanrev
    regime = pd.DataFrame({"trend": 3.0, "meanrev": 1.0}, index=dates)
    res = combine_strategies(
        {"trend": w_trend, "meanrev": w_meanrev},
        rets,
        vol_window=30,
        min_periods=10,
        vol_floor_ann=0.0,
        regime_weights=regime,
    )
    assert math.isclose(res.strategy_allocations.iloc[-1]["trend"], 0.75, rel_tol=1e-12)
    assert math.isclose(res.strategy_allocations.iloc[-1]["meanrev"], 0.25, rel_tol=1e-12)
    assert math.isclose(res.target_weights.iloc[-1]["AAPL"], 0.75 * 0.60, rel_tol=1e-12)
    assert math.isclose(res.target_weights.iloc[-1]["MSFT"], 0.25 * 0.40, rel_tol=1e-12)

    # Strategy cap at 0.60 clips trend to 0.60 and gives 0.40 to meanrev
    res_capped = combine_strategies(
        {"trend": w_trend, "meanrev": w_meanrev},
        rets,
        vol_window=30,
        min_periods=10,
        vol_floor_ann=0.0,
        max_strategy_weight=0.60,
        regime_weights=regime,
    )
    assert math.isclose(res_capped.strategy_allocations.iloc[-1]["trend"], 0.60, rel_tol=1e-12)
    assert math.isclose(res_capped.strategy_allocations.iloc[-1]["meanrev"], 0.40, rel_tol=1e-12)


@pytest.mark.unit
def test_combiner_has_zero_lookahead() -> None:
    """Corrupting strategy returns/weights after cutoff t must not change output at <= t."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-02 21:00", periods=100, freq="B", tz="UTC")
    rets = {
        "s1": pd.Series(rng.normal(0.0, 0.01, size=100), index=dates),
        "s2": pd.Series(rng.normal(0.0, 0.02, size=100), index=dates),
    }
    weights = {
        "s1": pd.DataFrame({"AAPL": rng.uniform(-0.5, 0.5, 100), "SPY": 0.2}, index=dates),
        "s2": pd.DataFrame({"AAPL": 0.1, "SPY": rng.uniform(-0.5, 0.5, 100)}, index=dates),
    }

    base = combine_strategies(weights, rets, vol_window=30, min_periods=15)

    for cut_idx in (20, 40, 60, 80):
        t_cut = dates[cut_idx]
        c_rets = {k: v.copy() for k, v in rets.items()}
        c_weights = {k: v.copy() for k, v in weights.items()}
        for k in c_rets:
            c_rets[k].loc[c_rets[k].index > t_cut] = rng.normal(0.0, 0.5, size=99 - cut_idx)
            c_weights[k].loc[c_weights[k].index > t_cut] = 99.0

        recomp = combine_strategies(c_weights, c_rets, vol_window=30, min_periods=15)
        np.testing.assert_allclose(
            base.target_weights.loc[:t_cut].to_numpy(),
            recomp.target_weights.loc[:t_cut].to_numpy(),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            base.strategy_allocations.loc[:t_cut].to_numpy(),
            recomp.strategy_allocations.loc[:t_cut].to_numpy(),
            atol=1e-12,
        )


@pytest.mark.unit
def test_combiner_late_start_zero_weight_before_first_oos_and_no_backfill() -> None:
    """Late-starting OOS strategies must receive 0 weight before first OOS date."""
    dates = pd.date_range("2024-01-02 21:00", periods=100, freq="B", tz="UTC")
    base_ret = np.where(np.arange(100) % 2 == 0, 0.01, -0.01)

    early_a_ret = pd.Series(base_ret, index=dates)
    early_b_ret = pd.Series(2.0 * base_ret, index=dates)
    # Late strategy only has OOS observations from bar 50 onward (NO pre-50 data)
    late_start = dates[50]
    late_ret = pd.Series(base_ret[50:], index=dates[50:])

    # Even if late strategy passes bogus pre-50 target weights, first_active_dates must zero them
    w_a = pd.DataFrame({"AAPL": 0.80, "MSFT": 0.0}, index=dates)
    w_b = pd.DataFrame({"AAPL": 0.0, "MSFT": 0.60}, index=dates)
    w_late = pd.DataFrame({"AAPL": 0.0, "MSFT": 0.0, "NVDA": 1.0}, index=dates)

    # Explicit first_active_dates
    res = combine_strategies(
        {"early_a": w_a, "early_b": w_b, "late_oos": w_late},
        {"early_a": early_a_ret, "early_b": early_b_ret, "late_oos": late_ret},
        vol_window=30,
        min_periods=10,
        vol_floor_ann=0.0,
        max_strategy_weight=0.40,
        first_active_dates={"late_oos": late_start},
    )

    pre = res.strategy_allocations.loc[res.strategy_allocations.index < late_start]
    post = res.strategy_allocations.loc[res.strategy_allocations.index >= late_start]

    # 0.0 weight for late_oos before bar 50; active strategies sum to 1.0 (no cash drag)
    assert (pre["late_oos"] == 0.0).all()
    np.testing.assert_allclose((pre["early_a"] + pre["early_b"]).to_numpy(), 1.0, atol=1e-12)
    # Zero back-filling on NVDA prior to late_start
    assert (res.target_weights.loc[: dates[49], "NVDA"] == 0.0).all()

    # On and after bar 50, late_oos enters causally and cap=0.40 applies across all 3 active strats
    assert (post["late_oos"] > 0.0).all()
    np.testing.assert_allclose(post.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    assert float(post.max().max()) <= 0.40 + 1e-12
    assert (res.target_weights.loc[late_start:, "NVDA"] > 0.0).all()

    # Implicit detection via leading NaNs (without explicit first_active_dates)
    alloc_imp, _ = compute_inverse_vol_allocations(
        {"early_a": early_a_ret, "late_oos": late_ret},
        timestamps=dates,
        vol_window=30,
        min_periods=10,
        vol_floor_ann=0.0,
    )
    assert (alloc_imp.loc[: dates[49], "late_oos"] == 0.0).all()
    assert (alloc_imp.loc[: dates[49], "early_a"] == 1.0).all()
    assert (alloc_imp.loc[late_start:, "late_oos"] > 0.0).all()


@pytest.mark.unit
def test_combiner_late_start_zero_lookahead_under_truncation() -> None:
    """Truncating returns/weights before or after a late strategy starts must not alter <= t."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-02 21:00", periods=110, freq="B", tz="UTC")

    rets = {
        "s1": pd.Series(rng.normal(0.0, 0.01, size=110), index=dates),
        "s2": pd.Series(rng.normal(0.0, 0.015, size=110), index=dates),
        "late": pd.Series(rng.normal(0.0, 0.02, size=55), index=dates[55:]),
    }
    weights = {
        "s1": pd.DataFrame({"AAPL": rng.uniform(0.0, 0.5, 110), "MSFT": 0.1}, index=dates),
        "s2": pd.DataFrame({"AAPL": 0.1, "MSFT": rng.uniform(0.0, 0.5, 110)}, index=dates),
        "late": pd.DataFrame({"NVDA": rng.uniform(0.1, 0.6, 55)}, index=dates[55:]),
    }

    full = combine_strategies(
        weights, rets, vol_window=25, min_periods=10, max_strategy_weight=0.45
    )

    for cut_idx in (25, 54, 55, 70, 95):
        t_cut = dates[cut_idx]
        t_rets = {k: v.loc[v.index <= t_cut] for k, v in rets.items()}
        t_weights = {k: v.loc[v.index <= t_cut] for k, v in weights.items()}
        recomp = combine_strategies(
            t_weights, t_rets, vol_window=25, min_periods=10, max_strategy_weight=0.45
        )
        np.testing.assert_allclose(
            full.strategy_allocations.loc[:t_cut].to_numpy(),
            recomp.strategy_allocations.loc[:t_cut].to_numpy(),
            atol=1e-12,
        )
        for col in recomp.target_weights.columns:
            np.testing.assert_allclose(
                full.target_weights.loc[:t_cut, col].to_numpy(),
                recomp.target_weights.loc[:t_cut, col].to_numpy(),
                atol=1e-12,
            )
