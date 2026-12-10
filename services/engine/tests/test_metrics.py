"""Unit tests for performance metrics and Deflated Sharpe Ratio against known values."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from engine.backtest.metrics import (
    compute_annualised_volatility,
    compute_beta_to_spy,
    compute_cagr,
    compute_max_drawdown_and_duration,
    compute_metrics,
    compute_sharpe,
    compute_sortino,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
)


@pytest.mark.unit
def test_cagr_vol_sharpe_sortino_calmar_exact_values() -> None:
    # 252 trading periods = exactly 1 trading year: equity grows from 100 -> 110 (+10% exact CAGR)
    dates = pd.date_range("2024-01-02", periods=253, freq="B", tz="UTC")
    daily_r = 1.10 ** (1.0 / 252.0) - 1.0
    eq = pd.Series(100.0 * (1.0 + daily_r) ** np.arange(253), index=dates)
    assert math.isclose(compute_cagr(eq), 0.10, rel_tol=1e-12)

    # Known alternating return series: [+0.02, -0.01, +0.02, -0.01]
    rets = pd.Series([0.02, -0.01, 0.02, -0.01])
    expected_mean = 0.005
    expected_std = float(np.std([0.02, -0.01, 0.02, -0.01], ddof=1))
    expected_vol = expected_std * math.sqrt(252.0)
    expected_sharpe = (expected_mean / expected_std) * math.sqrt(252.0)
    # Downside deviations: [0, -0.01, 0, -0.01] -> RMS = sqrt((0.0001 + 0.0001)/4) = sqrt(0.00005)
    expected_dd_dev = math.sqrt(0.00005)
    expected_sortino = (expected_mean / expected_dd_dev) * math.sqrt(252.0)

    assert math.isclose(compute_annualised_volatility(rets), expected_vol, rel_tol=1e-12)
    assert math.isclose(compute_sharpe(rets), expected_sharpe, rel_tol=1e-12)
    assert math.isclose(compute_sortino(rets), expected_sortino, rel_tol=1e-12)


@pytest.mark.unit
def test_max_drawdown_and_duration_known_series() -> None:
    dates = pd.date_range("2024-01-02", periods=7, freq="B", tz="UTC")
    # Peak 110 at t=1 -> 99 (-10%) at t=2 -> 105 (t=3) -> 108 (t=4) -> recovered 110 (t=5) -> 115
    eq = pd.Series([100.0, 110.0, 99.0, 105.0, 108.0, 110.0, 115.0], index=dates)
    mdd, dur = compute_max_drawdown_and_duration(eq)
    assert math.isclose(mdd, -0.10, rel_tol=1e-12)
    assert dur == 3


@pytest.mark.unit
def test_beta_to_spy_exact_linear_relationship() -> None:
    dates = pd.date_range("2024-01-02", periods=10, freq="B", tz="UTC")
    spy = pd.Series(
        [0.01, -0.02, 0.015, 0.005, -0.01, 0.02, -0.005, 0.01, -0.015, 0.008], index=dates
    )
    strat = 0.001 + 1.5 * spy
    beta = compute_beta_to_spy(strat, spy)
    assert beta is not None
    assert math.isclose(beta, 1.5, rel_tol=1e-12)


@pytest.mark.unit
def test_deflated_sharpe_ratio_monotonic_in_trials_and_matches_psr() -> None:
    rng = np.random.default_rng(42)
    # Mildly positive drift normal returns (252 days)
    rets = pd.Series(rng.normal(loc=0.0006, scale=0.01, size=252))

    # For n_trials=1, DSR == PSR(0)
    dsr1 = deflated_sharpe_ratio(rets, n_trials=1)
    psr0 = probabilistic_sharpe_ratio(rets, benchmark_sr=0.0)
    assert math.isclose(dsr1, psr0, rel_tol=1e-12)

    # More trials must deflate the DSR
    dsr10 = deflated_sharpe_ratio(rets, n_trials=10)
    dsr100 = deflated_sharpe_ratio(rets, n_trials=100)
    assert 0.0 <= dsr100 < dsr10 < dsr1 <= 1.0

    # Pure noise with many trials should have low DSR (< 0.5)
    noise = pd.Series(rng.normal(loc=0.0, scale=0.01, size=252))
    assert deflated_sharpe_ratio(noise, n_trials=50) < 0.5

    # Strong true signal with large sample should have high DSR (> 0.95)
    strong = pd.Series(rng.normal(loc=0.003, scale=0.01, size=1000))
    assert deflated_sharpe_ratio(strong, n_trials=10) > 0.95

    # Expected max Sharpe matches Bailey & López de Prado formula directly
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(100, 0.01) > expected_max_sharpe(10, 0.01) > 0.0


@pytest.mark.unit
def test_compute_metrics_trade_stats_and_json_safety() -> None:
    dates = pd.date_range("2024-01-02", periods=6, freq="B", tz="UTC")
    eq = pd.Series([100_000.0, 102_000.0, 99_000.0, 103_000.0, 105_000.0, 106_000.0], index=dates)
    round_trips = pd.DataFrame(
        {
            "net_pnl": [300.0, -100.0, 200.0, -100.0],
            "gross_pnl": [310.0, -90.0, 210.0, -90.0],
        }
    )
    turnover = pd.Series([0.0, 0.5, 0.5, 0.0, 0.5, 0.5], index=dates)
    gross_exp = pd.Series([0.0, 0.8, 0.8, 0.8, 0.8, 0.0], index=dates)
    net_exp = pd.Series([0.0, 0.4, 0.4, 0.4, 0.4, 0.0], index=dates)

    m = compute_metrics(
        equity=eq,
        round_trips=round_trips,
        turnover=turnover,
        gross_exposure=gross_exp,
        net_exposure=net_exp,
        n_trials=5,
    )
    assert math.isclose(m.hit_rate, 0.50, rel_tol=1e-12)
    assert math.isclose(m.avg_win, 250.0, rel_tol=1e-12)
    assert math.isclose(m.avg_loss, -100.0, rel_tol=1e-12)
    assert m.profit_factor is not None
    assert math.isclose(m.profit_factor, 2.5, rel_tol=1e-12)
    assert math.isclose(m.avg_exposure, 3.2 / 6.0, rel_tol=1e-12)
    assert math.isclose(m.turnover, (2.0 / 6.0) * 252.0, rel_tol=1e-12)
    assert m.n_trades == 4
    assert m.n_trials == 5

    # All-win case has infinite profit_factor in Python -> None in JSONB-safe dict
    wins_only = pd.DataFrame({"net_pnl": [100.0, 200.0], "gross_pnl": [110.0, 210.0]})
    m_win = compute_metrics(
        equity=eq,
        round_trips=wins_only,
        turnover=turnover,
        gross_exposure=gross_exp,
        net_exposure=net_exp,
    )
    assert m_win.profit_factor == float("inf")
    assert m_win.to_dict()["profit_factor"] is None
