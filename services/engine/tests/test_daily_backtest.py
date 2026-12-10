"""Golden tests for the CostModel and vectorized daily backtester."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from engine.backtest.daily import run_daily_backtest
from engine.costs import CostConfig, CostModel


@pytest.mark.unit
def test_cost_model_tiers_and_intraday_multiplier() -> None:
    model = CostModel.from_yaml(
        market_caps_usd={"MEGA": 500_000_000_000.0, "SMALL": 10_000_000_000.0}
    )

    # SPY/QQQ: 1 bp daily, 2 bps intraday
    assert model.half_spread_bps("SPY") == 1.0
    assert model.half_spread_bps("QQQ") == 1.0
    assert model.half_spread_bps("SPY", is_intraday=True) == 2.0

    # Other ETFs & mega-cap (> $200bn): 2 bps daily, 4 bps intraday
    assert model.half_spread_bps("XLK") == 2.0
    assert model.half_spread_bps("MEGA") == 2.0
    assert model.half_spread_bps("XLK", is_intraday=True) == 4.0

    # Default stock: 5 bps daily, 10 bps intraday
    assert model.half_spread_bps("SMALL") == 5.0
    assert model.half_spread_bps("SMALL", is_intraday=True) == 10.0

    # Slippage: 1 + 10 * (order_notional / ADV20_notional)
    # order=$50,000, ADV20=$1,000,000 -> 1 + 10 * 0.05 = 1.5 bps
    assert math.isclose(model.slippage_bps(50_000.0, 1_000_000.0), 1.5, rel_tol=1e-12)

    # Full cost breakdown for SMALL: 0 comm + 5 spread + 1.5 slip = 6.5 bps -> $32.50
    bd = model.trade_cost("SMALL", 50_000.0, 1_000_000.0)
    assert math.isclose(bd.total_bps, 6.5, rel_tol=1e-12)
    assert math.isclose(bd.total_cost, 32.5, rel_tol=1e-12)

    # Short borrow: 0.5% / yr / 252 trading days on short market value
    assert model.daily_borrow_cost(50_000.0) == 0.0  # long pays 0
    assert math.isclose(model.daily_borrow_cost(-50_000.0), 50_000.0 * 0.005 / 252.0, rel_tol=1e-12)


@pytest.mark.unit
def test_daily_backtest_golden_long_and_short_with_costs() -> None:
    """Hand-calculated 4-day golden test with one long stock (AAA) and one short ETF (SPY).

    Timeline (signal at close t executes at open t+1):
    - Day 0: flat; signal emitted after close 0 -> AAA weight +0.50, SPY weight -0.50
    - Day 1 open: execute AAA buy & SPY short at open[1], using ADV20 from day 0 close*vol
    - Day 1 close: MTM + 1 day of short borrow cost on SPY
    - Day 2 open: weights unchanged -> minor MTM drift rebalance at open[2] (we set exact
      day-1 close signal to 0.0 so Day 2 open exits cleanly for crystal-clear hand verification!)
    """
    dates = pd.date_range("2024-01-02 21:00", periods=4, freq="B", tz="UTC")
    rows = [
        # AAA (default stock: 5 bps half-spread)
        # Day 0: close=100, vol=10_000 -> ADV20_notional at Day 1 open = $1,000,000
        {
            "symbol": "AAA",
            "ts": dates[0],
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 10_000,
        },
        # Day 1: open=100, close=110, vol=10_000 -> ADV20 at Day 2 open = 1,050,000
        {
            "symbol": "AAA",
            "ts": dates[1],
            "open": 100.0,
            "high": 111.0,
            "low": 99.0,
            "close": 110.0,
            "volume": 10_000,
        },
        # Day 2: open=110, close=112, vol=10_000
        {
            "symbol": "AAA",
            "ts": dates[2],
            "open": 110.0,
            "high": 113.0,
            "low": 109.0,
            "close": 112.0,
            "volume": 10_000,
        },
        # Day 3: open=112, close=112, vol=10_000
        {
            "symbol": "AAA",
            "ts": dates[3],
            "open": 112.0,
            "high": 112.0,
            "low": 112.0,
            "close": 112.0,
            "volume": 10_000,
        },
        # SPY (1 bp half-spread)
        # Day 0: close=200, vol=10_000 -> ADV20_notional at Day 1 open = $2,000,000
        {
            "symbol": "SPY",
            "ts": dates[0],
            "open": 200.0,
            "high": 201.0,
            "low": 199.0,
            "close": 200.0,
            "volume": 10_000,
        },
        # Day 1: open=200, close=190, vol=10_000 -> ADV20 at Day 2 open = 1,950,000
        {
            "symbol": "SPY",
            "ts": dates[1],
            "open": 200.0,
            "high": 201.0,
            "low": 189.0,
            "close": 190.0,
            "volume": 10_000,
        },
        # Day 2: open=190, close=188, vol=10_000
        {
            "symbol": "SPY",
            "ts": dates[2],
            "open": 190.0,
            "high": 191.0,
            "low": 187.0,
            "close": 188.0,
            "volume": 10_000,
        },
        # Day 3: open=188, close=188, vol=10_000
        {
            "symbol": "SPY",
            "ts": dates[3],
            "open": 188.0,
            "high": 188.0,
            "low": 188.0,
            "close": 188.0,
            "volume": 10_000,
        },
    ]
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()

    # Signal at Day 0 close: +0.50 AAA, -0.50 SPY (enters at Day 1 open).
    # Signal at Day 1 close:  0.00 AAA,  0.00 SPY (exits at Day 2 open).
    weights = pd.DataFrame(
        {"AAA": [0.50, 0.0, 0.0, 0.0], "SPY": [-0.50, 0.0, 0.0, 0.0]},
        index=dates,
    )

    cm = CostModel(CostConfig(), etf_symbols=["SPY"])
    out = run_daily_backtest(bars, weights, cost_model=cm, initial_equity=100_000.0)

    # --- Hand-calculated GROSS (before costs) ---
    # Day 0: flat -> equity = 100,000
    # Day 1 open: buy 500 AAA @ 100 ($50,000), short 250 SPY @ 200 (-$50,000). Cash = 100,000.
    # Day 1 close: 500*110 = +55,000 (+5k), -250*190 = -47,500 (+2.5k) -> equity = 107,500
    # Day 2 open: sell 500 AAA @ 110 (+55,000), cover 250 SPY @ 190 (-47,500) -> cash = 107,500
    # Day 3: flat -> equity = 107,500
    np.testing.assert_allclose(
        out.equity_gross.to_numpy(),
        [100_000.0, 107_500.0, 107_500.0, 107_500.0],
        atol=1e-9,
    )

    # --- Hand-calculated NET (after costs) ---
    # Day 1 open entry costs:
    #   AAA buy $50,000, ADV20 = $1,000,000:
    #     spread = 5 bps, slippage = 1 + 10*(50k/1M) = 1.5 bps -> total 6.5 bps = $32.50
    aaa_entry_cost = 50_000.0 * (5.0 + 1.0 + 10.0 * (50_000.0 / 1_000_000.0)) / 10_000.0
    #   SPY short $50,000, ADV20 = $2,000,000:
    #     spread = 1 bp, slippage = 1 + 10*(50k/2M) = 1.25 bps -> total 2.25 bps = $11.25
    spy_entry_cost = 50_000.0 * (1.0 + 1.0 + 10.0 * (50_000.0 / 2_000_000.0)) / 10_000.0
    # Day 1 close short borrow on SPY: 250 * 190 = $47,500 short value * (0.005 / 252)
    spy_borrow_d1 = 47_500.0 * (0.005 / 252.0)

    expected_eq_d1 = 107_500.0 - aaa_entry_cost - spy_entry_cost - spy_borrow_d1

    # Day 2 open exit costs:
    #   AAA sell 500 @ 110 = $55,000, ADV20 = (1,000,000 + 1,100,000)/2 = $1,050,000:
    aaa_exit_cost = 55_000.0 * (5.0 + 1.0 + 10.0 * (55_000.0 / 1_050_000.0)) / 10_000.0
    #   SPY cover 250 @ 190 = $47,500, ADV20 = (2,000,000 + 1,900,000)/2 = $1,950,000:
    spy_exit_cost = 47_500.0 * (1.0 + 1.0 + 10.0 * (47_500.0 / 1_950_000.0)) / 10_000.0

    expected_eq_d2 = expected_eq_d1 - aaa_exit_cost - spy_exit_cost

    np.testing.assert_allclose(
        out.equity_net.to_numpy(),
        [100_000.0, expected_eq_d1, expected_eq_d2, expected_eq_d2],
        atol=1e-9,
    )

    # Verify exposures, turnover, borrow costs, trades, and round-trips
    assert math.isclose(out.borrow_costs.iloc[1], spy_borrow_d1, rel_tol=1e-12)
    assert out.borrow_costs.iloc[0] == 0.0
    assert out.borrow_costs.iloc[2] == 0.0
    assert math.isclose(
        out.total_trade_costs,
        aaa_entry_cost + spy_entry_cost + aaa_exit_cost + spy_exit_cost,
        rel_tol=1e-12,
    )
    assert len(out.trades_net) == 4
    assert len(out.round_trips_net) == 2

    # Exposure on Day 1 close: gross = (55,000 + 47,500) / eq_d1, net = (55,000 - 47,500) / eq_d1
    assert math.isclose(
        out.gross_exposure.iloc[1], (55_000.0 + 47_500.0) / expected_eq_d1, rel_tol=1e-12
    )
    assert math.isclose(
        out.net_exposure.iloc[1], (55_000.0 - 47_500.0) / expected_eq_d1, rel_tol=1e-12
    )
    # Turnover on Day 1 open: 0.5 * (50,000 + 50,000) / 100,000 = 0.50
    assert math.isclose(out.turnover.iloc[1], 0.50, rel_tol=1e-12)

    # Round-trip net PnLs must reconcile exactly to net equity change!
    assert math.isclose(
        float(out.round_trips_net["net_pnl"].sum()),
        expected_eq_d2 - 100_000.0,
        rel_tol=1e-10,
    )
    spy_rt = out.round_trips_net.loc[out.round_trips_net["symbol"] == "SPY"].iloc[0]
    assert int(spy_rt["side"]) == -1
    assert math.isclose(float(spy_rt["borrow_cost"]), spy_borrow_d1, rel_tol=1e-12)


@pytest.mark.unit
def test_daily_backtest_signal_timing_has_no_lookahead() -> None:
    """A signal emitted at close of day t must never earn day t's open-to-close move."""
    dates = pd.date_range("2024-01-02 21:00", periods=3, freq="B", tz="UTC")
    bars = pd.DataFrame(
        [
            {
                "symbol": "AAA",
                "ts": dates[0],
                "open": 100.0,
                "high": 150.0,
                "low": 100.0,
                "close": 150.0,
                "volume": 100_000,
            },
            {
                "symbol": "AAA",
                "ts": dates[1],
                "open": 150.0,
                "high": 150.0,
                "low": 150.0,
                "close": 150.0,
                "volume": 100_000,
            },
            {
                "symbol": "AAA",
                "ts": dates[2],
                "open": 150.0,
                "high": 150.0,
                "low": 150.0,
                "close": 150.0,
                "volume": 100_000,
            },
        ]
    ).set_index(["symbol", "ts"])
    # Signal triggers on day 0 after seeing +50% surge; day 1 & 2 are flat at 150.
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 1.0]}, index=dates)
    out = run_daily_backtest(bars, weights, initial_equity=100_000.0)
    # Gross equity must stay 100,000 (cannot capture day 0's +50% move!).
    np.testing.assert_allclose(
        out.equity_gross.to_numpy(), [100_000.0, 100_000.0, 100_000.0], atol=1e-9
    )
    assert out.positions_gross.iloc[0]["AAA"] == 0.0


@pytest.mark.unit
def test_daily_backtest_handles_partial_history_symbols() -> None:
    """Symbols starting mid-backtest (like LIN / XLC) must not introduce NaNs."""
    dates = pd.date_range("2024-01-02 21:00", periods=4, freq="B", tz="UTC")
    rows = [
        {
            "symbol": "AAA",
            "ts": dates[0],
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 10_000,
        },
        {
            "symbol": "AAA",
            "ts": dates[1],
            "open": 100.0,
            "high": 103.0,
            "low": 100.0,
            "close": 102.0,
            "volume": 10_000,
        },
        {
            "symbol": "AAA",
            "ts": dates[2],
            "open": 102.0,
            "high": 105.0,
            "low": 102.0,
            "close": 104.0,
            "volume": 10_000,
        },
        {
            "symbol": "AAA",
            "ts": dates[3],
            "open": 104.0,
            "high": 106.0,
            "low": 104.0,
            "close": 105.0,
            "volume": 10_000,
        },
        # LATE starts on day 2 only
        {
            "symbol": "LATE",
            "ts": dates[2],
            "open": 50.0,
            "high": 52.0,
            "low": 50.0,
            "close": 52.0,
            "volume": 20_000,
        },
        {
            "symbol": "LATE",
            "ts": dates[3],
            "open": 52.0,
            "high": 55.0,
            "low": 51.0,
            "close": 54.0,
            "volume": 20_000,
        },
    ]
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()
    weights = pd.DataFrame({"AAA": [0.5, 0.5, 0.5, 0.5], "LATE": [0.5, 0.5, 0.5, 0.5]}, index=dates)
    out = run_daily_backtest(bars, weights, initial_equity=100_000.0)
    assert out.equity_net.notna().all()
    assert out.positions_net.loc[dates[1], "LATE"] == 0.0
    assert out.positions_net.loc[dates[2], "LATE"] > 0.0


@pytest.mark.unit
def test_daily_backtest_entry_exit_mode_avoids_drift_churn() -> None:
    """In entry_exit mode, continuing positions hold exact shares until exit without daily trims."""
    dates = pd.date_range("2024-01-02 21:00", periods=5, freq="B", tz="UTC")
    rows = [
        {
            "symbol": "AAA",
            "ts": dates[0],
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 100_000,
        },
        {
            "symbol": "AAA",
            "ts": dates[1],
            "open": 100.0,
            "high": 112.0,
            "low": 100.0,
            "close": 110.0,
            "volume": 100_000,
        },
        {
            "symbol": "AAA",
            "ts": dates[2],
            "open": 110.0,
            "high": 122.0,
            "low": 110.0,
            "close": 120.0,
            "volume": 100_000,
        },
        {
            "symbol": "AAA",
            "ts": dates[3],
            "open": 120.0,
            "high": 126.0,
            "low": 120.0,
            "close": 125.0,
            "volume": 100_000,
        },
        {
            "symbol": "AAA",
            "ts": dates[4],
            "open": 125.0,
            "high": 126.0,
            "low": 124.0,
            "close": 125.0,
            "volume": 100_000,
        },
    ]
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"])
    # Hold weight 0.5 for 3 days (d0, d1, d2) then exit at d3 close -> d4 open
    weights = pd.DataFrame({"AAA": [0.5, 0.5, 0.5, 0.0, 0.0]}, index=dates)

    out = run_daily_backtest(bars, weights, initial_equity=100_000.0, rebalance_mode="entry_exit")
    # Exactly 2 fills (1 entry @ d1 open, 1 exit @ d4 open) and 1 round-trip trade!
    assert len(out.trades_net) == 2
    assert len(out.round_trips_net) == 1
    assert math.isclose(out.positions_net.loc[dates[1], "AAA"], 500.0, rel_tol=1e-12)
    assert math.isclose(out.positions_net.loc[dates[2], "AAA"], 500.0, rel_tol=1e-12)
    assert math.isclose(out.positions_net.loc[dates[3], "AAA"], 500.0, rel_tol=1e-12)
    assert out.positions_net.loc[dates[4], "AAA"] == 0.0
