"""Golden tests for the event-driven 1-minute intraday backtester."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import time

import numpy as np
import pandas as pd
import pytest

from engine.backtest.intraday import run_intraday_backtest
from engine.costs import CostConfig, CostModel


@pytest.mark.unit
def test_intraday_golden_doubled_spread_and_flat_by_close() -> None:
    """6-minute golden test: entry at t+1 open, 2x half-spread, and 15:55 NY flatten."""
    # 2024-01-02 (EST = UTC-5): 15:52 .. 15:57 America/New_York
    ny_ts = pd.date_range("2024-01-02 15:52", periods=6, freq="1min", tz="America/New_York")
    utc_ts = ny_ts.tz_convert("UTC")

    # Single stock AAA (default half-spread = 5 bps daily -> 10 bps intraday!)
    # Fixed ADV20_notional = $1,000,000 for exact hand calculation.
    rows = [
        {
            "symbol": "AAA",
            "ts": utc_ts[0],
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 1000,
        },  # 15:52 signal=+0.5
        {
            "symbol": "AAA",
            "ts": utc_ts[1],
            "open": 100.0,
            "high": 102.0,
            "low": 100.0,
            "close": 102.0,
            "volume": 1000,
        },  # 15:53 fill buy @ 100
        {
            "symbol": "AAA",
            "ts": utc_ts[2],
            "open": 102.0,
            "high": 104.0,
            "low": 102.0,
            "close": 104.0,
            "volume": 1000,
        },  # 15:54 hold
        {
            "symbol": "AAA",
            "ts": utc_ts[3],
            "open": 104.0,
            "high": 105.0,
            "low": 104.0,
            "close": 105.0,
            "volume": 1000,
        },  # 15:55 flatten triggered!
        {
            "symbol": "AAA",
            "ts": utc_ts[4],
            "open": 105.0,
            "high": 106.0,
            "low": 105.0,
            "close": 106.0,
            "volume": 1000,
        },  # 15:56 fill exit @ 105
        {
            "symbol": "AAA",
            "ts": utc_ts[5],
            "open": 106.0,
            "high": 107.0,
            "low": 106.0,
            "close": 107.0,
            "volume": 1000,
        },  # 15:57 flat
    ]
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()

    # Strategy keeps requesting +0.5; engine must force-flatten at 15:55 -> exit at 15:56 open.
    weights = pd.DataFrame({"AAA": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]}, index=utc_ts)

    cm = CostModel(CostConfig())
    out = run_intraday_backtest(
        bars,
        weights,
        cost_model=cm,
        initial_equity=100_000.0,
        adv20_notional={"AAA": 1_000_000.0},
        flatten_time_ny=time(15, 55),
    )

    # Verify flat-by-close enforcement at 15:56 and 15:57 NY (zero overnight borrow).
    assert out.positions_net.loc[utc_ts[4], "AAA"] == 0.0
    assert out.positions_net.loc[utc_ts[5], "AAA"] == 0.0
    assert out.positions_gross.loc[utc_ts[5], "AAA"] == 0.0
    assert out.borrow_costs.sum() == 0.0

    # Verify exact hand-calculated gross P&L and 2x spread cost with weight=1.0.
    weights_full = pd.DataFrame({"AAA": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, index=utc_ts)
    out2 = run_intraday_backtest(
        bars,
        weights_full,
        cost_model=cm,
        initial_equity=100_000.0,
        adv20_notional={"AAA": 1_000_000.0},
        flatten_time_ny=time(15, 55),
    )

    # Gross: buy 1,000 shares @ 15:53 open (100), sell 1,000 shares @ 15:56 open (105) -> +$5,000
    np.testing.assert_allclose(
        out2.equity_gross.to_numpy(),
        [100_000.0, 102_000.0, 104_000.0, 105_000.0, 105_000.0, 105_000.0],
        atol=1e-9,
    )

    # Net:
    # Entry @ 15:53 open: notional = $100,000; intraday half-spread = 5 * 2 = 10 bps;
    #   slippage = 1 + 10 * (100,000 / 1,000,000) = 2 bps -> total = 12 bps = $120.00
    #   cash = -$120.00, qty = 1,000 shares
    entry_cost = 100_000.0 * (10.0 + 1.0 + 10.0 * (100_000.0 / 1_000_000.0)) / 10_000.0
    # Verify exact round-trip net PnL reconciliation when flat at session close.
    assert out2.positions_net.iloc[-1]["AAA"] == 0.0
    assert math.isclose(
        out2.trades_net.iloc[0]["spread_cost"], 100_000.0 * 10.0 / 10_000.0, rel_tol=1e-12
    )
    assert math.isclose(out2.trades_net.iloc[0]["total_cost"], entry_cost, rel_tol=1e-12)
    assert math.isclose(
        float(out2.round_trips_net["net_pnl"].sum()),
        float(out2.equity_net.iloc[-1] - 100_000.0),
        rel_tol=1e-10,
    )


@pytest.mark.unit
def test_intraday_callback_exact_two_trade_short_golden() -> None:
    """Event-driven callback golden test: short SPY for 2 minutes, force-closed at session end."""
    # 3 bars ending early at 13:00 NY: tests callback entry and exit before session close.
    ny_ts = pd.date_range("2024-01-02 12:58", periods=3, freq="1min", tz="America/New_York")
    utc_ts = ny_ts.tz_convert("UTC")

    rows = [
        {
            "symbol": "SPY",
            "ts": utc_ts[0],
            "open": 400.0,
            "high": 400.0,
            "low": 400.0,
            "close": 400.0,
            "volume": 5000,
        },
        {
            "symbol": "SPY",
            "ts": utc_ts[1],
            "open": 400.0,
            "high": 400.0,
            "low": 396.0,
            "close": 396.0,
            "volume": 5000,
        },
        {
            "symbol": "SPY",
            "ts": utc_ts[2],
            "open": 396.0,
            "high": 396.0,
            "low": 392.0,
            "close": 392.0,
            "volume": 5000,
        },
    ]
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"])

    seen_bars: list[pd.Timestamp] = []

    def strategy_cb(
        ts: pd.Timestamp,
        bar_slice: Mapping[str, Mapping[str, float]],
        positions: Mapping[str, float],
        equity: float,
    ) -> dict[str, float]:
        del bar_slice, equity
        seen_bars.append(ts)
        # Enter -0.5 short on bar 0 -> fills at bar 1 open (400); exit via {} on bar 1 -> bar 2 open
        if positions.get("SPY", 0.0) == 0.0 and ts == utc_ts[0]:
            return {"SPY": -0.5}
        return {}

    cm = CostModel(CostConfig(), etf_symbols=["SPY"])
    out = run_intraday_backtest(
        bars,
        on_bar=strategy_cb,
        cost_model=cm,
        initial_equity=100_000.0,
        adv20_notional={"SPY": 10_000_000.0},
    )

    # Bar 0 (12:58): callback emits -0.5 -> fills at bar 1 open (400): -125 shares (-$50,000).
    # Bar 1 (12:59): callback emits {} -> covers 125 shares at bar 2 open (396, +$49,500).
    # Gross PnL = 125 * (400 - 396) = +$500.00!
    assert math.isclose(out.equity_gross.iloc[-1], 100_500.0, rel_tol=1e-12)

    # Net costs (SPY intraday half-spread = 1 * 2 = 2 bps):
    # Entry ($50,000): spread 2 bps + slip (1 + 10*(50k/10M) = 1.05 bps) = 3.05 bps = $15.25
    # Exit  ($49,500): spread 2 bps + slip (1 + 10*(49.5k/10M) = 1.0495 bps) = 3.0495 bps
    entry_c = 50_000.0 * (2.0 + 1.0 + 10.0 * (50_000.0 / 10_000_000.0)) / 10_000.0
    exit_c = 49_500.0 * (2.0 + 1.0 + 10.0 * (49_500.0 / 10_000_000.0)) / 10_000.0
    expected_net_final = 100_500.0 - entry_c - exit_c

    assert math.isclose(out.equity_net.iloc[-1], expected_net_final, rel_tol=1e-12)
    assert out.positions_net.iloc[-1]["SPY"] == 0.0
    assert len(out.round_trips_net) == 1
    assert math.isclose(
        float(out.round_trips_net.iloc[0]["net_pnl"]), 500.0 - entry_c - exit_c, rel_tol=1e-12
    )


@pytest.mark.unit
def test_intraday_force_closes_on_early_close_session_boundary() -> None:
    """Even if a session ends before 15:55 NY (half-day), positions must close on the last bar."""
    d1 = pd.date_range(
        "2024-07-03 12:58", periods=3, freq="1min", tz="America/New_York"
    ).tz_convert("UTC")
    d2 = pd.date_range(
        "2024-07-05 09:30", periods=2, freq="1min", tz="America/New_York"
    ).tz_convert("UTC")
    all_ts = d1.append(d2)

    rows = [
        {
            "symbol": "AAA",
            "ts": t,
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 1000,
        }
        for t in all_ts
    ]
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"])
    weights = pd.DataFrame({"AAA": [0.5, 0.5, 0.5, 0.0, 0.0]}, index=all_ts)

    out = run_intraday_backtest(
        bars, weights, initial_equity=100_000.0, adv20_notional={"AAA": 1e7}
    )
    # Position entered at d1[1] open, must be force-closed at d1[2] close -> 0 overnight into d2!
    assert out.positions_net.loc[d1[1], "AAA"] > 0.0
    assert out.positions_net.loc[d1[2], "AAA"] == 0.0
    assert out.positions_net.loc[d2[0], "AAA"] == 0.0


@pytest.mark.unit
def test_intraday_respects_no_entry_before_ny() -> None:
    """Opening blackout (e.g. first 15 min) prevents entries before ``no_entry_before_ny``."""
    ny_ts = pd.date_range("2024-01-02 09:43", periods=5, freq="1min", tz="America/New_York")
    utc_ts = ny_ts.tz_convert("UTC")
    rows = [
        {
            "symbol": "SPY",
            "ts": t,
            "open": 400.0,
            "high": 400.0,
            "low": 400.0,
            "close": 400.0,
            "volume": 1000,
        }
        for t in utc_ts
    ]
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"])
    weights = pd.DataFrame({"SPY": [0.5, 0.5, 0.5, 0.5, 0.5]}, index=utc_ts)

    out = run_intraday_backtest(
        bars,
        weights,
        initial_equity=100_000.0,
        adv20_notional={"SPY": 1e7},
        no_entry_before_ny=time(9, 45),
    )
    # 09:43 & 09:44 blocked -> no fill at 09:44/09:45; 09:45 signal fills at 09:46 open.
    assert out.positions_net.loc[utc_ts[0], "SPY"] == 0.0
    assert out.positions_net.loc[utc_ts[1], "SPY"] == 0.0
    assert out.positions_net.loc[utc_ts[2], "SPY"] == 0.0
    assert out.positions_net.loc[utc_ts[3], "SPY"] > 0.0
    assert out.positions_net.loc[utc_ts[4], "SPY"] == 0.0  # force-closed at session end
