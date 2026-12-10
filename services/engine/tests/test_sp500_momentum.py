"""Unit tests for point-in-time S&P 500 membership loader and xs_momentum PIT filtering."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from engine.backtest.daily import run_daily_backtest
from engine.sp500 import SP500Membership, normalize_sp500_ticker
from engine.strategies.xs_momentum import XsMomentumStrategy


@pytest.mark.unit
def test_sp500_membership_strictly_point_in_time_and_normalizes_tickers(tmp_path: Path) -> None:
    csv_file = tmp_path / "sp500.csv"
    csv_file.write_text(
        'date,tickers\n2020-01-02,"AAPL,BRK-B,OLD1"\n2021-06-01,"AAPL,BRK.B,NEW1"\n',
        encoding="utf-8",
    )
    mem = SP500Membership.from_csv(csv_file)
    assert normalize_sp500_ticker("brk-b ") == "BRK.B"
    assert normalize_sp500_ticker("RVTY (Previously PKI)") == "RVTY"

    # Before earliest snapshot -> empty
    assert mem.members_as_of(date(2019, 12, 31)) == frozenset()
    # On/after 2020-01-02, before 2021-06-01 -> includes OLD1, NOT NEW1 (no look-ahead!)
    assert mem.members_as_of(date(2020, 1, 2)) == frozenset({"AAPL", "BRK.B", "OLD1"})
    assert mem.members_as_of(date(2021, 5, 31)) == frozenset({"AAPL", "BRK.B", "OLD1"})
    # On/after 2021-06-01 -> OLD1 removed, NEW1 added
    assert mem.members_as_of(date(2021, 6, 1)) == frozenset({"AAPL", "BRK.B", "NEW1"})
    assert mem.all_tickers_between(date(2020, 1, 1), date(2021, 12, 31)) == [
        "AAPL",
        "BRK.B",
        "NEW1",
        "OLD1",
    ]


@pytest.mark.unit
def test_xs_momentum_respects_point_in_time_membership_switch() -> None:
    # 2022-01-03 .. 2023-06-30; stock WINNER has highest momentum all along,
    # but ONLY enters S&P 500 membership on 2023-04-01!
    days = trading_days(date(2022, 1, 3), date(2023, 6, 30))
    ts = pd.DatetimeIndex([daily_bar_ts(d) for d in days])
    n = len(ts)

    rows = []
    for sym, rate in (("S1", 0.0002), ("S2", 0.0004), ("WINNER", 0.0020)):
        px = 100.0 * ((1.0 + rate) ** np.arange(n))
        for t_val, c in zip(ts, px, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "ts": t_val,
                    "open": float(c),
                    "high": float(c) * 1.005,
                    "low": float(c) * 0.995,
                    "close": float(c),
                    "volume": 500_000,
                }
            )
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()

    def pit_members(d: date) -> frozenset[str]:
        if d < date(2023, 4, 1):
            return frozenset({"S1", "S2"})
        return frozenset({"S1", "S2", "WINNER"})

    strat = XsMomentumStrategy(
        top_quantile=0.40,  # 1 stock out of 2 or 3
        membership_by_date=pit_members,
    )
    w = strat.target_weights(bars, pd.DataFrame(index=bars.index))

    # On 2023-03-31 month-end (before WINNER joins), WINNER must have weight 0.0, S2 = 1.0!
    mar_end = daily_bar_ts(date(2023, 3, 31))
    assert w.loc[mar_end, "WINNER"] == 0.0
    assert math.isclose(w.loc[mar_end, "S2"], 1.0, rel_tol=1e-12)

    # On 2023-04-28 month-end (after WINNER joins), WINNER takes top rank = 1.0!
    apr_end = daily_bar_ts(date(2023, 4, 28))
    assert math.isclose(w.loc[apr_end, "WINNER"], 1.0, rel_tol=1e-12)
    assert w.loc[apr_end, "S2"] == 0.0


@pytest.mark.unit
def test_daily_backtest_liquidates_delisted_position_on_exit_signal() -> None:
    """When a held stock stops having bars (delisted), a target=0 exit closes at last close."""
    dates = pd.date_range("2024-01-02 21:00", periods=4, freq="B", tz="UTC")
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
            "high": 105.0,
            "low": 100.0,
            "close": 105.0,
            "volume": 100_000,
        },
        # AAA delists after day 1 (missing bars on days 2 and 3)
        {
            "symbol": "SPY",
            "ts": dates[0],
            "open": 400.0,
            "high": 401.0,
            "low": 399.0,
            "close": 400.0,
            "volume": 100_000,
        },
        {
            "symbol": "SPY",
            "ts": dates[1],
            "open": 400.0,
            "high": 401.0,
            "low": 399.0,
            "close": 400.0,
            "volume": 100_000,
        },
        {
            "symbol": "SPY",
            "ts": dates[2],
            "open": 400.0,
            "high": 401.0,
            "low": 399.0,
            "close": 400.0,
            "volume": 100_000,
        },
        {
            "symbol": "SPY",
            "ts": dates[3],
            "open": 400.0,
            "high": 401.0,
            "low": 399.0,
            "close": 400.0,
            "volume": 100_000,
        },
    ]
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()
    # Enter AAA at d1 open (signal d0=0.5), exit at d2 open (signal d1=0.0) when AAA has no d2 bar!
    weights = pd.DataFrame({"AAA": [0.5, 0.0, 0.0, 0.0], "SPY": [0.0, 0.0, 0.0, 0.0]}, index=dates)
    out = run_daily_backtest(bars, weights, initial_equity=100_000.0)

    assert out.positions_net.loc[dates[1], "AAA"] > 0.0
    assert out.positions_net.loc[dates[2], "AAA"] == 0.0
    assert out.positions_net.loc[dates[3], "AAA"] == 0.0
    assert out.equity_net.notna().all()


@pytest.mark.unit
def test_xs_momentum_pit_membership_zero_lookahead() -> None:
    """Truncating bars at date t must yield identical signals up to t with PIT membership."""
    days = trading_days(date(2022, 1, 3), date(2023, 6, 30))
    ts = pd.DatetimeIndex([daily_bar_ts(d) for d in days])
    rng = np.random.default_rng(123)
    rows = []
    for sym in ("S1", "S2", "S3", "S4"):
        rets = rng.normal(0.0004, 0.015, size=len(ts))
        px = 100.0 * np.cumprod(1.0 + rets)
        for t_val, c in zip(ts, px, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "ts": t_val,
                    "open": float(c),
                    "high": float(c) * 1.01,
                    "low": float(c) * 0.99,
                    "close": float(c),
                    "volume": 500_000,
                }
            )
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()

    def pit_members(d: date) -> frozenset[str]:
        if d < date(2023, 3, 15):
            return frozenset({"S1", "S2", "S3"})
        return frozenset({"S2", "S3", "S4"})

    strat = XsMomentumStrategy(top_quantile=0.40, membership_by_date=pit_members)
    full_w = strat.target_weights(bars, pd.DataFrame(index=bars.index))

    for cut_idx in (280, 310, 340):
        cut_ts = ts[cut_idx]
        trunc_bars = bars.loc[bars.index.get_level_values("ts") <= cut_ts]
        trunc_w = strat.target_weights(trunc_bars, pd.DataFrame(index=trunc_bars.index))
        pd.testing.assert_frame_equal(
            full_w.loc[:cut_ts],
            trunc_w.reindex(columns=full_w.columns, fill_value=0.0),
            check_exact=False,
            atol=1e-12,
        )
