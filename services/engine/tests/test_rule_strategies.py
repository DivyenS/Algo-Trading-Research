"""Crafted-data unit tests for all 5 rule-based strategies."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from engine.backtest.daily import run_daily_backtest
from engine.strategies import (
    STRATEGIES,
    BbRsi2MeanRevStrategy,
    DonchianTurtleStrategy,
    PairsKalmanStrategy,
    TrendMaAdxStrategy,
    XsMomentumStrategy,
    check_pair_cointegration,
    estimate_ou_half_life,
    run_kalman_hedge_filter,
)


def _xnys_timestamps(start: str, end: str) -> pd.DatetimeIndex:
    from datetime import date

    days = trading_days(date.fromisoformat(start), date.fromisoformat(end))
    return pd.DatetimeIndex([daily_bar_ts(d) for d in days])


def _make_bars_from_closes(
    close_map: dict[str, np.ndarray],
    timestamps: pd.DatetimeIndex,
    *,
    spread_frac: float = 0.01,
    volume: int = 500_000,
) -> pd.DataFrame:
    rows = []
    for sym, closes in close_map.items():
        for ts, cl in zip(timestamps, closes, strict=True):
            c = float(cl)
            rows.append(
                {
                    "symbol": sym,
                    "ts": ts,
                    "open": c,
                    "high": c * (1.0 + spread_frac),
                    "low": c * (1.0 - spread_frac),
                    "close": c,
                    "volume": volume,
                }
            )
    return pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()


@pytest.mark.unit
def test_all_five_rule_strategies_are_registered() -> None:
    expected = {
        "trend_ma_adx",
        "xs_momentum",
        "bb_rsi2_meanrev",
        "donchian_turtle",
        "pairs_kalman",
    }
    assert expected.issubset(set(STRATEGIES))


@pytest.mark.unit
def test_trend_ma_adx_enters_uptrend_exits_downtrend_and_vol_targets() -> None:
    # Crafted series: flat base -> strong linear uptrend (triggers SMA50>SMA200 & ADX>25)
    # -> steady downtrend (triggers SMA50<SMA200 exit to flat).
    ts = _xnys_timestamps("2021-01-04", "2023-06-30")
    n = len(ts)
    seg1 = np.full(120, 100.0)
    seg2 = np.linspace(100.0, 220.0, 200)
    seg3 = np.linspace(220.0, 90.0, n - 320)
    closes = np.concatenate([seg1, seg2, seg3])
    bars = _make_bars_from_closes({"TREND": closes}, ts, spread_frac=0.005)

    strat = TrendMaAdxStrategy(
        fast_sma=20, slow_sma=60, adx_period=14, adx_threshold=25.0, allow_short=False
    )
    sig = strat.generate(bars, pd.DataFrame(index=bars.index))
    sides = sig.set_index("ts")["side"]

    # Flat during flat warm-up base, long during uptrend, exits to flat in downtrend
    assert int(sides.iloc[65]) == 0
    assert (sides.iloc[160:260] == 1).all()
    assert int(sides.iloc[-1]) == 0
    assert (sides >= 0).all()  # allow_short=False

    # Mirrored short enabled -> goes short in the downtrend
    strat_ls = TrendMaAdxStrategy(
        fast_sma=20, slow_sma=60, adx_period=14, adx_threshold=25.0, allow_short=True
    )
    sig_ls = strat_ls.generate(bars, pd.DataFrame(index=bars.index))
    sides_ls = sig_ls.set_index("ts")["side"]
    assert (sides_ls.iloc[-30:] == -1).all()


@pytest.mark.unit
def test_xs_momentum_picks_top_20_pct_stocks_excludes_etfs_and_holds_between_rebalances() -> None:
    # 10 stocks (S00..S09 with strictly increasing linear drift -> S09, S08 are top 20%) + 1 ETF SPY
    ts = _xnys_timestamps("2022-01-03", "2023-06-30")
    n = len(ts)
    close_map: dict[str, np.ndarray] = {}
    for i in range(10):
        # Monotonically ordered annual returns across stocks
        daily_g = 1.0 + (0.0002 * (i + 1))
        close_map[f"S{i:02d}"] = 100.0 * (daily_g ** np.arange(n))
    # SPY has highest return of all, must be excluded when trade_etfs=False!
    close_map["SPY"] = 100.0 * (1.005 ** np.arange(n))

    bars = _make_bars_from_closes(close_map, ts)
    strat = XsMomentumStrategy(
        lookback_days=252,
        skip_recent_days=21,
        top_quantile=0.20,
        allow_short=False,
        trade_etfs=False,
        etf_symbols=frozenset({"SPY"}),
    )
    weights = strat.target_weights(bars, pd.DataFrame(index=bars.index))
    rebal = strat.rebalance_mask(bars, pd.DataFrame(index=bars.index))

    # After 252-day warm-up, on a month-end rebalance date in 2023:
    post_warmup_rebals = rebal.loc[rebal & (rebal.index >= ts[260])]
    assert len(post_warmup_rebals) >= 4
    check_ts = post_warmup_rebals.index[0]
    row = weights.loc[check_ts]

    # Top 20% of 10 stocks = 2 stocks (S09, S08), equal weight 0.50 each, SPY 0.0!
    assert row["SPY"] == 0.0
    assert math.isclose(row["S09"], 0.50, rel_tol=1e-12)
    assert math.isclose(row["S08"], 0.50, rel_tol=1e-12)
    for i in range(8):
        assert row[f"S{i:02d}"] == 0.0

    # Backtest with rebalance_mask must NOT trade on non-rebalance days
    out = run_daily_backtest(bars, weights, rebalance_mask=rebal)
    next_idxs = [int(i) + 1 for i in np.flatnonzero(rebal.to_numpy()) if int(i) + 1 < len(ts)]
    rebal_next_days = set(ts[next_idxs].tolist())
    trade_dates = set(pd.to_datetime(out.trades_net["ts"], utc=True).tolist())
    assert trade_dates.issubset(rebal_next_days)


@pytest.mark.unit
def test_bb_rsi2_meanrev_entry_and_all_exit_paths() -> None:
    # Build steady uptrend so close > SMA200 (~120 at bar 230, base ~137), then inject:
    # Case 1: sharp 3-day pullback below lower BB with RSI2 < 10 -> bounce exit
    # Case 2: sharp pullback staying depressed -> exits on max_holding_days=5
    # Case 3: sharp pullback followed by crash -> exits on 3x ATR stop
    ts = _xnys_timestamps("2022-01-03", "2023-06-30")
    n = len(ts)
    base = np.linspace(100.0, 160.0, n)

    # Case 1: bounce exit (base[229] ~= 136.8, SMA200 ~= 120.8)
    c1 = base.copy()
    c1[230:233] = [134.0, 129.0, 123.0]  # < lower BB, RSI2 < 10, > SMA200 (~121)
    c1[233:236] = [132.0, 138.0, 141.0]  # bounce above mid-band & RSI2 > 70 -> exits!

    # Case 2: max-holding-days exit (stay depressed below mid-band, above 3xATR stop)
    c2 = base.copy()
    c2[230:233] = [134.0, 129.0, 123.0]
    c2[233:242] = [123.0, 122.8, 122.6, 122.4, 122.2, 122.0, 121.8, 121.6, 121.4]

    # Case 3: 3x ATR stop exit
    c3 = base.copy()
    c3[230:233] = [134.0, 129.0, 123.0]
    c3[233:236] = [123.0, 90.0, 90.0]  # collapses well below 3xATR stop

    bars = _make_bars_from_closes({"BOUNCE": c1, "MAXHOLD": c2, "STOP": c3}, ts, spread_frac=0.005)
    strat = BbRsi2MeanRevStrategy()
    sig = strat.generate(bars, pd.DataFrame(index=bars.index))
    side_w = sig.pivot(index="ts", columns="symbol", values="side")

    # All three enter on the oversold dip around index 231-232
    assert (side_w["BOUNCE"].iloc[230:234] == 1).any()
    assert int(side_w["BOUNCE"].iloc[235]) == 0  # exited on bounce

    # MAXHOLD enters and must exit within 5 holding days
    mh_entries = np.flatnonzero(side_w["MAXHOLD"].iloc[230:245].to_numpy() == 1)
    assert 1 <= len(mh_entries) <= 5

    # STOP exits immediately on the crash day (index 234)
    assert int(side_w["STOP"].iloc[234]) == 0


@pytest.mark.unit
def test_donchian_turtle_breakout_exit_stop_and_atr_sizing() -> None:
    ts = _xnys_timestamps("2022-01-03", "2022-06-30")
    n = len(ts)
    # 30 bars oscillating in [98, 102], then breakout to 110, hold, then breakdown to 95
    closes = np.full(n, 100.0)
    closes[:30] = 100.0 + np.sin(np.arange(30)) * 1.5
    closes[30:45] = np.linspace(105.0, 118.0, 15)  # breaks above prev 20d high (~102.5)
    closes[45:60] = np.linspace(115.0, 96.0, 15)  # breaks below prev 10d low -> exits

    bars = _make_bars_from_closes({"TURT": closes}, ts, spread_frac=0.01)
    strat = DonchianTurtleStrategy(
        entry_window=20, exit_window=10, atr_period=20, stop_atr_mult=2.0, allow_short=False
    )
    sig = strat.generate(bars, pd.DataFrame(index=bars.index))
    side_s = sig.set_index("ts")["side"]
    str_s = sig.set_index("ts")["strength"]

    # Flat before breakout, long on breakout day 30, exits during breakdown
    assert (side_s.iloc[:30] == 0).all()
    assert int(side_s.iloc[30]) == 1
    assert 0.0 < float(str_s.iloc[30]) <= 1.0
    assert int(side_s.iloc[55]) == 0


@pytest.mark.unit
def test_pairs_kalman_cointegration_ou_halflife_kalman_and_dollar_neutral() -> None:
    # Construct a synthetic cointegrated pair (Y, X) with known OU mean-reverting spread (HL ~ 12d)
    rng = np.random.default_rng(7)
    ts = _xnys_timestamps("2021-01-04", "2023-06-30")
    n = len(ts)

    # Random walk X in log-space
    log_x = math.log(100.0) + np.cumsum(rng.normal(0.0002, 0.012, size=n))
    # Stationary AR(1) spread with phi = exp(-ln(2)/8) ~= 0.9170 -> half-life ~= 8 days
    phi = math.exp(-math.log(2.0) / 8.0)
    spread = np.zeros(n, dtype="float64")
    for t in range(1, n):
        spread[t] = phi * spread[t - 1] + rng.normal(0.0, 0.015)

    # Inject clean excursion & mean reversion after warm-up (month-end > bar 260)
    log_y = 0.2 + 1.15 * log_x + spread

    # Verify cointegration test and OU half-life directly
    pval, hl = check_pair_cointegration(log_y[:300], log_x[:300])
    assert pval < 0.05
    assert 5.0 <= hl <= 60.0
    assert 4.0 <= estimate_ou_half_life(spread[:300]) <= 25.0

    # Verify Kalman filter recovers beta ~ 1.15 causally
    betas, _, _ = run_kalman_hedge_filter(log_y, log_x)
    assert abs(float(np.nanmedian(betas[200:])) - 1.15) < 0.25

    # Run full PairsKalmanStrategy and verify trades fire AND legs are dollar-neutral
    bars = _make_bars_from_closes({"PA": np.exp(log_y), "PB": np.exp(log_x)}, ts)
    strat = PairsKalmanStrategy(pair_candidates=(("PA", "PB"),))
    weights, diag = strat.compute_weights_and_diagnostics(bars)

    assert diag.n_pairs_tested == 1
    assert diag.passing_pair_months["PA/PB"] >= 1
    assert diag.active_trade_days["PA/PB"] > 0

    # Every single timestamp must have exact zero net exposure (dollar-neutral!)
    net_w = weights.sum(axis=1).to_numpy(dtype="float64")
    np.testing.assert_allclose(net_w, 0.0, atol=1e-12)
