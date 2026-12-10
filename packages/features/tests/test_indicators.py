"""Reference-value unit tests for every indicator on fixture and synthetic data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.indicators import (
    adx,
    atr,
    bollinger_bands,
    dist_from_52w_high,
    donchian,
    ema,
    ichimoku,
    log_returns,
    macd,
    momentum_12_1,
    realised_volatility,
    relative_return_to_sector_etf,
    returns,
    rolling_beta_to_benchmark,
    rsi,
    session_vwap,
    sma,
    volume_zscore,
)

FIXTURE_PATH = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "bars_sample.parquet"


@pytest.fixture(scope="module")
def sample_bars() -> pd.DataFrame:
    """Load the frozen pre-holdout fixture dataset."""
    df = pd.read_parquet(FIXTURE_PATH)
    return df.sort_index()


def _manual_wilder_ewm(values: np.ndarray, period: int) -> np.ndarray:
    alpha = 1.0 / period
    out = np.full(len(values), np.nan, dtype=np.float64)
    state: float | None = None
    valid_count = 0
    for i, v in enumerate(values):
        if np.isnan(v):
            continue
        valid_count += 1
        state = float(v) if state is None else (1.0 - alpha) * state + alpha * float(v)
        if valid_count >= period:
            out[i] = state
    return out


@pytest.mark.unit
def test_returns_log_returns_and_momentum_12_1(sample_bars: pd.DataFrame) -> None:
    """Verify returns, log returns, and 12-1 momentum against direct array formulas."""
    rets = returns(sample_bars)
    lrets = log_returns(sample_bars)
    mom = momentum_12_1(sample_bars)

    aapl = sample_bars.xs("AAPL", level="symbol")["close"].to_numpy(dtype=np.float64)
    idx = 300
    for w in (1, 5, 20, 60, 120, 252):
        expected_r = aapl[idx] / aapl[idx - w] - 1.0
        expected_lr = np.log(aapl[idx] / aapl[idx - w])
        assert rets.xs("AAPL", level="symbol")[f"ret_{w}d"].iloc[idx] == pytest.approx(
            expected_r, rel=1e-12
        )
        assert lrets.xs("AAPL", level="symbol")[f"log_ret_{w}d"].iloc[idx] == pytest.approx(
            expected_lr, rel=1e-12
        )

    expected_mom = aapl[idx - 21] / aapl[idx - 252] - 1.0
    assert mom.xs("AAPL", level="symbol").iloc[idx] == pytest.approx(expected_mom, rel=1e-12)


@pytest.mark.unit
def test_realised_volatility_and_atr_against_reference(sample_bars: pd.DataFrame) -> None:
    """Verify realised volatility (20, 60) and Wilder ATR(14) against hand recurrences."""
    rvol = realised_volatility(sample_bars)
    spy_close = sample_bars.xs("SPY", level="symbol")["close"].to_numpy(dtype=np.float64)
    lr = np.diff(np.log(spy_close))
    idx = 100
    assert rvol.xs("SPY", level="symbol")["rvol_20"].iloc[idx] == pytest.approx(
        np.std(lr[idx - 20 : idx], ddof=1) * np.sqrt(252.0), rel=1e-12
    )
    assert rvol.xs("SPY", level="symbol")["rvol_60"].iloc[idx] == pytest.approx(
        np.std(lr[idx - 60 : idx], ddof=1) * np.sqrt(252.0), rel=1e-12
    )

    atr14 = atr(sample_bars, period=14)
    nvda = sample_bars.xs("NVDA", level="symbol")
    h = nvda["high"].to_numpy(dtype=np.float64)
    lo = nvda["low"].to_numpy(dtype=np.float64)
    c = nvda["close"].to_numpy(dtype=np.float64)
    prev_c = np.concatenate(([np.nan], c[:-1]))
    tr = np.nanmax(np.vstack([h - lo, np.abs(h - prev_c), np.abs(lo - prev_c)]), axis=0)
    expected_atr = _manual_wilder_ewm(tr, 14)
    assert atr14.xs("NVDA", level="symbol").iloc[50] == pytest.approx(expected_atr[50], rel=1e-12)


@pytest.mark.unit
def test_sma_ema_and_macd_against_reference(sample_bars: pd.DataFrame) -> None:
    """Verify SMA, EMA, and MACD(12, 26, 9) against exact recursive formulas."""
    smas = sma(sample_bars)
    emas = ema(sample_bars)
    m = macd(sample_bars)

    msft = sample_bars.xs("MSFT", level="symbol")["close"].to_numpy(dtype=np.float64)
    idx = 250
    for w in (10, 20, 50, 200):
        assert smas.xs("MSFT", level="symbol")[f"sma_{w}"].iloc[idx] == pytest.approx(
            np.mean(msft[idx - w + 1 : idx + 1]), rel=1e-12
        )

    # Hand EMA(10) recurrence
    alpha10 = 2.0 / (10.0 + 1.0)
    state = msft[0]
    for v in msft[1 : idx + 1]:
        state = alpha10 * v + (1.0 - alpha10) * state
    assert emas.xs("MSFT", level="symbol")["ema_10"].iloc[idx] == pytest.approx(state, rel=1e-12)

    # MACD line = EMA12 - EMA26; hist = line - signal
    msft_m = m.xs("MSFT", level="symbol")
    e12 = ema(sample_bars, windows=(12,)).xs("MSFT", level="symbol")["ema_12"]
    e26 = ema(sample_bars, windows=(26,)).xs("MSFT", level="symbol")["ema_26"]
    assert msft_m["macd_12_26"].iloc[idx] == pytest.approx((e12 - e26).iloc[idx], rel=1e-12)
    assert msft_m["macd_hist_12_26_9"].iloc[idx] == pytest.approx(
        msft_m["macd_12_26"].iloc[idx] - msft_m["macd_signal_9"].iloc[idx], rel=1e-12
    )


@pytest.mark.unit
def test_rsi_and_adx_analytic_and_fixture_references(sample_bars: pd.DataFrame) -> None:
    """Verify RSI(2, 14) and ADX(14) on both monotonic synthetic trends and real fixture data."""
    # Analytic check: strictly increasing series with TR == +DM == 1.0 -> RSI=100, -DI=0, ADX=100
    dates = [datetime(2024, 1, 2, 21, 0, tzinfo=UTC) + timedelta(days=i) for i in range(60)]
    idx_up = pd.MultiIndex.from_arrays([["UP"] * 60, dates], names=["symbol", "ts"])
    prices = np.arange(100.0, 160.0, 1.0)
    df_up = pd.DataFrame(
        {
            "open": prices - 0.5,
            "high": prices,
            "low": prices - 0.5,
            "close": prices,
            "volume": 1000.0,
        },
        index=idx_up,
    )
    r_up = rsi(df_up)
    a_up = adx(df_up)
    assert r_up["rsi_2"].iloc[-1] == pytest.approx(100.0, abs=1e-12)
    assert r_up["rsi_14"].iloc[-1] == pytest.approx(100.0, abs=1e-12)
    assert a_up["plus_di_14"].iloc[-1] > 98.0
    assert a_up["minus_di_14"].iloc[-1] == pytest.approx(0.0, abs=1e-9)
    assert a_up["adx_14"].iloc[-1] == pytest.approx(100.0, abs=1e-9)

    # Hand-computed Wilder ADX(14) on AAPL from fixture
    aapl = sample_bars.xs("AAPL", level="symbol")
    ah = aapl["high"].to_numpy(dtype=np.float64)
    al = aapl["low"].to_numpy(dtype=np.float64)
    ac = aapl["close"].to_numpy(dtype=np.float64)
    up_m = np.concatenate(([np.nan], np.diff(ah)))
    dn_m = np.concatenate(([np.nan], -np.diff(al)))
    p_dm = np.where((up_m > dn_m) & (up_m > 0.0), up_m, 0.0)
    m_dm = np.where((dn_m > up_m) & (dn_m > 0.0), dn_m, 0.0)
    prev_ac = np.concatenate(([np.nan], ac[:-1]))
    tr_a = np.nanmax(np.vstack([ah - al, np.abs(ah - prev_ac), np.abs(al - prev_ac)]), axis=0)
    atr_a = _manual_wilder_ewm(tr_a, 14)
    p_di = 100.0 * _manual_wilder_ewm(p_dm, 14) / atr_a
    m_di = 100.0 * _manual_wilder_ewm(m_dm, 14) / atr_a
    dx_a = 100.0 * np.abs(p_di - m_di) / (p_di + m_di)
    expected_adx = _manual_wilder_ewm(dx_a, 14)
    assert adx(sample_bars, period=14).xs("AAPL", level="symbol")["adx_14"].iloc[
        100
    ] == pytest.approx(expected_adx[100], rel=1e-12)

    # Hand-computed RSI(14) on JPM from fixture
    jpm_c = sample_bars.xs("JPM", level="symbol")["close"].to_numpy(dtype=np.float64)
    delta = np.concatenate(([np.nan], np.diff(jpm_c)))
    gains = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    losses = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))
    avg_g = _manual_wilder_ewm(gains, 14)
    avg_l = _manual_wilder_ewm(losses, 14)
    expected_rsi14 = 100.0 - 100.0 / (1.0 + avg_g[80] / avg_l[80])
    actual_rsi = rsi(sample_bars).xs("JPM", level="symbol")["rsi_14"].iloc[80]
    assert actual_rsi == pytest.approx(expected_rsi14, rel=1e-12)


@pytest.mark.unit
def test_bollinger_donchian_and_ichimoku_references(sample_bars: pd.DataFrame) -> None:
    """Verify Bollinger (20, 2), Donchian (10, 20, 55), and past-shifted Ichimoku (9, 26, 52)."""
    bb = bollinger_bands(sample_bars, window=20, num_std=2.0).xs("XOM", level="symbol")
    xom_c = sample_bars.xs("XOM", level="symbol")["close"].to_numpy(dtype=np.float64)
    i = 100
    win = xom_c[i - 19 : i + 1]
    mid = float(np.mean(win))
    std = float(np.std(win, ddof=0))
    assert bb["bb_mid_20"].iloc[i] == pytest.approx(mid, rel=1e-12)
    assert bb["bb_upper_20_2"].iloc[i] == pytest.approx(mid + 2 * std, rel=1e-12)
    assert bb["bb_pct_b_20_2"].iloc[i] == pytest.approx(
        (xom_c[i] - (mid - 2 * std)) / (4 * std), rel=1e-12
    )
    assert bb["bb_bandwidth_20_2"].iloc[i] == pytest.approx((4 * std) / mid, rel=1e-12)

    don = donchian(sample_bars).xs("NVDA", level="symbol")
    nvda = sample_bars.xs("NVDA", level="symbol")
    h = nvda["high"].to_numpy(dtype=np.float64)
    lo = nvda["low"].to_numpy(dtype=np.float64)
    for w in (10, 20, 55):
        assert don[f"donchian_high_{w}"].iloc[i] == pytest.approx(np.max(h[i - w + 1 : i + 1]))
        assert don[f"donchian_low_{w}"].iloc[i] == pytest.approx(np.min(lo[i - w + 1 : i + 1]))

    ichi = ichimoku(sample_bars).xs("AAPL", level="symbol")
    aapl = sample_bars.xs("AAPL", level="symbol")
    ah = aapl["high"].to_numpy(dtype=np.float64)
    al = aapl["low"].to_numpy(dtype=np.float64)
    ac = aapl["close"].to_numpy(dtype=np.float64)
    j = 120
    # Tenkan(9) and Kijun(26) at j
    exp_tenkan_j = 0.5 * (np.max(ah[j - 8 : j + 1]) + np.min(al[j - 8 : j + 1]))
    exp_kijun_j = 0.5 * (np.max(ah[j - 25 : j + 1]) + np.min(al[j - 25 : j + 1]))
    assert ichi["ichimoku_tenkan_9"].iloc[j] == pytest.approx(exp_tenkan_j, rel=1e-12)
    assert ichi["ichimoku_kijun_26"].iloc[j] == pytest.approx(exp_kijun_j, rel=1e-12)
    # Senkou B at j is the 52-bar midpoint from j - 26!
    k = j - 26
    exp_senkou_b = 0.5 * (np.max(ah[k - 51 : k + 1]) + np.min(al[k - 51 : k + 1]))
    assert ichi["ichimoku_senkou_b"].iloc[j] == pytest.approx(exp_senkou_b, rel=1e-12)
    assert ichi["ichimoku_chikou_ret_26"].iloc[j] == pytest.approx(ac[j] / ac[k] - 1.0, rel=1e-12)


@pytest.mark.unit
def test_session_vwap_resets_across_ny_sessions() -> None:
    """Intraday session VWAP computes cumulative PV/V and resets cleanly on a new NY trading day."""
    day1 = [datetime(2024, 6, 10, 13, 30, tzinfo=UTC) + timedelta(minutes=m) for m in range(35)]
    day2 = [datetime(2024, 6, 11, 13, 30, tzinfo=UTC) + timedelta(minutes=m) for m in range(5)]
    times = day1 + day2
    idx = pd.MultiIndex.from_arrays([["SPY"] * len(times), times], names=["symbol", "ts"])
    closes = [100.0 + (0.2 * m if m < 35 else 50.0) for m in range(len(times))]
    df = pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [100.0] * len(times),
        },
        index=idx,
    )
    out = session_vwap(df, zscore_window=30)
    # Day 1 bar 0: vwap = 100.0; Day 1 bar 2: mean(100.0, 100.2, 100.4) = 100.2
    assert out["session_vwap"].iloc[0] == pytest.approx(100.0, rel=1e-12)
    assert out["session_vwap"].iloc[2] == pytest.approx(100.2, rel=1e-12)
    assert np.isfinite(out["vwap_zscore_30"].iloc[34])
    # Day 2 bar 0 (index 35): VWAP resets to 150.0 and z-score resets to NaN!
    assert out["session_vwap"].iloc[35] == pytest.approx(150.0, rel=1e-12)
    assert np.isnan(out["vwap_zscore_30"].iloc[35])


@pytest.mark.unit
def test_volume_zscore_dist_52w_beta_and_sector_relative_return(sample_bars: pd.DataFrame) -> None:
    """Verify volume z-score(20), dist from 52w high, beta to SPY(60), and sector relative ret."""
    vz = volume_zscore(sample_bars, window=20).xs("AAPL", level="symbol")
    aapl_v = sample_bars.xs("AAPL", level="symbol")["volume"].to_numpy(dtype=np.float64)
    i = 80
    exp_vz = (aapl_v[i] - np.mean(aapl_v[i - 19 : i + 1])) / np.std(aapl_v[i - 19 : i + 1], ddof=1)
    assert vz.iloc[i] == pytest.approx(exp_vz, rel=1e-12)

    d52 = dist_from_52w_high(sample_bars).xs("NVDA", level="symbol")
    nvda_c = sample_bars.xs("NVDA", level="symbol")["close"].to_numpy(dtype=np.float64)
    j = 300
    assert d52.iloc[j] == pytest.approx(
        nvda_c[j] / np.max(nvda_c[j - 251 : j + 1]) - 1.0, rel=1e-12
    )
    assert (d52.dropna() <= 1e-12).all()

    beta = rolling_beta_to_benchmark(sample_bars, benchmark_symbol="SPY", window=60)
    # SPY beta to itself is exactly 1.0
    assert beta.xs("SPY", level="symbol").iloc[100] == pytest.approx(1.0, rel=1e-12)
    # AAPL beta matches direct cov / var
    r1 = returns(sample_bars, windows=(1,))["ret_1d"]
    ra = r1.xs("AAPL", level="symbol").iloc[41:101].to_numpy(dtype=np.float64)
    rs = r1.xs("SPY", level="symbol").iloc[41:101].to_numpy(dtype=np.float64)
    exp_beta = np.cov(ra, rs, ddof=1)[0, 1] / np.var(rs, ddof=1)
    assert beta.xs("AAPL", level="symbol").iloc[100] == pytest.approx(exp_beta, rel=1e-12)

    sector_map = {"AAPL": "XLK", "JPM": "XLF", "XOM": "XLE"}
    rel = relative_return_to_sector_etf(sample_bars, sector_map, window=20)
    r20 = returns(sample_bars, windows=(20,))["ret_20d"]
    exp_rel = r20.xs("AAPL", level="symbol").iloc[100] - r20.xs("XLK", level="symbol").iloc[100]
    assert rel.xs("AAPL", level="symbol").iloc[100] == pytest.approx(exp_rel, rel=1e-12)
