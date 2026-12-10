"""Pure, point-in-time-safe technical and market indicators on ``(symbol, ts)`` DataFrames.

All functions accept a pandas DataFrame indexed by a two-level MultiIndex ``(symbol, ts)``
with timezone-aware UTC ``ts`` and float64 OHLCV columns. Every computation is strictly
causal (values at time ``t`` depend ONLY on observations with timestamp ``<= t``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

NY_TIMEZONE = "America/New_York"
TRADING_DAYS_PER_YEAR = 252.0


def validate_bars_index(bars: pd.DataFrame) -> pd.DataFrame:
    """Validate MultiIndex ``(symbol, ts)`` and return a sorted copy-safe view.

    Raises:
        ValueError: If ``bars`` does not have a 2-level ``(symbol, ts)`` MultiIndex
            or is missing required OHLCV columns.
    """
    if not isinstance(bars.index, pd.MultiIndex) or bars.index.nlevels != 2:
        raise ValueError("bars must be indexed by a 2-level MultiIndex (symbol, ts)")
    if list(bars.index.names) != ["symbol", "ts"]:
        df = bars.copy()
        df.index = df.index.set_names(["symbol", "ts"])
    else:
        df = bars
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
    return df


def _require_columns(bars: pd.DataFrame, cols: Sequence[str]) -> None:
    missing = [c for c in cols if c not in bars.columns]
    if missing:
        raise ValueError(f"bars is missing required columns: {missing}")


def _to_float_series(series: pd.Series[Any]) -> pd.Series[float]:
    return series.astype("float64")


def _wilder_rma(series: pd.Series[float], period: int) -> pd.Series[float]:
    alpha = 1.0 / float(period)
    return _to_float_series(series.ewm(alpha=alpha, min_periods=period, adjust=False).mean())


def returns(
    bars: pd.DataFrame,
    *,
    windows: Sequence[int] = (1, 5, 20, 60, 120, 252),
    price_col: str = "close",
) -> pd.DataFrame:
    """Compute simple trailing percentage returns over each horizon in ``windows``."""
    df = validate_bars_index(bars)
    _require_columns(df, [price_col])
    close = _to_float_series(df[price_col])
    grouped = close.groupby(level="symbol", sort=False)

    out: dict[str, pd.Series[float]] = {}
    for w in windows:
        if w <= 0:
            raise ValueError(f"Return window must be positive, got {w}")
        out[f"ret_{w}d"] = _to_float_series(close / grouped.shift(w) - 1.0)
    return pd.DataFrame(out, index=df.index)


def log_returns(
    bars: pd.DataFrame,
    *,
    windows: Sequence[int] = (1, 5, 20, 60, 120, 252),
    price_col: str = "close",
) -> pd.DataFrame:
    """Compute trailing log returns ``ln(close_t / close_{t-w})`` over ``windows``."""
    df = validate_bars_index(bars)
    _require_columns(df, [price_col])
    close = _to_float_series(df[price_col])
    log_price = pd.Series(np.log(close.to_numpy(dtype=np.float64)), index=df.index, dtype="float64")
    grouped = log_price.groupby(level="symbol", sort=False)

    out: dict[str, pd.Series[float]] = {}
    for w in windows:
        if w <= 0:
            raise ValueError(f"Log-return window must be positive, got {w}")
        out[f"log_ret_{w}d"] = _to_float_series(grouped.diff(periods=w))
    return pd.DataFrame(out, index=df.index)


def momentum_12_1(
    bars: pd.DataFrame,
    *,
    lookback: int = 252,
    skip: int = 21,
    price_col: str = "close",
) -> pd.Series[float]:
    """Compute classic 12-1 momentum: ``close_{t-skip} / close_{t-lookback} - 1``."""
    if skip < 0 or lookback <= skip:
        raise ValueError(f"Require lookback > skip >= 0, got lookback={lookback}, skip={skip}")
    df = validate_bars_index(bars)
    _require_columns(df, [price_col])
    close = _to_float_series(df[price_col])
    grouped = close.groupby(level="symbol", sort=False)
    p_recent = grouped.shift(skip)
    p_old = grouped.shift(lookback)
    mom = _to_float_series(p_recent / p_old - 1.0)
    mom.name = "mom_12_1"
    return mom


def realised_volatility(
    bars: pd.DataFrame,
    *,
    windows: Sequence[int] = (20, 60),
    annualisation: float = TRADING_DAYS_PER_YEAR,
    price_col: str = "close",
) -> pd.DataFrame:
    """Compute annualised trailing realised volatility of 1-day log returns."""
    df = validate_bars_index(bars)
    lr1 = log_returns(df, windows=(1,), price_col=price_col)["log_ret_1d"]
    grouped = lr1.groupby(level="symbol", sort=False)
    scale = float(np.sqrt(annualisation))

    out: dict[str, pd.Series[float]] = {}
    for w in windows:
        if w < 2:
            raise ValueError(f"Volatility window must be >= 2, got {w}")
        vol = grouped.transform(lambda s, win=w: s.rolling(win, min_periods=win).std(ddof=1))
        out[f"rvol_{w}"] = _to_float_series(vol * scale)
    return pd.DataFrame(out, index=df.index)


def true_range(bars: pd.DataFrame) -> pd.Series[float]:
    """Compute point-in-time True Range per ``(symbol, ts)``."""
    df = validate_bars_index(bars)
    _require_columns(df, ["high", "low", "close"])
    high = _to_float_series(df["high"])
    low = _to_float_series(df["low"])
    prev_close = _to_float_series(df["close"]).groupby(level="symbol", sort=False).shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr_series = _to_float_series(tr)
    tr_series.name = "true_range"
    return tr_series


def atr(bars: pd.DataFrame, *, period: int = 14) -> pd.Series[float]:
    """Compute Wilder's Average True Range ``ATR(period)``."""
    if period <= 0:
        raise ValueError(f"ATR period must be positive, got {period}")
    df = validate_bars_index(bars)
    tr = true_range(df)
    res = tr.groupby(level="symbol", sort=False).transform(lambda s: _wilder_rma(s, period))
    out = _to_float_series(res)
    out.name = f"atr_{period}"
    return out


def sma(
    bars: pd.DataFrame,
    *,
    windows: Sequence[int] = (10, 20, 50, 200),
    price_col: str = "close",
) -> pd.DataFrame:
    """Compute Simple Moving Averages for each window in ``windows``."""
    df = validate_bars_index(bars)
    _require_columns(df, [price_col])
    close = _to_float_series(df[price_col])
    grouped = close.groupby(level="symbol", sort=False)

    out: dict[str, pd.Series[float]] = {}
    for w in windows:
        if w <= 0:
            raise ValueError(f"SMA window must be positive, got {w}")
        out[f"sma_{w}"] = _to_float_series(
            grouped.transform(lambda s, win=w: s.rolling(win, min_periods=win).mean())
        )
    return pd.DataFrame(out, index=df.index)


def ema(
    bars: pd.DataFrame,
    *,
    windows: Sequence[int] = (10, 20, 50, 200),
    price_col: str = "close",
) -> pd.DataFrame:
    """Compute Exponential Moving Averages (``adjust=False``) over ``windows``."""
    df = validate_bars_index(bars)
    _require_columns(df, [price_col])
    close = _to_float_series(df[price_col])
    grouped = close.groupby(level="symbol", sort=False)

    out: dict[str, pd.Series[float]] = {}
    for w in windows:
        if w <= 0:
            raise ValueError(f"EMA window must be positive, got {w}")
        out[f"ema_{w}"] = _to_float_series(
            grouped.transform(
                lambda s, win=w: s.ewm(span=win, min_periods=win, adjust=False).mean()
            )
        )
    return pd.DataFrame(out, index=df.index)


def adx(bars: pd.DataFrame, *, period: int = 14) -> pd.DataFrame:
    """Compute Wilder's ``ADX(period)``, ``+DI``, and ``-DI``."""
    if period <= 0:
        raise ValueError(f"ADX period must be positive, got {period}")
    df = validate_bars_index(bars)
    _require_columns(df, ["high", "low", "close"])

    high = _to_float_series(df["high"])
    low = _to_float_series(df["low"])
    up_move = high.groupby(level="symbol", sort=False).diff()
    down_move = -low.groupby(level="symbol", sort=False).diff()

    plus_dm = _to_float_series(
        pd.Series(
            np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
            index=df.index,
        )
    )
    minus_dm = _to_float_series(
        pd.Series(
            np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
            index=df.index,
        )
    )
    tr = true_range(df)

    atr_s = tr.groupby(level="symbol", sort=False).transform(lambda s: _wilder_rma(s, period))
    plus_dm_s = plus_dm.groupby(level="symbol", sort=False).transform(
        lambda s: _wilder_rma(s, period)
    )
    minus_dm_s = minus_dm.groupby(level="symbol", sort=False).transform(
        lambda s: _wilder_rma(s, period)
    )

    safe_atr = atr_s.replace(0.0, np.nan)
    plus_di = _to_float_series(100.0 * (plus_dm_s / safe_atr))
    minus_di = _to_float_series(100.0 * (minus_dm_s / safe_atr))

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = _to_float_series(100.0 * (plus_di - minus_di).abs() / di_sum)
    adx_val = _to_float_series(
        dx.groupby(level="symbol", sort=False).transform(lambda s: _wilder_rma(s, period))
    )

    return pd.DataFrame(
        {
            f"adx_{period}": adx_val,
            f"plus_di_{period}": plus_di,
            f"minus_di_{period}": minus_di,
        },
        index=df.index,
    )


def rsi(
    bars: pd.DataFrame,
    *,
    periods: Sequence[int] = (2, 14),
    price_col: str = "close",
) -> pd.DataFrame:
    """Compute Wilder's Relative Strength Index for each period in ``periods``."""
    df = validate_bars_index(bars)
    _require_columns(df, [price_col])
    close = _to_float_series(df[price_col])
    delta = close.groupby(level="symbol", sort=False).diff()
    gain = _to_float_series(delta.clip(lower=0.0))
    loss = _to_float_series((-delta).clip(lower=0.0))

    out: dict[str, pd.Series[float]] = {}
    for p in periods:
        if p <= 0:
            raise ValueError(f"RSI period must be positive, got {p}")
        avg_gain = gain.groupby(level="symbol", sort=False).transform(
            lambda s, per=p: _wilder_rma(s, per)
        )
        avg_loss = loss.groupby(level="symbol", sort=False).transform(
            lambda s, per=p: _wilder_rma(s, per)
        )
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi_vals = 100.0 - (100.0 / (1.0 + rs))
        # When avg_loss == 0 and avg_gain > 0 -> RSI = 100; both 0 -> RSI = 50
        both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
        only_gain = (avg_gain > 0.0) & (avg_loss == 0.0)
        rsi_vals = rsi_vals.mask(only_gain, 100.0).mask(both_zero, 50.0)
        out[f"rsi_{p}"] = _to_float_series(rsi_vals)
    return pd.DataFrame(out, index=df.index)


def macd(
    bars: pd.DataFrame,
    *,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    price_col: str = "close",
) -> pd.DataFrame:
    """Compute MACD line, signal line, and histogram ``(fast, slow, signal)``."""
    if fast <= 0 or slow <= fast or signal <= 0:
        raise ValueError(f"Invalid MACD params: fast={fast}, slow={slow}, signal={signal}")
    df = validate_bars_index(bars)
    _require_columns(df, [price_col])
    emas = ema(df, windows=(fast, slow), price_col=price_col)
    macd_line = _to_float_series(emas[f"ema_{fast}"] - emas[f"ema_{slow}"])
    macd_signal = _to_float_series(
        macd_line.groupby(level="symbol", sort=False).transform(
            lambda s: s.ewm(span=signal, min_periods=signal, adjust=False).mean()
        )
    )
    macd_hist = _to_float_series(macd_line - macd_signal)
    return pd.DataFrame(
        {
            f"macd_{fast}_{slow}": macd_line,
            f"macd_signal_{signal}": macd_signal,
            f"macd_hist_{fast}_{slow}_{signal}": macd_hist,
        },
        index=df.index,
    )


def bollinger_bands(
    bars: pd.DataFrame,
    *,
    window: int = 20,
    num_std: float = 2.0,
    price_col: str = "close",
) -> pd.DataFrame:
    """Compute Bollinger mid, upper, lower, ``%B``, and bandwidth (population std ``ddof=0``)."""
    if window < 2 or num_std <= 0:
        raise ValueError(f"Invalid Bollinger params: window={window}, num_std={num_std}")
    df = validate_bars_index(bars)
    _require_columns(df, [price_col])
    close = _to_float_series(df[price_col])
    grouped = close.groupby(level="symbol", sort=False)

    mid = _to_float_series(
        grouped.transform(lambda s: s.rolling(window, min_periods=window).mean())
    )
    std = _to_float_series(
        grouped.transform(lambda s: s.rolling(window, min_periods=window).std(ddof=0))
    )
    upper = _to_float_series(mid + num_std * std)
    lower = _to_float_series(mid - num_std * std)
    width = (upper - lower).replace(0.0, np.nan)
    pct_b = _to_float_series((close - lower) / width)
    bandwidth = _to_float_series((upper - lower) / mid.replace(0.0, np.nan))

    std_tag = int(num_std) if float(num_std).is_integer() else str(num_std).replace(".", "_")
    return pd.DataFrame(
        {
            f"bb_mid_{window}": mid,
            f"bb_upper_{window}_{std_tag}": upper,
            f"bb_lower_{window}_{std_tag}": lower,
            f"bb_pct_b_{window}_{std_tag}": pct_b,
            f"bb_bandwidth_{window}_{std_tag}": bandwidth,
        },
        index=df.index,
    )


def donchian(
    bars: pd.DataFrame,
    *,
    windows: Sequence[int] = (10, 20, 55),
) -> pd.DataFrame:
    """Compute trailing Donchian channel high, low, midpoint, and position for ``windows``."""
    df = validate_bars_index(bars)
    _require_columns(df, ["high", "low", "close"])
    high = _to_float_series(df["high"])
    low = _to_float_series(df["low"])
    close = _to_float_series(df["close"])
    g_high = high.groupby(level="symbol", sort=False)
    g_low = low.groupby(level="symbol", sort=False)

    out: dict[str, pd.Series[float]] = {}
    for w in windows:
        if w <= 0:
            raise ValueError(f"Donchian window must be positive, got {w}")
        d_high = _to_float_series(
            g_high.transform(lambda s, win=w: s.rolling(win, min_periods=win).max())
        )
        d_low = _to_float_series(
            g_low.transform(lambda s, win=w: s.rolling(win, min_periods=win).min())
        )
        d_mid = _to_float_series(0.5 * (d_high + d_low))
        span = (d_high - d_low).replace(0.0, np.nan)
        out[f"donchian_high_{w}"] = d_high
        out[f"donchian_low_{w}"] = d_low
        out[f"donchian_mid_{w}"] = d_mid
        out[f"donchian_pos_{w}"] = _to_float_series((close - d_low) / span)
    return pd.DataFrame(out, index=df.index)


def ichimoku(
    bars: pd.DataFrame,
    *,
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
) -> pd.DataFrame:
    """Compute point-in-time Ichimoku Kinko Hyo components (no look-ahead).

    ``senkou_a`` and ``senkou_b`` are shifted forward by ``+displacement`` bars so the
    cloud evaluated at time ``t`` uses only information known at ``t - displacement``.
    ``chikou_ret`` compares ``close_t`` against ``close_{t - displacement}`` (no future shift).
    """
    df = validate_bars_index(bars)
    _require_columns(df, ["high", "low", "close"])
    high = _to_float_series(df["high"])
    low = _to_float_series(df["low"])
    close = _to_float_series(df["close"])

    g_high = high.groupby(level="symbol", sort=False)
    g_low = low.groupby(level="symbol", sort=False)
    g_close = close.groupby(level="symbol", sort=False)

    tenkan_s = _to_float_series(
        0.5
        * (
            g_high.transform(lambda s: s.rolling(tenkan, min_periods=tenkan).max())
            + g_low.transform(lambda s: s.rolling(tenkan, min_periods=tenkan).min())
        )
    )
    kijun_s = _to_float_series(
        0.5
        * (
            g_high.transform(lambda s: s.rolling(kijun, min_periods=kijun).max())
            + g_low.transform(lambda s: s.rolling(kijun, min_periods=kijun).min())
        )
    )
    raw_span_a = _to_float_series(0.5 * (tenkan_s + kijun_s))
    raw_span_b = _to_float_series(
        0.5
        * (
            g_high.transform(lambda s: s.rolling(senkou_b, min_periods=senkou_b).max())
            + g_low.transform(lambda s: s.rolling(senkou_b, min_periods=senkou_b).min())
        )
    )

    # Strictly positive shift -> cloud at t was projected from t - displacement
    span_a = _to_float_series(raw_span_a.groupby(level="symbol", sort=False).shift(displacement))
    span_b = _to_float_series(raw_span_b.groupby(level="symbol", sort=False).shift(displacement))
    chikou_ret = _to_float_series(close / g_close.shift(displacement) - 1.0)

    return pd.DataFrame(
        {
            f"ichimoku_tenkan_{tenkan}": tenkan_s,
            f"ichimoku_kijun_{kijun}": kijun_s,
            "ichimoku_senkou_a": span_a,
            "ichimoku_senkou_b": span_b,
            f"ichimoku_chikou_ret_{displacement}": chikou_ret,
        },
        index=df.index,
    )


def session_vwap(
    bars: pd.DataFrame,
    *,
    zscore_window: int = 30,
    timezone: str = NY_TIMEZONE,
) -> pd.DataFrame:
    """Compute intraday cumulative session VWAP and rolling price-VWAP gap z-score.

    Resets cumulatives at the start of each ``America/New_York`` trading session per symbol.
    """
    if zscore_window < 2:
        raise ValueError(f"zscore_window must be >= 2, got {zscore_window}")
    df = validate_bars_index(bars)
    _require_columns(df, ["high", "low", "close", "volume"])

    ts_idx = pd.DatetimeIndex(df.index.get_level_values("ts"))
    if ts_idx.tz is None:
        raise ValueError("ts index level must be timezone-aware UTC")
    session_dates = ts_idx.tz_convert(timezone).date

    if "vwap" in df.columns and df["vwap"].notna().all():
        bar_price = _to_float_series(df["vwap"])
    else:
        bar_price = _to_float_series((df["high"] + df["low"] + df["close"]) / 3.0)

    vol = _to_float_series(df["volume"]).clip(lower=0.0)
    pv = bar_price * vol
    symbols = df.index.get_level_values("symbol")

    cum_pv = pv.groupby([symbols, session_dates], sort=False).cumsum()
    cum_vol = vol.groupby([symbols, session_dates], sort=False).cumsum()
    vwap_s = _to_float_series(cum_pv / cum_vol.replace(0.0, np.nan))

    gap = _to_float_series(_to_float_series(df["close"]) - vwap_s)
    gap_std = _to_float_series(
        gap.groupby([symbols, session_dates], sort=False).transform(
            lambda s: s.rolling(zscore_window, min_periods=zscore_window).std(ddof=1)
        )
    )
    zscore = _to_float_series(gap / gap_std.replace(0.0, np.nan))

    return pd.DataFrame(
        {
            "session_vwap": vwap_s,
            f"vwap_zscore_{zscore_window}": zscore,
        },
        index=df.index,
    )


def volume_zscore(bars: pd.DataFrame, *, window: int = 20) -> pd.Series[float]:
    """Compute trailing rolling volume z-score over ``window`` bars."""
    if window < 2:
        raise ValueError(f"volume_zscore window must be >= 2, got {window}")
    df = validate_bars_index(bars)
    _require_columns(df, ["volume"])
    vol = _to_float_series(df["volume"])
    grouped = vol.groupby(level="symbol", sort=False)

    mean = grouped.transform(lambda s: s.rolling(window, min_periods=window).mean())
    std = grouped.transform(lambda s: s.rolling(window, min_periods=window).std(ddof=1))
    z = _to_float_series((vol - mean) / std.replace(0.0, np.nan))
    z.name = f"vol_zscore_{window}"
    return z


def dist_from_52w_high(
    bars: pd.DataFrame,
    *,
    window: int = 252,
    min_periods: int = 20,
    price_col: str = "close",
) -> pd.Series[float]:
    """Compute percentage distance from the trailing 52-week high: ``close / max_252 - 1``."""
    if window <= 0 or min_periods <= 0 or min_periods > window:
        raise ValueError(f"Invalid window/min_periods: {window}/{min_periods}")
    df = validate_bars_index(bars)
    _require_columns(df, [price_col])
    close = _to_float_series(df[price_col])
    rolling_max = close.groupby(level="symbol", sort=False).transform(
        lambda s: s.rolling(window, min_periods=min_periods).max()
    )
    dist = _to_float_series(close / rolling_max.replace(0.0, np.nan) - 1.0)
    dist.name = "dist_52w_high"
    return dist


def rolling_beta_to_benchmark(
    bars: pd.DataFrame,
    *,
    benchmark_symbol: str = "SPY",
    window: int = 60,
    price_col: str = "close",
) -> pd.Series[float]:
    """Compute trailing rolling OLS beta of each symbol's 1-day return vs ``benchmark_symbol``."""
    if window < 2:
        raise ValueError(f"Beta window must be >= 2, got {window}")
    df = validate_bars_index(bars)
    ret1 = returns(df, windows=(1,), price_col=price_col)["ret_1d"]

    bench_sym = benchmark_symbol.strip().upper()
    symbols_level = df.index.get_level_values("symbol")
    if bench_sym not in set(symbols_level):
        out = pd.Series(
            np.nan, index=df.index, dtype="float64", name=f"beta_{bench_sym.lower()}_{window}"
        )
        return out

    bench_ret: pd.Series[float] = ret1.xs(bench_sym, level="symbol")
    bench_var: pd.Series[float] = _to_float_series(
        bench_ret.rolling(window, min_periods=window).var(ddof=1)
    )

    parts: list[pd.Series[float]] = []
    for sym, grp in ret1.groupby(level="symbol", sort=False):
        sym_ret = grp.droplevel("symbol")
        aligned_bench = bench_ret.reindex(sym_ret.index)
        aligned_var = bench_var.reindex(sym_ret.index).replace(0.0, np.nan)
        cov = sym_ret.rolling(window, min_periods=window).cov(aligned_bench, ddof=1)
        beta_sym = _to_float_series(cov / aligned_var)
        beta_sym.index = pd.MultiIndex.from_arrays(
            [np.full(len(sym_ret), sym), sym_ret.index], names=["symbol", "ts"]
        )
        parts.append(beta_sym)

    combined = _to_float_series(pd.concat(parts).reindex(df.index))
    combined.name = f"beta_{bench_sym.lower()}_{window}"
    return combined


def relative_return_to_sector_etf(
    bars: pd.DataFrame,
    sector_etf_map: Mapping[str, str],
    *,
    window: int = 20,
    price_col: str = "close",
) -> pd.Series[float]:
    """Compute trailing ``window``-day return minus the symbol's mapped sector ETF return."""
    df = validate_bars_index(bars)
    ret_w = returns(df, windows=(window,), price_col=price_col)[f"ret_{window}d"]
    available_syms = set(df.index.get_level_values("symbol"))

    etf_ret_cache: dict[str, pd.Series[float]] = {}
    parts: list[pd.Series[float]] = []

    for sym, grp in ret_w.groupby(level="symbol", sort=False):
        sym_str = str(sym)
        etf_sym = sector_etf_map.get(sym_str)
        sym_ret = grp.droplevel("symbol")

        if etf_sym is None or etf_sym not in available_syms:
            rel = pd.Series(np.nan, index=sym_ret.index, dtype="float64")
        else:
            if etf_sym not in etf_ret_cache:
                etf_ret_cache[etf_sym] = ret_w.xs(etf_sym, level="symbol")
            rel = _to_float_series(sym_ret - etf_ret_cache[etf_sym].reindex(sym_ret.index))

        rel.index = pd.MultiIndex.from_arrays(
            [np.full(len(sym_ret), sym_str), sym_ret.index], names=["symbol", "ts"]
        )
        parts.append(rel)

    combined = _to_float_series(pd.concat(parts).reindex(df.index))
    combined.name = f"rel_ret_sector_{window}"
    return combined
