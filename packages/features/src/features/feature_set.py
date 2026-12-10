"""Versioned ~100-feature point-in-time feature matrix builder."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np
import pandas as pd

from features.indicators import (
    TRADING_DAYS_PER_YEAR,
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
    sma,
    validate_bars_index,
    volume_zscore,
)
from features.transforms import cs_rank, cs_sector_neutralise, cs_winsorise, cs_zscore

SUPPORTED_FEATURE_SET_VERSIONS = frozenset({1})


def _parkinson_volatility(bars: pd.DataFrame, *, window: int = 20) -> pd.Series[float]:
    ratio = bars["high"].astype("float64") / bars["low"].astype("float64").replace(0.0, np.nan)
    log_hl = pd.Series(np.log(ratio.to_numpy(dtype=np.float64)), index=bars.index, dtype="float64")
    sq = log_hl * log_hl
    factor = 1.0 / (4.0 * float(np.log(2.0)))
    mean_sq = sq.groupby(level="symbol", sort=False).transform(
        lambda s: s.rolling(window, min_periods=window).mean()
    )
    vol = pd.Series(
        np.sqrt((mean_sq.to_numpy(dtype=np.float64) * factor) * TRADING_DAYS_PER_YEAR),
        index=bars.index,
        dtype="float64",
        name=f"parkinson_vol_{window}",
    )
    return vol


def _obv_zscore(bars: pd.DataFrame, *, window: int = 20) -> pd.Series[float]:
    close = bars["close"].astype("float64")
    vol = bars["volume"].astype("float64")
    diff = close.groupby(level="symbol", sort=False).diff()
    direction = pd.Series(
        np.where(diff > 0.0, 1.0, np.where(diff < 0.0, -1.0, 0.0)),
        index=bars.index,
        dtype="float64",
    )
    obv = (direction * vol).groupby(level="symbol", sort=False).cumsum()
    g = obv.groupby(level="symbol", sort=False)
    mean = g.transform(lambda s: s.rolling(window, min_periods=window).mean())
    std = g.transform(lambda s: s.rolling(window, min_periods=window).std(ddof=1))
    out = ((obv - mean) / std.replace(0.0, np.nan)).astype("float64")
    out.name = f"obv_zscore_{window}"
    return out


def _build_v1(
    bars: pd.DataFrame,
    *,
    sector_map: Mapping[str, str] | None = None,
    sector_etf_map: Mapping[str, str] | None = None,
    benchmark_symbol: str = "SPY",
    membership_mask: pd.Series[bool] | None = None,
) -> pd.DataFrame:
    df = validate_bars_index(bars)
    close = df["close"].astype("float64")
    open_p = df["open"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    vol = df["volume"].astype("float64")

    g_close = close.groupby(level="symbol", sort=False)
    g_vol = vol.groupby(level="symbol", sort=False)

    # Core indicators
    rets_df = returns(df, windows=(1, 5, 20, 60, 120, 252))
    lrets_df = log_returns(df, windows=(1, 5, 20, 60, 120, 252))
    mom12_1 = momentum_12_1(df, lookback=252, skip=21)
    mom6_1 = momentum_12_1(df, lookback=126, skip=21).rename("mom_6_1")
    mom3_1 = momentum_12_1(df, lookback=63, skip=21).rename("mom_3_1")

    rvol_df = realised_volatility(df, windows=(10, 20, 60))
    atr14 = atr(df, period=14)
    atr20 = atr(df, period=20)
    sma_df = sma(df, windows=(10, 20, 50, 200))
    ema_df = ema(df, windows=(10, 20, 50, 200))
    adx_df = adx(df, period=14)
    rsi_df = rsi(df, periods=(2, 14))
    macd_df = macd(df, fast=12, slow=26, signal=9)
    bb_df = bollinger_bands(df, window=20, num_std=2.0)
    don_full = donchian(df, windows=(10, 20, 55))
    don_keep = don_full[
        [
            "donchian_high_10",
            "donchian_low_10",
            "donchian_pos_10",
            "donchian_high_20",
            "donchian_low_20",
            "donchian_pos_20",
            "donchian_high_55",
            "donchian_low_55",
            "donchian_pos_55",
        ]
    ]
    ichi_df = ichimoku(df, tenkan=9, kijun=26, senkou_b=52, displacement=26)
    vol_z20 = volume_zscore(df, window=20)
    d52_high = dist_from_52w_high(df, window=252, min_periods=20)
    beta60 = rolling_beta_to_benchmark(df, benchmark_symbol=benchmark_symbol, window=60)

    resolved_etf_map: Mapping[str, str] = sector_etf_map or {}
    rel_sec20 = relative_return_to_sector_etf(df, resolved_etf_map, window=20)
    rel_sec60 = relative_return_to_sector_etf(df, resolved_etf_map, window=60)

    # Benchmark relative return (20d)
    bench_sym = benchmark_symbol.strip().upper()
    bench_map = {str(s): bench_sym for s in set(df.index.get_level_values("symbol"))}
    rel_spy20 = relative_return_to_sector_etf(df, bench_map, window=20).rename("rel_ret_spy_20")

    # Price action, rolling moments, normalized ratios, and liquidity
    prev_close = g_close.shift(1)
    safe_close = close.replace(0.0, np.nan)
    safe_open = open_p.replace(0.0, np.nan)
    safe_prev = prev_close.replace(0.0, np.nan)
    bar_range = (high - low).replace(0.0, np.nan)

    ret1 = rets_df["ret_1d"]
    g_ret1 = ret1.groupby(level="symbol", sort=False)

    dollar_vol = (close * vol).clip(lower=0.0)
    g_dvol = dollar_vol.groupby(level="symbol", sort=False)
    adv20 = g_dvol.transform(lambda s: s.rolling(20, min_periods=20).mean())
    adv60 = g_dvol.transform(lambda s: s.rolling(60, min_periods=60).mean())

    amihud_daily = ret1.abs() / dollar_vol.replace(0.0, np.nan)
    amihud20 = (
        amihud_daily.groupby(level="symbol", sort=False).transform(
            lambda s: s.rolling(20, min_periods=20).mean()
        )
        * 1e9
    )

    vol_mean5 = g_vol.transform(lambda s: s.rolling(5, min_periods=5).mean())
    vol_mean20 = g_vol.transform(lambda s: s.rolling(20, min_periods=20).mean())

    rolling_min_252 = g_close.transform(lambda s: s.rolling(252, min_periods=20).min())

    derived = pd.DataFrame(
        {
            "overnight_gap": (open_p / safe_prev - 1.0).astype("float64"),
            "intraday_ret": (close / safe_open - 1.0).astype("float64"),
            "hl_range_pct": ((high - low) / safe_close).astype("float64"),
            "close_loc_in_bar": ((close - low) / bar_range).astype("float64"),
            "dist_52w_low": (close / rolling_min_252.replace(0.0, np.nan) - 1.0).astype("float64"),
            "ret_skew_20": g_ret1.transform(lambda s: s.rolling(20, min_periods=20).skew()).astype(
                "float64"
            ),
            "ret_skew_60": g_ret1.transform(lambda s: s.rolling(60, min_periods=60).skew()).astype(
                "float64"
            ),
            "ret_kurt_60": g_ret1.transform(lambda s: s.rolling(60, min_periods=60).kurt()).astype(
                "float64"
            ),
            "up_days_frac_20": (ret1 > 0.0)
            .astype("float64")
            .groupby(level="symbol", sort=False)
            .transform(lambda s: s.rolling(20, min_periods=20).mean())
            .astype("float64"),
            "up_days_frac_60": (ret1 > 0.0)
            .astype("float64")
            .groupby(level="symbol", sort=False)
            .transform(lambda s: s.rolling(60, min_periods=60).mean())
            .astype("float64"),
            "rvol_ratio_20_60": (
                rvol_df["rvol_20"] / rvol_df["rvol_60"].replace(0.0, np.nan)
            ).astype("float64"),
            "parkinson_vol_20": _parkinson_volatility(df, window=20),
            "atr_pct_14": (atr14 / safe_close).astype("float64"),
            "atr_pct_20": (atr20 / safe_close).astype("float64"),
            "close_vs_sma_10": (close / sma_df["sma_10"].replace(0.0, np.nan) - 1.0).astype(
                "float64"
            ),
            "close_vs_sma_20": (close / sma_df["sma_20"].replace(0.0, np.nan) - 1.0).astype(
                "float64"
            ),
            "close_vs_sma_50": (close / sma_df["sma_50"].replace(0.0, np.nan) - 1.0).astype(
                "float64"
            ),
            "close_vs_sma_200": (close / sma_df["sma_200"].replace(0.0, np.nan) - 1.0).astype(
                "float64"
            ),
            "sma_50_vs_200": (
                sma_df["sma_50"] / sma_df["sma_200"].replace(0.0, np.nan) - 1.0
            ).astype("float64"),
            "ema_10_vs_50": (ema_df["ema_10"] / ema_df["ema_50"].replace(0.0, np.nan) - 1.0).astype(
                "float64"
            ),
            "vol_ratio_5_20": (vol_mean5 / vol_mean20.replace(0.0, np.nan)).astype("float64"),
            "log_adv_20": pd.Series(
                np.log1p(adv20.to_numpy(dtype=np.float64)), index=df.index, dtype="float64"
            ),
            "log_adv_60": pd.Series(
                np.log1p(adv60.to_numpy(dtype=np.float64)), index=df.index, dtype="float64"
            ),
            "amihud_20": amihud20.astype("float64"),
            "obv_zscore_20": _obv_zscore(df, window=20),
        },
        index=df.index,
    )

    # Cross-sectional transforms (per-timestamp -> no look-ahead;
    #    masked to active universe members at ``t`` when ``membership_mask`` is supplied)
    resolved_sector_map: Mapping[str, str] = sector_map or {}
    mm = membership_mask
    cs_block = pd.DataFrame(
        {
            "ret_5d_cs_rank": cs_rank(rets_df["ret_5d"], membership_mask=mm),
            "ret_20d_cs_rank": cs_rank(rets_df["ret_20d"], membership_mask=mm),
            "ret_60d_cs_rank": cs_rank(rets_df["ret_60d"], membership_mask=mm),
            "mom_12_1_cs_rank": cs_rank(mom12_1, membership_mask=mm),
            "rvol_20_cs_rank": cs_rank(rvol_df["rvol_20"], membership_mask=mm),
            "rsi_14_cs_rank": cs_rank(rsi_df["rsi_14"], membership_mask=mm),
            "vol_zscore_20_cs_rank": cs_rank(vol_z20, membership_mask=mm),
            "dist_52w_high_cs_rank": cs_rank(d52_high, membership_mask=mm),
            "beta_spy_60_cs_rank": cs_rank(beta60, membership_mask=mm),
            "rel_ret_sector_20_cs_rank": cs_rank(rel_sec20, membership_mask=mm),
            "ret_20d_cs_z": cs_zscore(
                cs_winsorise(rets_df["ret_20d"], membership_mask=mm), membership_mask=mm
            ),
            "mom_12_1_cs_z": cs_zscore(
                cs_winsorise(mom12_1, membership_mask=mm), membership_mask=mm
            ),
            "rvol_20_cs_z": cs_zscore(
                cs_winsorise(rvol_df["rvol_20"], membership_mask=mm), membership_mask=mm
            ),
            "ret_20d_sec_neut": cs_sector_neutralise(
                rets_df["ret_20d"], resolved_sector_map, membership_mask=mm
            ),
            "mom_12_1_sec_neut": cs_sector_neutralise(
                mom12_1, resolved_sector_map, membership_mask=mm
            ),
            "rvol_20_sec_neut": cs_sector_neutralise(
                rvol_df["rvol_20"], resolved_sector_map, membership_mask=mm
            ),
        },
        index=df.index,
    )

    full = pd.concat(
        [
            rets_df,
            lrets_df,
            mom12_1,
            mom6_1,
            mom3_1,
            rvol_df,
            atr14,
            atr20,
            sma_df,
            ema_df,
            adx_df,
            rsi_df,
            macd_df,
            bb_df,
            don_keep,
            ichi_df,
            vol_z20,
            d52_high,
            beta60,
            rel_spy20,
            rel_sec20,
            rel_sec60,
            derived,
            cs_block,
        ],
        axis=1,
    )

    # Guarantee deterministic float64 dtype and sorted index + column order
    full = full.sort_index().reindex(sorted(full.columns), axis=1).astype("float64")
    return full


def build_feature_set(
    bars: pd.DataFrame,
    version: int = 1,
    *,
    sector_map: Mapping[str, str] | None = None,
    sector_etf_map: Mapping[str, str] | None = None,
    benchmark_symbol: str = "SPY",
    membership_mask: pd.Series[bool] | None = None,
) -> pd.DataFrame:
    """Build the full versioned point-in-time feature matrix (~102 features for v1).

    Args:
        bars: OHLCV DataFrame indexed by MultiIndex ``(symbol, ts)``.
        version: Feature set schema version (currently ``1``).
        sector_map: Optional ``{symbol: sector_name}`` mapping for sector neutralisation.
        sector_etf_map: Optional ``{symbol: sector_etf_symbol}`` mapping for relative returns.
        benchmark_symbol: Benchmark ticker for rolling beta & relative return (default ``SPY``).
        membership_mask: Optional boolean Series indexed by ``(symbol, ts)`` restricting
            cross-sectional transforms (rank, z-score, winsorise, sector neutralise) to
            active universe members at each timestamp ``ts``.

    Returns:
        DataFrame indexed by ``(symbol, ts)`` with deterministic sorted float64 columns.
    """
    # TODO: v2 with point-in-time SEC XBRL fundamentals (never got to this)
    if version == 1:
        return _build_v1(
            bars,
            sector_map=sector_map,
            sector_etf_map=sector_etf_map,
            benchmark_symbol=benchmark_symbol,
            membership_mask=membership_mask,
        )
    raise ValueError(
        f"Unsupported feature set version: {version} "
        f"(supported: {sorted(SUPPORTED_FEATURE_SET_VERSIONS)})"
    )


def feature_frame_hash(feats: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint of a feature matrix."""
    ordered = feats.sort_index().reindex(sorted(feats.columns), axis=1)
    hasher = hashlib.sha256()
    hasher.update("|".join(str(c) for c in ordered.columns).encode("utf-8"))
    for sym, ts in ordered.index:
        hasher.update(f"{sym}|{pd.Timestamp(ts).value}\n".encode())
    arr = np.ascontiguousarray(ordered.to_numpy(dtype=np.float64))
    # Canonicalize NaN bit patterns and -0.0 -> +0.0 before hashing
    canonical = np.where(np.isnan(arr), np.nan, np.where(arr == 0.0, 0.0, arr))
    hasher.update(canonical.tobytes())
    return hasher.hexdigest()
