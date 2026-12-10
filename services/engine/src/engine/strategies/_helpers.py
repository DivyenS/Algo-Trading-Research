"""Shared helpers for rule-based strategies (config loading, calendar, wide pivots)."""

from __future__ import annotations

import calendar as py_calendar
from collections.abc import Callable
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common.calendar import trading_days
from common.config import load_yaml_config
from common.time_utils import to_ny
from engine.strategies.base import REQUIRED_SIGNAL_COLUMNS, validate_signals_frame


def load_strategy_config(strategy_name: str, *, config_dir: Path | None = None) -> dict[str, Any]:
    """Load parameters for ``strategy_name`` from ``config/strategies.yaml``."""
    cfg = load_yaml_config("strategies.yaml", config_dir=config_dir)
    section = cfg.get(strategy_name)
    if not isinstance(section, dict):
        return {}
    return dict(section)


def load_etf_symbols(*, config_dir: Path | None = None) -> frozenset[str]:
    """Return uppercase ETF tickers configured in ``config/universe.yaml``."""
    cfg = load_yaml_config("universe.yaml", config_dir=config_dir)
    return frozenset(str(s).strip().upper() for s in cfg.get("etfs", []) if s)


def load_pair_candidates(*, config_dir: Path | None = None) -> list[tuple[str, str]]:
    """Return configured ``(sym_a, sym_b)`` pair candidates from ``config/universe.yaml``."""
    cfg = load_yaml_config("universe.yaml", config_dir=config_dir)
    pairs: list[tuple[str, str]] = []
    for item in cfg.get("pair_candidates", []):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            pairs.append((str(item[0]).strip().upper(), str(item[1]).strip().upper()))
    return pairs


def load_sector_stock_groups(*, config_dir: Path | None = None) -> dict[str, list[str]]:
    """Return ``{sector: [SYM, ...]}`` mapping from ``config/universe.yaml``."""
    cfg = load_yaml_config("universe.yaml", config_dir=config_dir)
    out: dict[str, list[str]] = {}
    for sector, syms in cfg.get("sectors", {}).items():
        out[str(sector)] = [str(s).strip().upper() for s in syms if s]
    return out


@lru_cache(maxsize=512)
def last_trading_day_of_month(year: int, month: int) -> date | None:
    """Return the final XNYS trading date for ``(year, month)`` (calendar-based)."""
    last_cal_day = py_calendar.monthrange(year, month)[1]
    sessions = trading_days(date(year, month, 1), date(year, month, last_cal_day))
    return sessions[-1] if sessions else None


def is_month_end_trading_day(ts: pd.Timestamp) -> bool:
    """Return True iff ``ts`` falls on the last XNYS trading day of its New York month."""
    ny_d = to_ny(pd.Timestamp(ts).to_pydatetime()).date()
    return ny_d == last_trading_day_of_month(ny_d.year, ny_d.month)


def normalize_bars_multiindex(bars: pd.DataFrame) -> pd.DataFrame:
    """Ensure ``bars`` is sorted and indexed by ``(symbol, ts)`` with uppercase symbols & UTC ts."""
    if bars.empty:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"])
        return pd.DataFrame(columns=list(bars.columns), index=empty_idx)

    if isinstance(bars.index, pd.MultiIndex) and {"symbol", "ts"}.issubset(bars.index.names):
        df = bars.reset_index()
    elif {"symbol", "ts"}.issubset(bars.columns):
        df = bars.copy()
    else:
        raise ValueError("bars must have (symbol, ts) MultiIndex or symbol/ts columns")

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.set_index(["symbol", "ts"]).sort_index()


def pivot_bars_ohlc(
    bars: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return wide ``(ts x symbol)`` float64 ``(open, high, low, close)`` DataFrames."""
    norm = normalize_bars_multiindex(bars)
    if norm.empty:
        empty = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
        return empty, empty, empty, empty

    reset = norm.reset_index()
    symbols = sorted(reset["symbol"].unique().tolist())
    open_w = (
        reset.pivot(index="ts", columns="symbol", values="open")
        .sort_index()
        .reindex(columns=symbols)
        .astype("float64")
    )
    high_w = (
        reset.pivot(index="ts", columns="symbol", values="high")
        .sort_index()
        .reindex(columns=symbols)
        .astype("float64")
    )
    low_w = (
        reset.pivot(index="ts", columns="symbol", values="low")
        .sort_index()
        .reindex(columns=symbols)
        .astype("float64")
    )
    close_w = (
        reset.pivot(index="ts", columns="symbol", values="close")
        .sort_index()
        .reindex(columns=symbols)
        .astype("float64")
    )
    return open_w, high_w, low_w, close_w


def extract_feature_wide(
    bars_norm: pd.DataFrame,
    feats: pd.DataFrame,
    col: str,
    timestamps: pd.DatetimeIndex,
    symbols: list[str],
    *,
    fallback: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> pd.DataFrame:
    """Extract feature ``col`` as wide ``(ts x symbol)`` float64, using ``fallback`` if absent."""
    series: pd.Series | None = None
    if not feats.empty and col in feats.columns:
        s = feats[col]
        if isinstance(s.index, pd.MultiIndex) and {"symbol", "ts"}.issubset(s.index.names):
            tmp = s.reset_index()
            tmp["symbol"] = tmp["symbol"].astype(str).str.strip().str.upper()
            tmp["ts"] = pd.to_datetime(tmp["ts"], utc=True)
            wide = tmp.pivot(index="ts", columns="symbol", values=col)
            return wide.reindex(index=timestamps, columns=symbols).astype("float64")
        series = s

    if series is None:
        if fallback is None:
            raise KeyError(f"Required feature {col!r} missing from feats and no fallback supplied")
        series = fallback(bars_norm)

    wide = series.unstack("symbol")
    wide.index = pd.to_datetime(wide.index, utc=True)
    wide.columns = [str(c).strip().upper() for c in wide.columns]
    return wide.reindex(index=timestamps, columns=symbols).astype("float64")


def wide_to_signals(side_w: pd.DataFrame, strength_w: pd.DataFrame) -> pd.DataFrame:
    """Convert wide ``(ts x symbol)`` side & strength frames into canonical signals DataFrame."""
    if side_w.empty:
        return validate_signals_frame(pd.DataFrame(columns=list(REQUIRED_SIGNAL_COLUMNS)))

    timestamps = side_w.index
    symbols = list(side_w.columns)
    aligned_strength = strength_w.reindex(index=timestamps, columns=symbols).fillna(0.0)

    n_ts = len(timestamps)
    n_syms = len(symbols)
    side_flat = side_w.to_numpy(dtype="int8").ravel()
    str_flat = aligned_strength.to_numpy(dtype="float64").ravel()

    combined = pd.DataFrame(
        {
            "symbol": np.tile(np.asarray(symbols, dtype=object), n_ts),
            "ts": np.repeat(timestamps.to_numpy(), n_syms),
            "side": side_flat,
            "strength": np.where(side_flat == 0, 0.0, np.abs(str_flat)),
        }
    )
    return validate_signals_frame(combined)
