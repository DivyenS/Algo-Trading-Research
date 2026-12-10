"""Equal-risk portfolio combiner with optional regime weights.

Point-in-time: strategy allocations at timestamp ``t`` depend only on strategy
returns and regime multipliers observed at or before ``t``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR: int = 252


@dataclass(frozen=True, slots=True)
class CombinedPortfolio:
    """Output of ``combine_strategies``."""

    target_weights: pd.DataFrame  # wide (ts x symbol) signed combined target weights
    strategy_allocations: pd.DataFrame  # wide (ts x strategy) non-negative weights summing to 1
    strategy_ann_vols: pd.DataFrame  # wide (ts x strategy) trailing annualised volatility


def _normalize_regime_multipliers(
    regime_weights: pd.DataFrame | Mapping[str, float] | None,
    timestamps: pd.DatetimeIndex,
    strategy_names: list[str],
) -> pd.DataFrame:
    if regime_weights is None:
        return pd.DataFrame(1.0, index=timestamps, columns=strategy_names, dtype="float64")

    if isinstance(regime_weights, Mapping):
        data = {name: max(0.0, float(regime_weights.get(name, 1.0))) for name in strategy_names}
        return pd.DataFrame(data, index=timestamps, columns=strategy_names, dtype="float64")

    df = regime_weights.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    aligned = df.reindex(index=timestamps, columns=strategy_names).astype("float64")
    return aligned.fillna(1.0).clip(lower=0.0)


def _to_utc_timestamp(val: pd.Timestamp | datetime | date) -> pd.Timestamp:
    if isinstance(val, pd.Timestamp):
        return val.tz_convert("UTC") if val.tzinfo is not None else val.tz_localize("UTC")
    if isinstance(val, datetime):
        ts = pd.Timestamp(val)
        return ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
    return pd.Timestamp(val, tz="UTC")


def compute_inverse_vol_allocations(
    strategy_returns: Mapping[str, pd.Series],
    *,
    timestamps: pd.DatetimeIndex | None = None,
    vol_window: int = 60,
    min_periods: int = 20,
    vol_floor_ann: float = 0.0,
    max_strategy_weight: float | None = None,
    regime_weights: pd.DataFrame | Mapping[str, float] | None = None,
    first_active_dates: Mapping[str, pd.Timestamp | datetime | date] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute causal inverse-volatility strategy allocations.

    For each strategy ``k`` at timestamp ``t``:
    - Strategies whose OOS stream has not started yet (no finite return at or before ``t``, or
      ``t < first_active_dates[k]``) receive ``0.0`` allocation (no back-filling).
    - Trailing annualised volatility ``sigma_{t,k} = std(r_{k, t-w+1..t}, ddof=1) * sqrt(252)``.
    - Raw score ``u_{t,k} = regime_mult_{t,k} / max(sigma_{t,k}, vol_floor_ann)`` for active
      strategies only.
    - Normalized allocation ``alpha_{t,k} = u_{t,k} / sum_j u_{t,j}`` across active strategies
      (falling back to equal weights across active strategies during warm-up).

    Returns ``(allocations_df, ann_vols_df)``, both indexed by UTC ``ts`` with sorted
    strategy columns.
    """
    if not strategy_returns:
        raise ValueError("strategy_returns must contain at least one strategy")
    if vol_window < 2:
        raise ValueError(f"vol_window must be >= 2, got {vol_window!r}")
    if min_periods < 2 or min_periods > vol_window:
        raise ValueError(f"min_periods must be in [2, vol_window], got {min_periods!r}")
    if vol_floor_ann < 0.0 or not math.isfinite(vol_floor_ann):
        raise ValueError(f"vol_floor_ann must be finite and >= 0, got {vol_floor_ann!r}")
    if max_strategy_weight is not None and (
        max_strategy_weight <= 0.0 or max_strategy_weight > 1.0
    ):
        raise ValueError(f"max_strategy_weight must be in (0, 1], got {max_strategy_weight!r}")

    names = sorted(strategy_returns.keys())
    series_list: list[pd.Series] = []
    for name in names:
        s = strategy_returns[name].copy()
        s.index = pd.to_datetime(s.index, utc=True)
        series_list.append(s.astype("float64").rename(name))

    ret_df = pd.concat(series_list, axis=1).sort_index()
    if timestamps is not None:
        idx = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).sort_values()
        ret_df = ret_df.reindex(idx)
    else:
        idx = pd.DatetimeIndex(ret_df.index)

    # Mask any returns strictly before an explicit first_active_date (never back-fill)
    start_ts_map: dict[str, pd.Timestamp] = {}
    if first_active_dates:
        for name in names:
            if name in first_active_dates and first_active_dates[name] is not None:
                start_ts = _to_utc_timestamp(first_active_dates[name])
                start_ts_map[name] = start_ts
                ret_df.loc[ret_df.index < start_ts, name] = np.nan

    # Causal activation mask: True iff strategy has observed >= 1 finite return at <= t
    ret_finite = np.isfinite(ret_df.to_numpy(dtype="float64"))
    started_arr = np.maximum.accumulate(ret_finite, axis=0) if len(idx) > 0 else ret_finite
    for col_idx, name in enumerate(names):
        if name in start_ts_map:
            started_arr[:, col_idx] &= np.asarray(idx >= start_ts_map[name], dtype=bool)

    ann_factor = math.sqrt(float(TRADING_DAYS_PER_YEAR))
    ann_vols = ret_df.rolling(vol_window, min_periods=min_periods).std(ddof=1) * ann_factor
    regime_df = _normalize_regime_multipliers(regime_weights, idx, names)

    vols_arr = ann_vols.to_numpy(dtype="float64")
    reg_arr = regime_df.to_numpy(dtype="float64")
    n_bars, n_strats = vols_arr.shape
    alloc_arr = np.zeros((n_bars, n_strats), dtype="float64")

    eps = 1e-8
    for t in range(n_bars):
        active = started_arr[t]
        n_active = int(np.sum(active))
        if n_active == 0:
            # No strategy has started yet -> 100% cash
            continue

        v = vols_arr[t]
        m = reg_arr[t]

        # Active strategies with finite, non-trivial trailing vol
        has_vol = active & np.isfinite(v) & (v > eps)
        if np.any(has_vol):
            eff_vol = np.where(has_vol, np.maximum(v, vol_floor_ann), np.nan)
            # Active strategies still warming up get median active vol; inactive strategies get 0
            med_vol = float(np.nanmedian(eff_vol))
            eff_vol_filled = np.where(
                np.isfinite(eff_vol), eff_vol, max(med_vol, vol_floor_ann, eps)
            )
            raw = np.where(active & (m > 0.0), m / eff_vol_filled, 0.0)
        else:
            # Cold start before min_periods across active strategies
            raw = np.where(active & (m > 0.0), m, 0.0)

        total = float(np.sum(raw))
        w = raw / total if total > 0.0 else np.where(active, 1.0 / float(n_active), 0.0)

        # Optional per-strategy cap applied across active strategies when feasible
        if max_strategy_weight is not None and max_strategy_weight * n_active >= 1.0 - 1e-12:
            w = _cap_and_renormalize(w, max_strategy_weight)

        alloc_arr[t] = w

    alloc_df = pd.DataFrame(alloc_arr, index=idx, columns=names, dtype="float64")
    return alloc_df, ann_vols.astype("float64")


def _cap_and_renormalize(weights: np.ndarray, cap: float) -> np.ndarray:
    w = weights.astype("float64", copy=True)
    for _ in range(len(w) + 1):
        over = w > cap + 1e-12
        if not np.any(over):
            break
        excess = float(np.sum(w[over] - cap))
        w[over] = cap
        under = (~over) & (w > 0.0) & (w < cap - 1e-12)
        if not np.any(under):
            break
        under_sum = float(np.sum(w[under]))
        if under_sum <= 0.0:
            break
        w[under] += excess * (w[under] / under_sum)
    total = float(np.sum(w))
    return w / total if total > 0.0 else w


# TODO: try a vol-target overlay on top of the combined book
def combine_strategies(
    strategy_weights: Mapping[str, pd.DataFrame],
    strategy_returns: Mapping[str, pd.Series],
    *,
    vol_window: int = 60,
    min_periods: int = 20,
    vol_floor_ann: float = 0.02,
    max_strategy_weight: float | None = None,
    regime_weights: pd.DataFrame | Mapping[str, float] | None = None,
    first_active_dates: Mapping[str, pd.Timestamp | datetime | date] | None = None,
) -> CombinedPortfolio:
    """Combine multiple strategies' target weights via equal-risk (inverse-vol) allocation.

    Args:
        strategy_weights: Mapping ``{strategy_name: wide (ts x symbol) target_weights}``.
        strategy_returns: Mapping ``{strategy_name: daily return Series}``.
        vol_window: Trailing volatility lookback in trading days (default 60).
        min_periods: Minimum observations before inverse-vol activates (default 20).
        vol_floor_ann: Minimum annualised volatility floor to avoid extreme weights on
            near-flat strategies (default 0.02 = 2% ann vol; pass 0.0 for pure 1/sigma).
        max_strategy_weight: Optional upper cap per strategy in ``(0, 1]``.
        regime_weights: Optional static dict or ``(ts x strategy)`` DataFrame of regime
            multipliers (used by HMM regime model).
        first_active_dates: Optional mapping ``{strategy_name: first_oos_ts}``. Strategies
            strictly before their first OOS date receive ``0.0`` allocation and zero weights
            (no back-filling).
    """
    names = sorted(set(strategy_weights.keys()) & set(strategy_returns.keys()))
    if not names:
        raise ValueError("strategy_weights and strategy_returns must share at least one strategy")

    # Build union of all UTC timestamps and uppercase symbols
    all_ts_parts: list[pd.DatetimeIndex] = []
    all_syms: set[str] = set()
    norm_weights: dict[str, pd.DataFrame] = {}

    for name in names:
        df = strategy_weights[name].copy()
        df.index = pd.to_datetime(df.index, utc=True)
        df.columns = [str(c).strip().upper() for c in df.columns]
        if first_active_dates and first_active_dates.get(name) is not None:
            start_ts = _to_utc_timestamp(first_active_dates[name])
            df.loc[df.index < start_ts] = 0.0
        norm_weights[name] = df
        all_ts_parts.append(pd.DatetimeIndex(df.index))
        all_syms.update(df.columns.tolist())

    timestamps = all_ts_parts[0]
    for part in all_ts_parts[1:]:
        timestamps = timestamps.union(part)
    timestamps = pd.DatetimeIndex(timestamps).sort_values()
    symbols = sorted(all_syms)

    alloc_df, ann_vols = compute_inverse_vol_allocations(
        {name: strategy_returns[name] for name in names},
        timestamps=timestamps,
        vol_window=vol_window,
        min_periods=min_periods,
        vol_floor_ann=vol_floor_ann,
        max_strategy_weight=max_strategy_weight,
        regime_weights=regime_weights,
        first_active_dates=first_active_dates,
    )

    combined = np.zeros((len(timestamps), len(symbols)), dtype="float64")
    for name in names:
        w_mat = (
            norm_weights[name]
            .reindex(index=timestamps, columns=symbols)
            .fillna(0.0)
            .to_numpy(dtype="float64")
        )
        alloc_col = alloc_df[name].to_numpy(dtype="float64")[:, np.newaxis]
        combined += alloc_col * w_mat

    combined_df = pd.DataFrame(combined, index=timestamps, columns=symbols, dtype="float64")
    return CombinedPortfolio(
        target_weights=combined_df,
        strategy_allocations=alloc_df,
        strategy_ann_vols=ann_vols,
    )
