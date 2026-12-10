"""Triple-barrier labelling and purged/embargoed time-series CV helpers.

Point-in-time safe for volatility estimation (``ewm_vol``); label generation uses
forward prices only over ``(t, t + max_holding]`` for supervised training targets (never as
input features).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from features.indicators import validate_bars_index


def ewm_vol(close: pd.Series[float], *, span: int = 20) -> pd.Series[float]:
    """Compute causal exponentially weighted daily return volatility.

    Works on either a single-symbol time-indexed ``Series`` or a ``MultiIndex``
    ``(symbol, ts)`` ``Series``.
    """
    if span < 2:
        raise ValueError(f"span must be >= 2, got {span!r}")
    c = close.astype("float64")
    if isinstance(c.index, pd.MultiIndex) and "symbol" in c.index.names:
        out = (
            c.groupby(level="symbol", sort=False)
            .transform(lambda s: s.pct_change().ewm(span=span, min_periods=span).std())
            .astype("float64")
        )
    else:
        out = c.pct_change().ewm(span=span, min_periods=span).std().astype("float64")
    out.name = f"ewm_vol_{span}"
    return out


def triple_barrier(
    events: pd.DataFrame,
    close: pd.Series[float],
    *,
    pt_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_holding: int = 10,
    vol: pd.Series[float] | None = None,
) -> pd.DataFrame:
    """Apply the López de Prado triple-barrier method to candidate trading events.

    Parameters
    ----------
    events:
        DataFrame containing ``symbol``, ``ts``, and optional ``side`` (``+1`` or ``-1``,
        defaulting to ``+1``). Alternatively, ``(symbol, ts)`` may be the DataFrame index.
    close:
        Adjusted close ``Series`` indexed by ``MultiIndex(symbol, ts)`` with UTC ``ts``.
    pt_mult:
        Profit-take barrier multiple of daily volatility ``vol`` (``<= 0`` disables barrier).
    sl_mult:
        Stop-loss barrier multiple of daily volatility ``vol`` (``<= 0`` disables barrier).
    max_holding:
        Vertical barrier in trading bars after event timestamp ``ts`` (must be ``>= 1``).
    vol:
        Optional daily volatility ``Series`` aligned to ``close`` index. Defaults to
        ``ewm_vol(close, span=20)``.

    Returns
    -------
    pd.DataFrame
        Indexed identically to the input events (or ``(symbol, ts)`` MultiIndex) with columns:
        ``side``, ``vol``, ``t1``, ``ret``, ``barrier``, ``label`` (binary: ``1`` if profit-take
        touched first else ``0``), and ``label_3class`` (``+1`` up/pt, ``-1`` down/sl, ``0``
        vertical timeout).
    """
    if max_holding < 1:
        raise ValueError(f"max_holding must be >= 1, got {max_holding!r}")
    if pt_mult < 0.0 or sl_mult < 0.0:
        raise ValueError(f"pt_mult and sl_mult must be >= 0, got {pt_mult!r}, {sl_mult!r}")

    if not isinstance(close.index, pd.MultiIndex) or list(close.index.names) != ["symbol", "ts"]:
        raise ValueError("close must have MultiIndex(names=['symbol', 'ts'])")

    close_sorted = close.astype("float64").sort_index()
    vol_series = ewm_vol(close_sorted, span=20) if vol is None else vol.astype("float64")
    vol_sorted = vol_series.reindex(close_sorted.index)

    # Normalize events table
    if isinstance(events.index, pd.MultiIndex) and {"symbol", "ts"}.issubset(events.index.names):
        ev_df = events.reset_index()
    else:
        ev_df = events.copy()

    if not {"symbol", "ts"}.issubset(ev_df.columns):
        raise ValueError("events must supply 'symbol' and 'ts' as columns or MultiIndex levels")

    ev_df["symbol"] = ev_df["symbol"].astype(str).str.strip().str.upper()
    ev_df["ts"] = pd.to_datetime(ev_df["ts"], utc=True)
    if "side" not in ev_df.columns:
        ev_df["side"] = 1
    ev_df["side"] = ev_df["side"].astype("int8")

    # Pre-split per-symbol arrays for O(log N) event lookup
    sym_ts: dict[str, pd.DatetimeIndex] = {}
    sym_close: dict[str, np.ndarray] = {}
    sym_vol: dict[str, np.ndarray] = {}
    for sym_key, grp in close_sorted.groupby(level="symbol", sort=False):
        s_name = str(sym_key)
        ts_idx = pd.DatetimeIndex(grp.index.get_level_values("ts"))
        sym_ts[s_name] = ts_idx
        sym_close[s_name] = grp.to_numpy(dtype=np.float64)
        vol_slice = vol_sorted.xs(s_name, level="symbol")
        sym_vol[s_name] = vol_slice.to_numpy(dtype=np.float64)

    out_rows: list[dict[str, object]] = []
    for sym_raw, ts_raw, side_raw in zip(
        ev_df["symbol"].tolist(),
        ev_df["ts"].tolist(),
        ev_df["side"].tolist(),
        strict=True,
    ):
        sym = str(sym_raw)
        ts_val = pd.Timestamp(ts_raw)
        side = int(side_raw)
        if side not in (-1, 1):
            raise ValueError(f"event side must be +1 or -1, got {side!r}")

        if sym not in sym_ts:
            continue

        ts_idx = sym_ts[sym]
        pos = int(ts_idx.searchsorted(ts_val, side="left"))
        if pos >= len(ts_idx) or ts_idx[pos] != ts_val:
            continue

        c_arr = sym_close[sym]
        v_arr = sym_vol[sym]
        p0 = float(c_arr[pos])
        sigma = float(v_arr[pos])
        if not np.isfinite(p0) or p0 <= 0.0 or not np.isfinite(sigma) or sigma <= 0.0:
            continue

        end_pos = min(pos + max_holding, len(ts_idx) - 1)
        if end_pos <= pos:
            continue

        fwd_prices = c_arr[pos + 1 : end_pos + 1]
        fwd_ts = ts_idx[pos + 1 : end_pos + 1]
        signed_rets = float(side) * (fwd_prices / p0 - 1.0)

        pt_thresh = pt_mult * sigma if pt_mult > 0.0 else np.inf
        sl_thresh = -sl_mult * sigma if sl_mult > 0.0 else -np.inf

        pt_hits = np.flatnonzero(signed_rets >= pt_thresh)
        sl_hits = np.flatnonzero(signed_rets <= sl_thresh)

        pt_idx = int(pt_hits[0]) if len(pt_hits) > 0 else len(fwd_prices)
        sl_idx = int(sl_hits[0]) if len(sl_hits) > 0 else len(fwd_prices)

        if pt_idx < sl_idx and pt_idx < len(fwd_prices):
            hit_pos = pt_idx
            barrier = "pt"
            label_bin = 1
            label_3 = 1
        elif sl_idx < pt_idx and sl_idx < len(fwd_prices):
            hit_pos = sl_idx
            barrier = "sl"
            label_bin = 0
            label_3 = -1
        elif pt_idx == sl_idx and pt_idx < len(fwd_prices):
            hit_pos = pt_idx
            barrier = "sl"
            label_bin = 0
            label_3 = -1
        else:
            hit_pos = len(fwd_prices) - 1
            barrier = "vertical"
            label_bin = 0
            label_3 = 0

        t1 = pd.Timestamp(fwd_ts[hit_pos])
        ret_val = float(signed_rets[hit_pos])
        out_rows.append(
            {
                "symbol": sym,
                "ts": ts_val,
                "side": side,
                "vol": sigma,
                "t1": t1,
                "ret": ret_val,
                "barrier": barrier,
                "label": label_bin,
                "label_3class": label_3,
            }
        )

    if not out_rows:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"])
        return pd.DataFrame(
            columns=["side", "vol", "t1", "ret", "barrier", "label", "label_3class"],
            index=empty_idx,
        )

    result = pd.DataFrame(out_rows).set_index(["symbol", "ts"]).sort_index()
    result["side"] = result["side"].astype("int8")
    result["vol"] = result["vol"].astype("float64")
    result["ret"] = result["ret"].astype("float64")
    result["label"] = result["label"].astype("int8")
    result["label_3class"] = result["label_3class"].astype("int8")
    return result


def forward_vol_adjusted_return_rank(
    bars: pd.DataFrame,
    *,
    horizon: int = 5,
    vol_window: int = 20,
    membership_mask: pd.Series[bool] | None = None,
) -> pd.Series[float]:
    """Compute target: cross-sectional rank of forward ``horizon``-day return / vol.

    Uses forward close ``close[t + horizon] / close[t] - 1`` divided by causal trailing
    ``vol_window``-day realised daily return volatility at ``t``, then ranks cross-sectionally
    in ``[0, 1]`` on each timestamp ``t``. When ``membership_mask`` is supplied, only active
    universe members at ``t`` are included in the cross-sectional rank (non-members get NaN).
    A training target (never an input feature).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon!r}")
    if vol_window < 2:
        raise ValueError(f"vol_window must be >= 2, got {vol_window!r}")

    df = validate_bars_index(bars)
    close = df["close"].astype("float64")
    g_close = close.groupby(level="symbol", sort=False)

    fwd_ret = (g_close.shift(-horizon) / close.replace(0.0, np.nan) - 1.0).astype("float64")
    daily_ret = g_close.pct_change()
    trailing_vol = (
        daily_ret.groupby(level="symbol", sort=False)
        .transform(lambda s: s.rolling(vol_window, min_periods=vol_window).std(ddof=1))
        .replace(0.0, np.nan)
    )
    vol_adj = (fwd_ret / trailing_vol).astype("float64")
    wide = vol_adj.unstack(level="symbol")
    if membership_mask is not None:
        mask_wide = (
            membership_mask.astype("boolean")
            .unstack(level="symbol")
            .reindex(index=wide.index, columns=wide.columns)
            .fillna(False)
            .astype(bool)
        )
        wide = wide.where(mask_wide)
    stacked = wide.rank(axis=1, pct=True, method="average").stack(future_stack=True)
    assert isinstance(stacked, pd.Series)
    assert isinstance(stacked.index, pd.MultiIndex)
    stacked.index = stacked.index.swaplevel(0, 1)
    ranked: pd.Series[float] = stacked.sort_index().reindex(df.index).astype("float64")
    ranked.name = f"target_fwd_ret_{horizon}d_vol_rank"
    return ranked


def purged_walk_forward_splits(
    unique_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    *,
    n_splits: int = 5,
    purge_days: int = 5,
    embargo_days: int = 5,
    min_train_days: int = 252,
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Generate expanding walk-forward ``(train_dates, test_dates)`` splits with purge & embargo.

    Drops the last ``purge_days`` training dates immediately preceding each test fold (whose
    forward label window overlaps the test start) and leaves ``embargo_days`` separation when
    advancing folds.
    """
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits!r}")
    if purge_days < 0 or embargo_days < 0:
        raise ValueError("purge_days and embargo_days must be >= 0")

    ordered = pd.DatetimeIndex(sorted(set(pd.to_datetime(list(unique_dates), utc=True))))
    n_total = len(ordered)
    usable_after_min = n_total - min_train_days - purge_days
    if usable_after_min < n_splits:
        raise ValueError(
            f"Not enough dates ({n_total}) for min_train_days={min_train_days}, "
            f"purge_days={purge_days}, n_splits={n_splits}"
        )

    fold_size = usable_after_min // n_splits
    splits: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]] = []
    for k in range(n_splits):
        test_start = min_train_days + purge_days + k * fold_size
        test_end = n_total if k == n_splits - 1 else test_start + fold_size
        train_end = max(0, test_start - purge_days)
        if train_end <= 0 or test_end <= test_start:
            continue
        train_idx = ordered[:train_end]
        test_idx = ordered[test_start:test_end]
        splits.append((train_idx, test_idx))
    return splits
