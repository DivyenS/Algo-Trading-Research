"""Reusable point-in-time look-ahead test harness.

For ``n_samples`` random ``(symbol, t)`` pairs:
1. Compute the feature/signal matrix on the original bars.
2. Replace every bar with ``ts > t`` (across ALL symbols) with random OHLCV noise and recompute.
3. Assert values at ``(symbol, t)`` are identical within ``atol`` (default ``1e-12``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from features.indicators import validate_bars_index

type FeatureFn = Callable[[pd.DataFrame], pd.DataFrame | pd.Series[Any]]


def _corrupt_after_timestamp(
    bars: pd.DataFrame, cutoff_ts: pd.Timestamp, rng: np.random.Generator
) -> pd.DataFrame:
    corrupted = bars.copy()
    ts_level = corrupted.index.get_level_values("ts")
    future_mask = ts_level > cutoff_ts
    n_future = int(future_mask.sum())
    if n_future == 0:
        return corrupted

    base = rng.uniform(5.0, 5000.0, size=n_future)
    spread = rng.uniform(0.01, 25.0, size=n_future)
    low = np.maximum(0.01, base - spread)
    high = base + spread
    open_p = rng.uniform(low, high)
    close_p = rng.uniform(low, high)
    volume = rng.uniform(100.0, 1e9, size=n_future)

    if "open" in corrupted.columns:
        corrupted.loc[future_mask, "open"] = open_p
    if "high" in corrupted.columns:
        corrupted.loc[future_mask, "high"] = high
    if "low" in corrupted.columns:
        corrupted.loc[future_mask, "low"] = low
    if "close" in corrupted.columns:
        corrupted.loc[future_mask, "close"] = close_p
    if "volume" in corrupted.columns:
        if pd.api.types.is_integer_dtype(corrupted["volume"].dtype):
            corrupted.loc[future_mask, "volume"] = rng.integers(
                100, 1_000_000_000, size=n_future, dtype=np.int64
            )
        else:
            corrupted.loc[future_mask, "volume"] = volume
    if "vwap" in corrupted.columns:
        corrupted.loc[future_mask, "vwap"] = (high + low + close_p) / 3.0
    return corrupted


def _as_dataframe(result: pd.DataFrame | pd.Series[Any]) -> pd.DataFrame:
    if isinstance(result, pd.Series):
        return result.to_frame(name=result.name or "value")
    return result


def assert_no_lookahead(
    bars: pd.DataFrame,
    compute_fn: FeatureFn,
    *,
    n_samples: int = 50,
    seed: int = 42,
    atol: float = 1e-12,
) -> None:
    """Verify ``compute_fn`` has no look-ahead bias.

    Raises:
        AssertionError: If any sampled ``(symbol, t)`` value changes by more than ``atol``
            (or flips NaN/finite state) when future bars ``ts > t`` are replaced with noise.
    """
    df = validate_bars_index(bars)
    ts_level = df.index.get_level_values("ts")
    max_ts = ts_level.max()

    # Candidate pairs strictly before max_ts so future data always exists to corrupt
    eligible_positions = np.flatnonzero(ts_level < max_ts)
    if len(eligible_positions) == 0:
        raise ValueError("bars must span at least two distinct timestamps for look-ahead testing")

    rng = np.random.default_rng(seed)
    sample_count = min(n_samples, len(eligible_positions))
    chosen_pos = rng.choice(eligible_positions, size=sample_count, replace=False)

    original = _as_dataframe(compute_fn(df))

    # Group sampled (symbol, ts) pairs by cutoff timestamp ts so each unique cutoff
    # corrupts all future bars once and verifies every sampled symbol at that timestamp.
    by_cutoff: dict[pd.Timestamp, list[str]] = defaultdict(list)
    for pos in chosen_pos:
        sym, ts = df.index[int(pos)]
        by_cutoff[pd.Timestamp(ts)].append(str(sym))

    for cutoff_ts, syms in sorted(by_cutoff.items()):
        corrupted_bars = _corrupt_after_timestamp(df, cutoff_ts, rng)
        recomputed = _as_dataframe(compute_fn(corrupted_bars))

        for sym in syms:
            key = (sym, cutoff_ts)
            orig_pos = original.index.get_loc(key)
            new_pos = recomputed.index.get_loc(key)
            if not isinstance(orig_pos, (int, np.integer)) or not isinstance(
                new_pos, (int, np.integer)
            ):
                raise AssertionError(f"Expected unique index entry for {key!r}")

            orig_vals = original.iloc[int(orig_pos)].to_numpy(dtype=np.float64)
            new_vals = recomputed.iloc[int(new_pos)].to_numpy(dtype=np.float64)

            both_nan = np.isnan(orig_vals) & np.isnan(new_vals)
            within_tol = np.abs(orig_vals - new_vals) <= atol
            ok = both_nan | within_tol

            if not bool(np.all(ok)):
                bad_indices = np.flatnonzero(~ok)
                bad_cols = [
                    (
                        str(original.columns[i]),
                        float(orig_vals[i]),
                        float(new_vals[i]),
                    )
                    for i in bad_indices[:10]
                ]
                raise AssertionError(
                    f"Look-ahead leak detected at symbol={sym}, ts={cutoff_ts.isoformat()} "
                    f"(first diffs: {bad_cols})"
                )
