"""AFML sample uniqueness weights and PurgedKFold cross-validation with embargo.

Standalone (zero database dependencies, ``mypy --strict``) for use across both local
services and Google Colab notebooks.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd


def sample_uniqueness_weights(
    t0: Sequence[pd.Timestamp] | pd.DatetimeIndex | pd.Series[pd.Timestamp],
    t1: Sequence[pd.Timestamp] | pd.DatetimeIndex | pd.Series[pd.Timestamp],
    *,
    symbols: Sequence[str] | None = None,
    per_symbol: bool = False,
    normalize: bool = False,
) -> np.ndarray:
    """Compute AFML ch. 4 average uniqueness weights for overlapping triple-barrier events.

    For each event ``i`` active over the closed interval ``[t0_i, t1_i]`` on the sorted unique
    bar timeline, instantaneous concurrency at bar ``b`` is ``c_b = count(events covering b)``
    and average uniqueness is ``u_bar_i = mean_{b in [t0_i, t1_i]} (1 / c_b)`` in ``(0, 1]``.

    When ``per_symbol=True``, concurrency is computed independently within each symbol.
    When ``normalize=True``, weights are scaled to have mean ``1.0`` while preserving ratios.
    """
    t0_idx = pd.DatetimeIndex(pd.to_datetime(list(t0), utc=True))
    t1_idx = pd.DatetimeIndex(pd.to_datetime(list(t1), utc=True))
    n_events = len(t0_idx)
    if len(t1_idx) != n_events:
        raise ValueError(f"t0 ({n_events}) and t1 ({len(t1_idx)}) must have equal length")
    if n_events == 0:
        return np.zeros(0, dtype=np.float64)

    if per_symbol:
        if symbols is None or len(symbols) != n_events:
            raise ValueError(
                "symbols of equal length to t0/t1 must be provided when per_symbol=True"
            )
        sym_arr = np.asarray([str(s).strip().upper() for s in symbols])
        weights = np.zeros(n_events, dtype=np.float64)
        for sym in np.unique(sym_arr):
            mask = sym_arr == sym
            weights[mask] = sample_uniqueness_weights(
                t0_idx[mask], t1_idx[mask], per_symbol=False, normalize=False
            )
    else:
        # Build sorted unique event boundary timeline (sweep-line O(N log N) over grid)
        grid = pd.DatetimeIndex(sorted(set(t0_idx).union(set(t1_idx))))
        n_grid = len(grid)
        s_pos = np.asarray(grid.searchsorted(t0_idx, side="left"), dtype=np.int64)
        e_pos = np.asarray(grid.searchsorted(t1_idx, side="left"), dtype=np.int64)
        e_pos = np.maximum(e_pos, s_pos)

        # Difference array gives exact concurrency c[b] for every bar b in O(N + G)
        diff = np.zeros(n_grid + 1, dtype=np.int64)
        np.add.at(diff, s_pos, 1)
        np.add.at(diff, e_pos + 1, -1)
        concurrency = np.cumsum(diff[:-1]).astype(np.float64)

        inv_c = np.where(concurrency > 0.0, 1.0 / concurrency, 0.0)
        # Prefix sum of 1/c gives O(1) range-average uniqueness per event!
        prefix = np.concatenate([[0.0], np.cumsum(inv_c)])
        span_len = (e_pos - s_pos + 1).astype(np.float64)
        weights = (prefix[e_pos + 1] - prefix[s_pos]) / span_len

    if normalize and len(weights) > 0:
        mean_w = float(np.mean(weights))
        if mean_w > 0.0:
            weights = weights / mean_w
    return np.asarray(weights, dtype=np.float64)


class PurgedKFold:
    """AFML ch. 7 K-Fold cross-validation with label-overlap purging and post-test embargo.

    Samples are partitioned into ``n_splits`` contiguous chronological test folds based on
    event start timestamp ``t0``. For each fold:

    - Purging: removes every training sample ``j`` whose label interval ``[t0_j, t1_j]``
      overlaps the test fold's time span ``[min(t0_test), max(t1_test)]``.
    - Embargo: additionally removes training samples starting after the test fold within
      ``embargo_days`` unique timestamps (or ``ceil(pct_embargo * n_unique_dates)`` if
      ``embargo_days`` is ``None``).
    """

    def __init__(
        self,
        *,
        n_splits: int = 5,
        pct_embargo: float = 0.01,
        embargo_days: int | None = None,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits!r}")
        if pct_embargo < 0.0 or pct_embargo >= 1.0:
            raise ValueError(f"pct_embargo must be in [0, 1), got {pct_embargo!r}")
        if embargo_days is not None and embargo_days < 0:
            raise ValueError(f"embargo_days must be >= 0, got {embargo_days!r}")
        self.n_splits = int(n_splits)
        self.pct_embargo = float(pct_embargo)
        self.embargo_days = embargo_days

    def split(
        self,
        t0: Sequence[pd.Timestamp] | pd.DatetimeIndex | pd.Series[pd.Timestamp],
        t1: Sequence[pd.Timestamp] | pd.DatetimeIndex | pd.Series[pd.Timestamp],
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_indices, test_indices)`` integer position arrays for each fold."""
        t0_idx = pd.DatetimeIndex(pd.to_datetime(list(t0), utc=True))
        t1_idx = pd.DatetimeIndex(pd.to_datetime(list(t1), utc=True))
        n_samples = len(t0_idx)
        if len(t1_idx) != n_samples:
            raise ValueError(f"t0 ({n_samples}) and t1 ({len(t1_idx)}) must have equal length")

        unique_dates = pd.DatetimeIndex(sorted(set(t0_idx)))
        n_dates = len(unique_dates)
        if n_dates < self.n_splits:
            raise ValueError(
                f"Need at least {self.n_splits} distinct event timestamps, got {n_dates}"
            )

        embargo_steps = (
            int(self.embargo_days)
            if self.embargo_days is not None
            else math.ceil(self.pct_embargo * float(n_dates))
        )

        # Partition unique event timestamps into contiguous chronological folds
        date_folds = np.array_split(np.arange(n_dates), self.n_splits)
        t0_ns = t0_idx.as_unit("ns").asi8
        t1_ns = np.maximum(t1_idx.as_unit("ns").asi8, t0_ns)
        unique_ns = unique_dates.as_unit("ns").asi8
        all_pos = np.arange(n_samples, dtype=np.int64)

        for fold_date_idxs in date_folds:
            if len(fold_date_idxs) == 0:
                continue
            d_start_i = int(fold_date_idxs[0])
            d_end_i = int(fold_date_idxs[-1])
            test_start_ns = int(unique_ns[d_start_i])
            test_end_t0_ns = int(unique_ns[d_end_i])

            test_mask = (t0_ns >= test_start_ns) & (t0_ns <= test_end_t0_ns)
            test_indices = all_pos[test_mask]
            if len(test_indices) == 0:
                continue

            # Full test fold label horizon [test_start_ns, test_max_t1_ns]
            test_max_t1_ns = int(np.max(t1_ns[test_mask]))

            # Embargo upper bound on unique date index after test_end_t0_ns
            if embargo_steps > 0:
                embargo_date_pos = min(d_end_i + embargo_steps, n_dates - 1)
                embargo_cutoff_ns = max(test_max_t1_ns, int(unique_ns[embargo_date_pos]))
                # If embargo reaches the final date, exclude everything after test fold
                if d_end_i + embargo_steps >= n_dates:
                    embargo_cutoff_ns = max(embargo_cutoff_ns, int(np.max(t1_ns)))
            else:
                embargo_cutoff_ns = test_max_t1_ns

            # Purge: drop train samples whose [t0_j, t1_j] overlaps [test_start_ns, test_max_t1_ns]
            overlaps_test = (t0_ns <= test_max_t1_ns) & (t1_ns >= test_start_ns)
            # Embargo: drop any train sample starting strictly after test_end_t0_ns up to embargo
            in_embargo = (t0_ns > test_end_t0_ns) & (t0_ns <= embargo_cutoff_ns)

            train_mask = (~test_mask) & (~overlaps_test) & (~in_embargo)
            train_indices = all_pos[train_mask]
            yield train_indices, test_indices
