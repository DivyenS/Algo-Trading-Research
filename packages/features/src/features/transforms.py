"""Point-in-time cross-sectional transforms computed independently at each timestamp ``ts``.

All transforms pivot across symbols at each timestamp using vectorized row-wise NumPy/pandas
operations (no per-timestamp Python callbacks), guaranteeing no look-ahead and high speed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


def _validate_multiindex(obj: pd.Series[Any] | pd.DataFrame) -> pd.MultiIndex:
    if not isinstance(obj.index, pd.MultiIndex) or obj.index.nlevels != 2:
        raise ValueError("Input must be indexed by a 2-level MultiIndex (symbol, ts)")
    if list(obj.index.names) != ["symbol", "ts"]:
        raise ValueError(f"Expected index names ['symbol', 'ts'], got {list(obj.index.names)}")
    return obj.index


def _to_wide(values: pd.Series[float]) -> pd.DataFrame:
    return values.astype("float64").unstack(level="symbol")


def _apply_membership_mask(
    wide: pd.DataFrame, membership_mask: pd.Series[bool] | None
) -> pd.DataFrame:
    if membership_mask is None:
        return wide
    _validate_multiindex(membership_mask)
    mask_wide = (
        membership_mask.astype("boolean")
        .unstack(level="symbol")
        .reindex(index=wide.index, columns=wide.columns)
        .fillna(False)
        .astype(bool)
    )
    return wide.where(mask_wide)


def _from_wide(wide: pd.DataFrame, orig_index: pd.MultiIndex, name: str) -> pd.Series[float]:
    stacked_raw = wide.stack(future_stack=True)
    if not isinstance(stacked_raw, pd.Series) or not isinstance(stacked_raw.index, pd.MultiIndex):
        raise TypeError("Expected stacked Series with MultiIndex")
    swapped_idx = stacked_raw.index.swaplevel(0, 1)
    stacked: pd.Series[Any] = pd.Series(stacked_raw.to_numpy(dtype=np.float64), index=swapped_idx)
    out: pd.Series[float] = stacked.reindex(orig_index).astype("float64")
    out.name = name
    return out


def cs_rank(
    values: pd.Series[float],
    *,
    pct: bool = True,
    membership_mask: pd.Series[bool] | None = None,
) -> pd.Series[float]:
    """Compute cross-sectional rank across symbols independently at each timestamp ``ts``.

    When ``membership_mask`` is provided, only active members at ``ts`` participate in
    the cross-sectional rank; non-members receive ``NaN``.
    """
    idx = _validate_multiindex(values)
    wide = _apply_membership_mask(_to_wide(values), membership_mask)
    ranked = wide.rank(axis=1, pct=pct, method="average", na_option="keep")
    name = f"{values.name}_cs_rank" if values.name else "cs_rank"
    return _from_wide(ranked, idx, name)


def cs_zscore(
    values: pd.Series[float],
    *,
    membership_mask: pd.Series[bool] | None = None,
) -> pd.Series[float]:
    """Compute cross-sectional z-score ``(x - mean_t) / std_t`` at each timestamp ``ts``.

    When ``membership_mask`` is provided, only active members at ``ts`` contribute to
    the mean and standard deviation; non-members receive ``NaN``.
    """
    idx = _validate_multiindex(values)
    wide = _apply_membership_mask(_to_wide(values), membership_mask)
    mean = wide.mean(axis=1)
    std = wide.std(axis=1, ddof=1).replace(0.0, np.nan)
    z = wide.sub(mean, axis=0).div(std, axis=0)
    name = f"{values.name}_cs_z" if values.name else "cs_z"
    return _from_wide(z, idx, name)


def cs_winsorise(
    values: pd.Series[float],
    *,
    lower: float = 0.01,
    upper: float = 0.99,
    membership_mask: pd.Series[bool] | None = None,
) -> pd.Series[float]:
    """Clip cross-sectional values at each ``ts`` to the ``[lower, upper]`` quantiles.

    When ``membership_mask`` is provided, quantiles are computed over active
    members at ``ts`` and non-members receive ``NaN``.
    """
    if not (0.0 <= lower < upper <= 1.0):
        raise ValueError(f"Require 0 <= lower < upper <= 1, got lower={lower}, upper={upper}")
    idx = _validate_multiindex(values)
    wide = _apply_membership_mask(_to_wide(values), membership_mask)
    lo = wide.quantile(lower, axis=1)
    hi = wide.quantile(upper, axis=1)
    clipped = wide.clip(lower=lo, upper=hi, axis=0)
    name = f"{values.name}_wins" if values.name else "cs_wins"
    return _from_wide(clipped, idx, name)


def cs_sector_neutralise(
    values: pd.Series[float],
    sector_map: Mapping[str, str],
    *,
    standardise: bool = False,
    membership_mask: pd.Series[bool] | None = None,
) -> pd.Series[float]:
    """Demean (and optionally scale) values within each ``(ts, sector)`` cross-section.

    When ``membership_mask`` is provided, only active members at ``ts`` contribute to
    each sector mean/std; non-members receive ``NaN``.
    """
    idx = _validate_multiindex(values)
    wide = _apply_membership_mask(_to_wide(values), membership_mask)
    sector_cols = pd.Index([sector_map.get(str(sym), "__UNMAPPED__") for sym in wide.columns])

    result = pd.DataFrame(np.nan, index=wide.index, columns=wide.columns, dtype="float64")
    for sector in sector_cols.unique():
        cols = wide.columns[sector_cols == sector]
        sub = wide[cols]
        mean = sub.mean(axis=1)
        centered = sub.sub(mean, axis=0)
        if standardise:
            std = sub.std(axis=1, ddof=1).replace(0.0, np.nan)
            centered = centered.div(std, axis=0)
        result[cols] = centered

    name = f"{values.name}_sec_neut" if values.name else "cs_sec_neut"
    return _from_wide(result, idx, name)
