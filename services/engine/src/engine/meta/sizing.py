"""Meta-labelling probability-to-bet-size mapping (López de Prado, AFML ch. 10).

Exact specification:
- Skip (`m = 0.0`) when calibrated probability ``p < p_min`` (default ``0.55``).
- Otherwise ``z = (p - 0.5) / sqrt(p * (1 - p))`` and ``m = 2 * Phi(z) - 1``.
- Average ``m`` over concurrently active bets per symbol, then discretise to steps of ``0.1``.
- Final signed weight = ``primary_side * m_discretised * base_size``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm


def discretise_bet_size(m: float, *, step: float = 0.1) -> float:
    """Round bet size ``m`` to nearest multiple of ``step``, clamped to ``[0.0, 1.0]``."""
    if step <= 0.0 or step > 1.0:
        raise ValueError(f"step must be in (0, 1], got {step!r}")
    if not math.isfinite(m) or m <= 0.0:
        return 0.0
    clamped = min(1.0, max(0.0, float(m)))
    # Use round(val / step) * step with tiny epsilon to avoid float representation drift
    disc = round(clamped / step) * step
    return round(min(1.0, max(0.0, disc)), 6)


def meta_bet_size(
    prob: float,
    *,
    p_min: float = 0.55,
    step: float | None = 0.1,
) -> float:
    """Convert calibrated meta-probability ``prob`` in ``[0, 1]`` to bet size ``m`` in ``[0, 1]``.

    Returns ``0.0`` when ``prob < p_min`` or ``prob <= 0.5``. Otherwise computes
    ``z = (p - 0.5) / sqrt(p * (1 - p))`` and ``m = 2 * Phi(z) - 1`` (optionally discretised
    to multiples of ``step`` when ``step`` is not ``None``).
    """
    if not math.isfinite(prob) or prob < p_min or prob <= 0.5:
        return 0.0
    p_clamped = min(1.0 - 1e-9, max(0.5, float(prob)))
    denom = math.sqrt(p_clamped * (1.0 - p_clamped))
    z = (p_clamped - 0.5) / denom
    m = float(2.0 * norm.cdf(z) - 1.0)
    m = min(1.0, max(0.0, m))
    if step is None:
        return m
    return discretise_bet_size(m, step=step)


def meta_bet_sizes_array(
    probs: Sequence[float] | np.ndarray,
    *,
    p_min: float = 0.55,
    step: float | None = 0.1,
) -> np.ndarray:
    """Vectorized ``meta_bet_size`` over an array of probabilities."""
    arr = np.asarray(probs, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    active = np.isfinite(arr) & (arr >= p_min) & (arr > 0.5)
    if np.any(active):
        p_c = np.clip(arr[active], 0.5, 1.0 - 1e-9)
        z = (p_c - 0.5) / np.sqrt(p_c * (1.0 - p_c))
        m = np.clip(2.0 * norm.cdf(z) - 1.0, 0.0, 1.0)
        if step is not None:
            m = np.round(np.clip(np.round(m / step) * step, 0.0, 1.0), 6)
        out[active] = m
    return out


def average_active_bet_sizes(
    events: pd.DataFrame,
    timestamps: pd.DatetimeIndex,
    symbols: Sequence[str],
    *,
    p_min: float = 0.55,
    step: float = 0.1,
) -> pd.DataFrame:
    """Average signed meta bet sizes over concurrently active bets per symbol.

    Parameters
    ----------
    events:
        DataFrame with columns ``symbol``, ``ts`` (entry timestamp ``t0``), ``t1`` (active
        expiry timestamp; defaults to ``ts`` if absent), ``side`` (``+1`` / ``-1``), and
        ``prob`` (calibrated meta probability in ``[0, 1]``).
    timestamps:
        Target wide UTC ``DatetimeIndex``.
    symbols:
        Target wide symbol columns.
    p_min:
        Minimum probability filter threshold.
    step:
        Discretisation increment applied to the averaged signed bet size magnitude.

    Returns
    -------
    pd.DataFrame
        Wide ``(ts x symbol)`` signed discretised bet size multipliers in ``[-1.0, 1.0]``.
    """
    ts_idx = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).sort_values()
    sym_list = [str(s).strip().upper() for s in symbols]
    sym_to_col = {s: idx for idx, s in enumerate(sym_list)}
    n_bars, n_syms = len(ts_idx), len(sym_list)

    if events.empty or n_bars == 0 or n_syms == 0:
        return pd.DataFrame(0.0, index=ts_idx, columns=sym_list, dtype="float64")

    sum_mat = np.zeros((n_bars, n_syms), dtype=np.float64)
    cnt_mat = np.zeros((n_bars, n_syms), dtype=np.float64)

    ts_ns = ts_idx.as_unit("ns").asi8
    has_t1 = "t1" in events.columns
    ev_syms = events["symbol"].astype(str).str.strip().str.upper().tolist()
    ev_t0_ns = pd.DatetimeIndex(pd.to_datetime(events["ts"], utc=True)).as_unit("ns").asi8
    ev_t1_ns = (
        pd.DatetimeIndex(pd.to_datetime(events["t1"], utc=True)).as_unit("ns").asi8
        if has_t1
        else ev_t0_ns
    )
    ev_sides = events["side"].astype(int).tolist()
    ev_probs = events["prob"].astype(float).tolist()

    for sym, t0_ns_val, t1_ns_val, side, prob in zip(
        ev_syms, ev_t0_ns, ev_t1_ns, ev_sides, ev_probs, strict=True
    ):
        col = sym_to_col.get(sym)
        if col is None:
            continue
        m_raw = meta_bet_size(prob, p_min=p_min, step=None)
        if m_raw <= 0.0:
            continue
        start_pos = int(np.searchsorted(ts_ns, int(t0_ns_val), side="left"))
        end_pos = int(np.searchsorted(ts_ns, int(t1_ns_val), side="right")) - 1
        if start_pos >= n_bars or end_pos < start_pos:
            continue
        end_pos = min(end_pos, n_bars - 1)
        signed_m = float(side) * m_raw
        sum_mat[start_pos : end_pos + 1, col] += signed_m
        cnt_mat[start_pos : end_pos + 1, col] += 1.0

    avg = np.where(cnt_mat > 0.0, sum_mat / np.where(cnt_mat > 0.0, cnt_mat, 1.0), 0.0)
    # Discretise signed magnitude to steps of `step` (preserving sign)
    signs = np.sign(avg)
    mags = np.abs(avg)
    disc_mags = np.round(np.clip(np.round(mags / step) * step, 0.0, 1.0), 6)
    out = signs * disc_mags
    return pd.DataFrame(out, index=ts_idx, columns=sym_list, dtype="float64")
