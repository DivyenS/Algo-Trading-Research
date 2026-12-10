"""Strategy 2: Cross-sectional 12-1 monthly momentum on stocks."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from common.time_utils import to_ny
from engine.strategies._helpers import (
    extract_feature_wide,
    is_month_end_trading_day,
    load_etf_symbols,
    load_strategy_config,
    normalize_bars_multiindex,
    pivot_bars_ohlc,
    wide_to_signals,
)
from engine.strategies.base import register_strategy
from features.indicators import momentum_12_1


@dataclass(frozen=True, slots=True)
class XsMomentumStrategy:
    """Monthly cross-sectional 12-1 momentum strategy on stocks (excluding ETFs).

    On the last XNYS trading day of each month:
    - Ranks eligible stocks (excluding ETFs when ``trade_etfs=False``) by ``mom_12_1``.
    - Goes long the top ``top_quantile`` (default 20%, ~10 stocks of the 53 core stocks),
      equal-weighted, and holds until the next month-end rebalance.
    - Optional bottom-quantile short leg (``allow_short=False`` by default).
    """

    name: str = "xs_momentum"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    lookback_days: int = 252
    skip_recent_days: int = 21
    top_quantile: float = 0.20
    allow_short: bool = False
    trade_etfs: bool = False
    etf_symbols: frozenset[str] = frozenset()
    membership_by_date: Callable[[date], frozenset[str]] | None = None

    @classmethod
    def from_yaml(cls, *, config_dir: Path | None = None) -> XsMomentumStrategy:
        """Instantiate from ``config/strategies.yaml`` and ``config/universe.yaml``."""
        cfg = load_strategy_config("xs_momentum", config_dir=config_dir)
        etfs = load_etf_symbols(config_dir=config_dir)
        top_q = float(cfg.get("top_quantile", cfg.get("top_decile", 0.20)))
        return cls(
            version=str(cfg.get("version", "1.0")),
            lookback_days=int(cfg.get("lookback_days", 252)),
            skip_recent_days=int(cfg.get("skip_recent_days", 21)),
            top_quantile=top_q,
            allow_short=bool(cfg.get("allow_short", False)),
            trade_etfs=bool(cfg.get("trade_etfs", False)),
            etf_symbols=etfs,
        )

    def required_features(self) -> list[str]:
        """Return ``['mom_12_1']`` when using default 252/21 lookback."""
        if self.lookback_days == 252 and self.skip_recent_days == 21:
            return ["mom_12_1"]
        return []

    def _compute_wide_state_and_weights(
        self, bars: pd.DataFrame, feats: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        bars_norm = normalize_bars_multiindex(bars)
        _, _, _, close_w = pivot_bars_ohlc(bars_norm)
        if close_w.empty:
            empty_mask = pd.Series(dtype=bool)
            return close_w, close_w, empty_mask

        timestamps = pd.DatetimeIndex(close_w.index)
        symbols = list(close_w.columns)

        mom_w = extract_feature_wide(
            bars_norm,
            feats,
            "mom_12_1",
            timestamps,
            symbols,
            fallback=lambda b: momentum_12_1(
                b, lookback=self.lookback_days, skip=self.skip_recent_days
            ),
        )

        excluded = frozenset() if self.trade_etfs else self.etf_symbols
        eligible_col_mask = np.array([sym not in excluded for sym in symbols], dtype=bool)

        close_arr = close_w.to_numpy(dtype="float64")
        mom_arr = mom_w.to_numpy(dtype="float64")
        n_bars, n_syms = close_arr.shape

        side_arr = np.zeros((n_bars, n_syms), dtype="int8")
        strength_arr = np.zeros((n_bars, n_syms), dtype="float64")
        rebal_flags = np.zeros(n_bars, dtype=bool)

        cur_side = np.zeros(n_syms, dtype="int8")
        cur_strength = np.zeros(n_syms, dtype="float64")

        for t in range(n_bars):
            ts = timestamps[t]
            if is_month_end_trading_day(ts):
                rebal_flags[t] = True
                cur_side = np.zeros(n_syms, dtype="int8")
                cur_strength = np.zeros(n_syms, dtype="float64")

                if self.membership_by_date is not None:
                    ny_d = to_ny(pd.Timestamp(ts).to_pydatetime()).date()
                    active_members = self.membership_by_date(ny_d)
                    pit_mask = np.array([sym in active_members for sym in symbols], dtype=bool)
                    day_eligible = eligible_col_mask & pit_mask
                else:
                    day_eligible = eligible_col_mask

                valid = day_eligible & np.isfinite(close_arr[t]) & np.isfinite(mom_arr[t])
                valid_idxs = np.flatnonzero(valid)
                n_valid = len(valid_idxs)
                if n_valid > 0:
                    k = max(1, math.floor(n_valid * self.top_quantile))
                    # Deterministic descending sort by momentum, tie-broken alphabetically
                    ranked = sorted(
                        valid_idxs.tolist(),
                        key=lambda idx: (-float(mom_arr[t, idx]), symbols[idx]),
                    )
                    long_idxs = ranked[:k]
                    w_leg = 1.0 / float(len(long_idxs))
                    for idx in long_idxs:
                        cur_side[idx] = 1
                        cur_strength[idx] = w_leg

                    if self.allow_short and n_valid >= 2 * k:
                        short_idxs = ranked[-k:]
                        for idx in short_idxs:
                            cur_side[idx] = -1
                            cur_strength[idx] = w_leg

            side_arr[t] = cur_side
            strength_arr[t] = cur_strength

        side_w = pd.DataFrame(side_arr, index=timestamps, columns=symbols, dtype="int8")
        strength_w = pd.DataFrame(strength_arr, index=timestamps, columns=symbols, dtype="float64")
        rebal_series = pd.Series(rebal_flags, index=timestamps, name="rebalance_mask", dtype=bool)
        return side_w, strength_w, rebal_series

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Emit point-in-time ``[symbol, ts, side, strength]`` signals."""
        side_w, strength_w, _ = self._compute_wide_state_and_weights(bars, feats)
        return wide_to_signals(side_w, strength_w)

    def target_weights(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Return signed equal-weight wide ``(ts x symbol)`` portfolio weights."""
        side_w, strength_w, _ = self._compute_wide_state_and_weights(bars, feats)
        return (side_w.astype("float64") * strength_w).astype("float64")

    def rebalance_mask(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.Series:
        """Return True on XNYS month-end trading days (hold between rebalances)."""
        _, _, mask = self._compute_wide_state_and_weights(bars, feats)
        return mask


register_strategy(XsMomentumStrategy.from_yaml(), overwrite=True)
