"""Strategy 1: Trend-following SMA crossover + ADX filter with vol targeting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from common.time_utils import to_ny
from engine.sizing import vol_target
from engine.strategies._helpers import (
    extract_feature_wide,
    is_month_end_trading_day,
    load_strategy_config,
    normalize_bars_multiindex,
    pivot_bars_ohlc,
    wide_to_signals,
)
from engine.strategies.base import register_strategy
from features.indicators import adx, realised_volatility, sma


@dataclass(frozen=True, slots=True)
class TrendMaAdxStrategy:
    """Long when ``SMA(fast) > SMA(slow)`` & ``ADX > threshold``; flat if ``SMA(fast) < SMA(slow)``.

    Optional mirrored shorts (``allow_short=True``) and volatility-target position sizing.
    Point-in-time: all state transitions depend only on bars ``<= t``.
    """

    name: str = "trend_ma_adx"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    fast_sma: int = 50
    slow_sma: int = 200
    adx_period: int = 14
    adx_threshold: float = 25.0
    allow_short: bool = False
    target_ann_vol: float = 0.10
    vol_window: int = 20
    max_gross: float = 1.0
    rebalance_mode: Literal["always", "entry_exit"] = "entry_exit"
    membership_by_date: Callable[[date], frozenset[str]] | None = None

    @classmethod
    def from_yaml(cls, *, config_dir: Path | None = None) -> TrendMaAdxStrategy:
        """Instantiate from ``config/strategies.yaml``."""
        cfg = load_strategy_config("trend_ma_adx", config_dir=config_dir)
        sizing_cfg = cfg.get("sizing", {}) if isinstance(cfg.get("sizing"), dict) else {}
        return cls(
            version=str(cfg.get("version", "1.0")),
            fast_sma=int(cfg.get("fast_sma", 50)),
            slow_sma=int(cfg.get("slow_sma", 200)),
            adx_period=int(cfg.get("adx_period", 14)),
            adx_threshold=float(cfg.get("adx_threshold", 25.0)),
            allow_short=bool(cfg.get("allow_short", False)),
            target_ann_vol=float(sizing_cfg.get("target_ann_vol", 0.10)),
        )

    def required_features(self) -> list[str]:
        """Return precomputed v1 feature names when using default periods."""
        if (
            self.fast_sma == 50
            and self.slow_sma == 200
            and self.adx_period == 14
            and self.vol_window == 20
        ):
            return ["sma_50", "sma_200", "adx_14", "rvol_20"]
        return []

    def _compute_wide_state_and_weights(
        self, bars: pd.DataFrame, feats: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        bars_norm = normalize_bars_multiindex(bars)
        _, _, _, close_w = pivot_bars_ohlc(bars_norm)
        if close_w.empty:
            return close_w, close_w

        timestamps = pd.DatetimeIndex(close_w.index)
        symbols = list(close_w.columns)

        fast_col = f"sma_{self.fast_sma}"
        slow_col = f"sma_{self.slow_sma}"
        adx_col = f"adx_{self.adx_period}"
        vol_col = f"rvol_{self.vol_window}"

        sma_fast_w = extract_feature_wide(
            bars_norm,
            feats,
            fast_col,
            timestamps,
            symbols,
            fallback=lambda b: sma(b, windows=(self.fast_sma,))[fast_col],
        )
        sma_slow_w = extract_feature_wide(
            bars_norm,
            feats,
            slow_col,
            timestamps,
            symbols,
            fallback=lambda b: sma(b, windows=(self.slow_sma,))[slow_col],
        )
        adx_w = extract_feature_wide(
            bars_norm,
            feats,
            adx_col,
            timestamps,
            symbols,
            fallback=lambda b: adx(b, period=self.adx_period)[adx_col],
        )
        rvol_w = extract_feature_wide(
            bars_norm,
            feats,
            vol_col,
            timestamps,
            symbols,
            fallback=lambda b: realised_volatility(b, windows=(self.vol_window,))[vol_col],
        )

        fast_arr = sma_fast_w.to_numpy(dtype="float64")
        slow_arr = sma_slow_w.to_numpy(dtype="float64")
        adx_arr = adx_w.to_numpy(dtype="float64")
        rvol_arr = rvol_w.to_numpy(dtype="float64")
        valid_close = np.isfinite(close_w.to_numpy(dtype="float64"))

        n_bars, n_syms = fast_arr.shape
        if self.membership_by_date is not None:
            member_arr = np.zeros((n_bars, n_syms), dtype=bool)
            for t, ts in enumerate(timestamps):
                allowed = self.membership_by_date(to_ny(pd.Timestamp(ts).to_pydatetime()).date())
                for s, sym in enumerate(symbols):
                    if sym in allowed:
                        member_arr[t, s] = True
        else:
            member_arr = np.ones((n_bars, n_syms), dtype=bool)

        side_arr = np.zeros((n_bars, n_syms), dtype="int8")

        for s in range(n_syms):
            state = 0
            for t in range(n_bars):
                f_val = fast_arr[t, s]
                s_val = slow_arr[t, s]
                a_val = adx_arr[t, s]
                if not member_arr[t, s]:
                    # Cannot open outside universe; removed/delisted names exit
                    state = 0
                elif not (
                    valid_close[t, s]
                    and np.isfinite(f_val)
                    and np.isfinite(s_val)
                    and np.isfinite(a_val)
                ):
                    state = 0
                elif state == 0:
                    if f_val > s_val and a_val > self.adx_threshold:
                        state = 1
                    elif self.allow_short and f_val < s_val and a_val > self.adx_threshold:
                        state = -1
                elif state == 1:
                    if f_val < s_val:
                        state = -1 if (self.allow_short and a_val > self.adx_threshold) else 0
                else:  # state == -1
                    if f_val > s_val:
                        state = 1 if a_val > self.adx_threshold else 0
                side_arr[t, s] = state

        sizer = vol_target(target_ann_vol=self.target_ann_vol)
        eligible_avail = valid_close & member_arr
        n_avail = np.maximum(np.sum(eligible_avail, axis=1, keepdims=True).astype("float64"), 1.0)

        raw_w = np.zeros((n_bars, n_syms), dtype="float64")
        active = (side_arr != 0) & np.isfinite(rvol_arr) & (rvol_arr > 0.0)
        if np.any(active):
            # Per-symbol vol-targeted weight scaled by eligible universe count
            per_sym_w = np.where(active, sizer.target_ann_vol / np.maximum(rvol_arr, 1e-6), 0.0)
            raw_w = per_sym_w / n_avail

        # Cap gross leverage at max_gross without inflating low-exposure periods
        gross = np.sum(raw_w, axis=1, keepdims=True)
        scale = np.where(
            gross > self.max_gross, self.max_gross / np.where(gross > 0, gross, 1.0), 1.0
        )
        strength_arr = raw_w * scale

        side_w = pd.DataFrame(side_arr, index=timestamps, columns=symbols, dtype="int8")
        strength_w = pd.DataFrame(strength_arr, index=timestamps, columns=symbols, dtype="float64")
        return side_w, strength_w

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Emit point-in-time ``[symbol, ts, side, strength]`` signals."""
        side_w, strength_w = self._compute_wide_state_and_weights(bars, feats)
        return wide_to_signals(side_w, strength_w)

    def target_weights(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Return signed vol-targeted wide ``(ts x symbol)`` portfolio weights."""
        side_w, strength_w = self._compute_wide_state_and_weights(bars, feats)
        return (side_w.astype("float64") * strength_w).astype("float64")

    def rebalance_mask(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.Series:
        """Rebalance held positions' vol-target weights on XNYS month-ends (entries/exits daily)."""
        del feats
        bars_norm = normalize_bars_multiindex(bars)
        _, _, _, close_w = pivot_bars_ohlc(bars_norm)
        timestamps = pd.DatetimeIndex(close_w.index)
        return pd.Series(
            [is_month_end_trading_day(ts) for ts in timestamps],
            index=timestamps,
            name="rebalance_mask",
            dtype=bool,
        )


register_strategy(TrendMaAdxStrategy.from_yaml(), overwrite=True)
