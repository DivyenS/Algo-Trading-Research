"""Strategy 3: Bollinger Band + RSI(2) mean reversion with ATR stop & max hold."""

from __future__ import annotations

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
    load_strategy_config,
    normalize_bars_multiindex,
    pivot_bars_ohlc,
    wide_to_signals,
)
from engine.strategies.base import register_strategy
from features.indicators import atr, bollinger_bands, rsi, sma


@dataclass(frozen=True, slots=True)
class BbRsi2MeanRevStrategy:
    """Short-horizon mean reversion in uptrends.

    - Entry (long): ``close < lower BB(20, 2)`` and ``RSI(2) < 10`` and ``close > SMA(200)``.
    - Exit: ``close > middle BB(20)``, ``RSI(2) > 70``, ``days_held >= 5``, or
      ``close <= entry_open - 3 * entry_ATR14``.
    Causal: entry fills at ``open(t+1)``, which becomes known at close of ``t+1``.
    """

    name: str = "bb_rsi2_meanrev"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    bb_window: int = 20
    bb_std: float = 2.0
    rsi_period: int = 2
    rsi_entry_max: float = 10.0
    rsi_exit_min: float = 70.0
    trend_sma: int = 200
    max_holding_days: int = 5
    stop_atr_mult: float = 3.0
    atr_period: int = 14
    base_weight: float = 0.10
    max_gross: float = 1.0
    rebalance_mode: Literal["always", "entry_exit"] = "entry_exit"
    membership_by_date: Callable[[date], frozenset[str]] | None = None

    @classmethod
    def from_yaml(cls, *, config_dir: Path | None = None) -> BbRsi2MeanRevStrategy:
        """Instantiate from ``config/strategies.yaml``."""
        cfg = load_strategy_config("bb_rsi2_meanrev", config_dir=config_dir)
        return cls(
            version=str(cfg.get("version", "1.0")),
            bb_window=int(cfg.get("bb_window", 20)),
            bb_std=float(cfg.get("bb_std", 2.0)),
            rsi_period=int(cfg.get("rsi_period", 2)),
            rsi_entry_max=float(cfg.get("rsi_entry_max", 10.0)),
            rsi_exit_min=float(cfg.get("rsi_exit_min", 70.0)),
            trend_sma=int(cfg.get("trend_sma", 200)),
            max_holding_days=int(cfg.get("max_holding_days", 5)),
            stop_atr_mult=float(cfg.get("stop_atr_mult", 3.0)),
            atr_period=int(cfg.get("atr_period", 14)),
        )

    def required_features(self) -> list[str]:
        """Return precomputed v1 feature names when using default parameters."""
        if (
            self.bb_window == 20
            and self.bb_std == 2.0
            and self.rsi_period == 2
            and self.trend_sma == 200
            and self.atr_period == 14
        ):
            return ["bb_lower_20_2", "bb_mid_20", "rsi_2", "sma_200", "atr_14"]
        return []

    def _compute_wide_state_and_weights(
        self, bars: pd.DataFrame, feats: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        bars_norm = normalize_bars_multiindex(bars)
        open_w, _, _, close_w = pivot_bars_ohlc(bars_norm)
        if close_w.empty:
            return close_w, close_w

        timestamps = pd.DatetimeIndex(close_w.index)
        symbols = list(close_w.columns)

        std_tag = (
            int(self.bb_std)
            if float(self.bb_std).is_integer()
            else str(self.bb_std).replace(".", "_")
        )
        bb_low_col = f"bb_lower_{self.bb_window}_{std_tag}"
        bb_mid_col = f"bb_mid_{self.bb_window}"
        rsi_col = f"rsi_{self.rsi_period}"
        sma_col = f"sma_{self.trend_sma}"
        atr_col = f"atr_{self.atr_period}"

        bb_low_w = extract_feature_wide(
            bars_norm,
            feats,
            bb_low_col,
            timestamps,
            symbols,
            fallback=lambda b: bollinger_bands(b, window=self.bb_window, num_std=self.bb_std)[
                bb_low_col
            ],
        )
        bb_mid_w = extract_feature_wide(
            bars_norm,
            feats,
            bb_mid_col,
            timestamps,
            symbols,
            fallback=lambda b: bollinger_bands(b, window=self.bb_window, num_std=self.bb_std)[
                bb_mid_col
            ],
        )
        rsi_w = extract_feature_wide(
            bars_norm,
            feats,
            rsi_col,
            timestamps,
            symbols,
            fallback=lambda b: rsi(b, periods=(self.rsi_period,))[rsi_col],
        )
        sma_w = extract_feature_wide(
            bars_norm,
            feats,
            sma_col,
            timestamps,
            symbols,
            fallback=lambda b: sma(b, windows=(self.trend_sma,))[sma_col],
        )
        atr_w = extract_feature_wide(
            bars_norm,
            feats,
            atr_col,
            timestamps,
            symbols,
            fallback=lambda b: atr(b, period=self.atr_period),
        )

        open_arr = open_w.to_numpy(dtype="float64")
        close_arr = close_w.to_numpy(dtype="float64")
        bb_low_arr = bb_low_w.to_numpy(dtype="float64")
        bb_mid_arr = bb_mid_w.to_numpy(dtype="float64")
        rsi_arr = rsi_w.to_numpy(dtype="float64")
        sma_arr = sma_w.to_numpy(dtype="float64")
        atr_arr = atr_w.to_numpy(dtype="float64")

        n_bars, n_syms = close_arr.shape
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
            in_pos = False
            just_entered = False
            entry_price = 0.0
            stop_price = 0.0
            entry_atr = 0.0
            days_held = 0

            for t in range(n_bars):
                cl = close_arr[t, s]
                op = open_arr[t, s]
                b_low = bb_low_arr[t, s]
                b_mid = bb_mid_arr[t, s]
                r_val = rsi_arr[t, s]
                s_val = sma_arr[t, s]
                a_val = atr_arr[t, s]

                if not member_arr[t, s]:
                    # Never open outside universe; force exit if removed/delisted
                    in_pos = False
                    just_entered = False
                    days_held = 0
                    side_arr[t, s] = 0
                    continue

                if not np.isfinite(cl):
                    if in_pos:
                        days_held += 1
                        side_arr[t, s] = 1
                    continue

                if not in_pos:
                    if (
                        np.isfinite(b_low)
                        and np.isfinite(r_val)
                        and np.isfinite(s_val)
                        and np.isfinite(a_val)
                        and a_val > 0.0
                        and cl < b_low
                        and r_val < self.rsi_entry_max
                        and cl > s_val
                    ):
                        in_pos = True
                        just_entered = True
                        entry_atr = a_val
                        days_held = 0
                        side_arr[t, s] = 1
                else:
                    if just_entered:
                        entry_price = op if (np.isfinite(op) and op > 0.0) else cl
                        stop_price = entry_price - self.stop_atr_mult * entry_atr
                        days_held = 1
                        just_entered = False
                    else:
                        days_held += 1

                    hit_stop = cl <= stop_price
                    hit_mid = np.isfinite(b_mid) and cl > b_mid
                    hit_rsi = np.isfinite(r_val) and r_val > self.rsi_exit_min
                    hit_max_hold = days_held >= self.max_holding_days

                    if hit_stop or hit_mid or hit_rsi or hit_max_hold:
                        in_pos = False
                        days_held = 0
                        side_arr[t, s] = 0
                    else:
                        side_arr[t, s] = 1

        raw_w = np.where(side_arr == 1, self.base_weight, 0.0)
        gross = np.sum(raw_w, axis=1, keepdims=True)
        scale = np.where(
            gross > self.max_gross, self.max_gross / np.where(gross > 0.0, gross, 1.0), 1.0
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
        """Return signed wide ``(ts x symbol)`` portfolio weights."""
        side_w, strength_w = self._compute_wide_state_and_weights(bars, feats)
        return (side_w.astype("float64") * strength_w).astype("float64")


register_strategy(BbRsi2MeanRevStrategy.from_yaml(), overwrite=True)
