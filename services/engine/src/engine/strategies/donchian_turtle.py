"""Strategy 4: Donchian Turtle breakout with 2N ATR stop and ATR risk sizing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from common.time_utils import to_ny
from engine.sizing import atr_risk
from engine.strategies._helpers import (
    extract_feature_wide,
    load_strategy_config,
    normalize_bars_multiindex,
    pivot_bars_ohlc,
    wide_to_signals,
)
from engine.strategies.base import register_strategy
from features.indicators import atr, donchian


@dataclass(frozen=True, slots=True)
class DonchianTurtleStrategy:
    """Classic Turtle 20-day breakout / 10-day exit with 2N ATR stop & ATR risk sizing.

    - Long entry: ``close > previous 20-day high`` (shifted by 1 bar).
    - Long exit: ``close < previous 10-day low`` OR ``close <= entry_open - 2 * N`` (``N = ATR20``).
    - Optional mirrored short rules (``allow_short=False`` by default).
    - Sizing: ``atr_risk(risk_per_trade=0.01, n_atr=2.0)`` captured at entry and capped at
      ``max_gross``.
    """

    name: str = "donchian_turtle"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    entry_window: int = 20
    exit_window: int = 10
    atr_period: int = 20
    stop_atr_mult: float = 2.0
    allow_short: bool = False
    risk_per_trade: float = 0.01
    n_atr: float = 2.0
    max_symbol_weight: float = 0.25
    max_gross: float = 1.0
    rebalance_mode: Literal["always", "entry_exit"] = "entry_exit"
    membership_by_date: Callable[[date], frozenset[str]] | None = None

    @classmethod
    def from_yaml(cls, *, config_dir: Path | None = None) -> DonchianTurtleStrategy:
        """Instantiate from ``config/strategies.yaml``."""
        cfg = load_strategy_config("donchian_turtle", config_dir=config_dir)
        sizing_cfg = cfg.get("sizing", {}) if isinstance(cfg.get("sizing"), dict) else {}
        return cls(
            version=str(cfg.get("version", "1.0")),
            entry_window=int(cfg.get("entry_window", 20)),
            exit_window=int(cfg.get("exit_window", 10)),
            atr_period=int(cfg.get("atr_period", 20)),
            stop_atr_mult=float(cfg.get("stop_atr_mult", 2.0)),
            allow_short=bool(cfg.get("allow_short", False)),
            risk_per_trade=float(sizing_cfg.get("risk_per_trade", 0.01)),
            n_atr=float(sizing_cfg.get("n_atr", 2.0)),
        )

    def required_features(self) -> list[str]:
        """Return precomputed v1 feature names when using default parameters."""
        if self.entry_window == 20 and self.exit_window == 10 and self.atr_period == 20:
            return [
                "donchian_high_20",
                "donchian_low_20",
                "donchian_high_10",
                "donchian_low_10",
                "atr_20",
            ]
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

        eh_col = f"donchian_high_{self.entry_window}"
        el_col = f"donchian_low_{self.entry_window}"
        xh_col = f"donchian_high_{self.exit_window}"
        xl_col = f"donchian_low_{self.exit_window}"
        atr_col = f"atr_{self.atr_period}"

        # Shift trailing Donchian channels by 1 bar so comparisons are vs PREVIOUS window
        prev_high_entry = extract_feature_wide(
            bars_norm,
            feats,
            eh_col,
            timestamps,
            symbols,
            fallback=lambda b: donchian(b, windows=(self.entry_window,))[eh_col],
        ).shift(1)
        prev_low_entry = extract_feature_wide(
            bars_norm,
            feats,
            el_col,
            timestamps,
            symbols,
            fallback=lambda b: donchian(b, windows=(self.entry_window,))[el_col],
        ).shift(1)
        prev_high_exit = extract_feature_wide(
            bars_norm,
            feats,
            xh_col,
            timestamps,
            symbols,
            fallback=lambda b: donchian(b, windows=(self.exit_window,))[xh_col],
        ).shift(1)
        prev_low_exit = extract_feature_wide(
            bars_norm,
            feats,
            xl_col,
            timestamps,
            symbols,
            fallback=lambda b: donchian(b, windows=(self.exit_window,))[xl_col],
        ).shift(1)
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
        phe_arr = prev_high_entry.to_numpy(dtype="float64")
        ple_arr = prev_low_entry.to_numpy(dtype="float64")
        phx_arr = prev_high_exit.to_numpy(dtype="float64")
        plx_arr = prev_low_exit.to_numpy(dtype="float64")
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

        per_sym_cap = self.max_gross if n_syms == 1 else self.max_symbol_weight
        sizer = atr_risk(
            risk_per_trade=self.risk_per_trade, n_atr=self.n_atr, max_weight=per_sym_cap
        )

        side_arr = np.zeros((n_bars, n_syms), dtype="int8")
        raw_w = np.zeros((n_bars, n_syms), dtype="float64")

        for s in range(n_syms):
            state = 0
            just_entered = False
            entry_price = 0.0
            stop_price = 0.0
            entry_n = 0.0
            entry_weight = 0.0

            for t in range(n_bars):
                cl = close_arr[t, s]
                op = open_arr[t, s]
                phe = phe_arr[t, s]
                ple = ple_arr[t, s]
                phx = phx_arr[t, s]
                plx = plx_arr[t, s]
                n_val = atr_arr[t, s]

                if not member_arr[t, s]:
                    # Never open outside universe; force exit if removed/delisted
                    state = 0
                    just_entered = False
                    entry_weight = 0.0
                    side_arr[t, s] = 0
                    raw_w[t, s] = 0.0
                    continue

                if not np.isfinite(cl):
                    side_arr[t, s] = state
                    raw_w[t, s] = entry_weight if state != 0 else 0.0
                    continue

                if state == 0:
                    if np.isfinite(phe) and np.isfinite(n_val) and n_val > 0.0 and cl > phe:
                        state = 1
                        just_entered = True
                        entry_n = n_val
                        entry_weight = sizer(cl, n_val)
                    elif (
                        self.allow_short
                        and np.isfinite(ple)
                        and np.isfinite(n_val)
                        and n_val > 0.0
                        and cl < ple
                    ):
                        state = -1
                        just_entered = True
                        entry_n = n_val
                        entry_weight = sizer(cl, n_val)
                elif state == 1:
                    if just_entered:
                        entry_price = op if (np.isfinite(op) and op > 0.0) else cl
                        stop_price = entry_price - self.stop_atr_mult * entry_n
                        just_entered = False
                    hit_exit = (np.isfinite(plx) and cl < plx) or (cl <= stop_price)
                    if hit_exit:
                        if (
                            self.allow_short
                            and np.isfinite(ple)
                            and np.isfinite(n_val)
                            and n_val > 0.0
                            and cl < ple
                        ):
                            state = -1
                            just_entered = True
                            entry_n = n_val
                            entry_weight = sizer(cl, n_val)
                        else:
                            state = 0
                            entry_weight = 0.0
                else:  # state == -1
                    if just_entered:
                        entry_price = op if (np.isfinite(op) and op > 0.0) else cl
                        stop_price = entry_price + self.stop_atr_mult * entry_n
                        just_entered = False
                    hit_exit = (np.isfinite(phx) and cl > phx) or (cl >= stop_price)
                    if hit_exit:
                        if np.isfinite(phe) and np.isfinite(n_val) and n_val > 0.0 and cl > phe:
                            state = 1
                            just_entered = True
                            entry_n = n_val
                            entry_weight = sizer(cl, n_val)
                        else:
                            state = 0
                            entry_weight = 0.0

                side_arr[t, s] = state
                raw_w[t, s] = entry_weight if state != 0 else 0.0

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
        """Return signed ATR-risk-sized wide ``(ts x symbol)`` portfolio weights."""
        side_w, strength_w = self._compute_wide_state_and_weights(bars, feats)
        return (side_w.astype("float64") * strength_w).astype("float64")


register_strategy(DonchianTurtleStrategy.from_yaml(), overwrite=True)
