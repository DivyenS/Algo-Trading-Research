"""Position-sizing methods.

Implements:
- ``vol_target(target_ann_vol=0.10)``
- ``atr_risk(risk_per_trade=0.01, n_atr=2)``
- ``fractional_kelly(f=0.25)``
- ``martingale(base, max_doublings=3)``
- ``anti_martingale(base, step=0.5, max_steps=3)``
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
import pandas as pd


def _validate_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _validate_non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _clip_weight_scalar(weight: float, max_weight: float | None) -> float:
    if not math.isfinite(weight) or weight <= 0.0:
        return 0.0
    if max_weight is not None:
        return min(weight, max_weight)
    return weight


@dataclass(frozen=True, slots=True)
class VolTargetSizer:
    """Volatility-targeting position sizer: ``weight = target_ann_vol / ann_vol``."""

    target_ann_vol: float = 0.10
    max_weight: float | None = None
    min_vol: float = 1e-6

    def __post_init__(self) -> None:
        _validate_positive("target_ann_vol", self.target_ann_vol)
        _validate_positive("min_vol", self.min_vol)
        if self.max_weight is not None:
            _validate_positive("max_weight", self.max_weight)

    @overload
    def __call__(self, ann_vol: float) -> float: ...

    @overload
    def __call__(self, ann_vol: pd.Series) -> pd.Series: ...

    def __call__(self, ann_vol: float | pd.Series) -> float | pd.Series:
        """Compute position weight(s) targeting ``target_ann_vol``."""
        if isinstance(ann_vol, pd.Series):
            arr = ann_vol.to_numpy(dtype="float64", copy=False)
            valid = np.isfinite(arr) & (arr > 0.0)
            denom = np.where(valid, np.maximum(arr, self.min_vol), 1.0)
            weights = np.where(valid, self.target_ann_vol / denom, 0.0)
            if self.max_weight is not None:
                weights = np.minimum(weights, self.max_weight)
            return pd.Series(weights, index=ann_vol.index, name=ann_vol.name, dtype="float64")

        val = float(ann_vol)
        if not math.isfinite(val) or val <= 0.0:
            return 0.0
        raw = self.target_ann_vol / max(val, self.min_vol)
        return _clip_weight_scalar(raw, self.max_weight)


@dataclass(frozen=True, slots=True)
class AtrRiskSizer:
    """ATR-stop risk sizer: risk ``risk_per_trade`` of equity across an ``n_atr * ATR`` stop."""

    risk_per_trade: float = 0.01
    n_atr: float = 2.0
    max_weight: float | None = None

    def __post_init__(self) -> None:
        _validate_positive("risk_per_trade", self.risk_per_trade)
        _validate_positive("n_atr", self.n_atr)
        if self.max_weight is not None:
            _validate_positive("max_weight", self.max_weight)

    @overload
    def __call__(self, price: float, atr: float) -> float: ...

    @overload
    def __call__(self, price: pd.Series, atr: pd.Series) -> pd.Series: ...

    def __call__(self, price: float | pd.Series, atr: float | pd.Series) -> float | pd.Series:
        """Compute position weight ``(risk_per_trade * price) / (n_atr * atr)``."""
        if isinstance(price, pd.Series) and isinstance(atr, pd.Series):
            aligned_price, aligned_atr = price.align(atr, join="inner")
            p_arr = aligned_price.to_numpy(dtype="float64", copy=False)
            a_arr = aligned_atr.to_numpy(dtype="float64", copy=False)
            valid = np.isfinite(p_arr) & np.isfinite(a_arr) & (p_arr > 0.0) & (a_arr > 0.0)
            denom = np.where(valid, self.n_atr * a_arr, 1.0)
            weights = np.where(valid, (self.risk_per_trade * p_arr) / denom, 0.0)
            if self.max_weight is not None:
                weights = np.minimum(weights, self.max_weight)
            return pd.Series(weights, index=aligned_price.index, dtype="float64")

        if isinstance(price, pd.Series) or isinstance(atr, pd.Series):
            raise TypeError("price and atr must both be scalars or both be pandas Series")

        p_val = float(price)
        a_val = float(atr)
        if not (math.isfinite(p_val) and math.isfinite(a_val) and p_val > 0.0 and a_val > 0.0):
            return 0.0
        raw = (self.risk_per_trade * p_val) / (self.n_atr * a_val)
        return _clip_weight_scalar(raw, self.max_weight)

    def shares(self, equity: float, price: float, atr: float) -> float:
        """Compute number of shares corresponding to the ATR risk weight."""
        if not (math.isfinite(equity) and equity > 0.0 and math.isfinite(price) and price > 0.0):
            return 0.0
        weight = self(price, atr)
        return (equity * weight) / price


@dataclass(frozen=True, slots=True)
class FractionalKellySizer:
    """Fractional Kelly criterion sizer (binary or continuous mean/variance form)."""

    f: float = 0.25
    max_weight: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.f) or self.f <= 0.0 or self.f > 1.0:
            raise ValueError(f"Kelly fraction f must be in (0, 1], got {self.f!r}")
        if self.max_weight is not None:
            _validate_positive("max_weight", self.max_weight)

    def __call__(self, win_prob: float, payoff_ratio: float) -> float:
        """Compute binary fractional Kelly weight ``f * (p - (1 - p) / b)`` floored at 0.

        Args:
            win_prob: Probability of a winning trade in ``[0, 1]``.
            payoff_ratio: Ratio ``avg_win / abs(avg_loss)`` (must be ``> 0``).
        """
        p = float(win_prob)
        b = float(payoff_ratio)
        if not (math.isfinite(p) and math.isfinite(b) and 0.0 <= p <= 1.0 and b > 0.0):
            return 0.0
        full_kelly = p - (1.0 - p) / b
        if full_kelly <= 0.0:
            return 0.0
        return _clip_weight_scalar(self.f * full_kelly, self.max_weight)

    def from_win_loss(self, win_prob: float, avg_win: float, avg_loss: float) -> float:
        """Compute binary fractional Kelly from ``(win_prob, avg_win, avg_loss)``."""
        loss_mag = abs(float(avg_loss))
        win_mag = float(avg_win)
        if not (
            math.isfinite(win_mag) and math.isfinite(loss_mag) and win_mag > 0 and loss_mag > 0
        ):
            return 0.0
        return self(win_prob, win_mag / loss_mag)

    def from_moments(self, mean_return: float, variance: float) -> float:
        """Compute continuous Gaussian fractional Kelly weight ``f * (mu / sigma^2)``."""
        mu = float(mean_return)
        var = float(variance)
        if not (math.isfinite(mu) and math.isfinite(var) and var > 0.0 and mu > 0.0):
            return 0.0
        return _clip_weight_scalar(self.f * (mu / var), self.max_weight)


@dataclass(frozen=True, slots=True)
class MartingaleSizer:
    """Capped martingale sizer: doubles size after consecutive losses up to ``max_doublings``.

    ``size = base * (2 ** min(max(0, consecutive_losses), max_doublings))``
    """

    base: float
    max_doublings: int = 3
    max_weight: float | None = None

    def __post_init__(self) -> None:
        _validate_positive("base", self.base)
        if self.max_doublings < 0:
            raise ValueError(f"max_doublings must be >= 0, got {self.max_doublings!r}")
        if self.max_weight is not None:
            _validate_positive("max_weight", self.max_weight)

    @property
    def max_size(self) -> float:
        """Maximum allowed position size under ``max_doublings`` (and optional ``max_weight``)."""
        capped = self.base * float(2**self.max_doublings)
        return _clip_weight_scalar(capped, self.max_weight)

    def __call__(self, consecutive_losses: int) -> float:
        """Return position size given current ``consecutive_losses`` count."""
        doublings = min(max(0, int(consecutive_losses)), self.max_doublings)
        raw = self.base * float(2**doublings)
        return _clip_weight_scalar(raw, self.max_weight)

    def size_sequence(self, prior_pnls: Iterable[float]) -> list[float]:
        """Compute sequential trade sizes given realized PnLs of each trade.

        Trade ``k`` is sized from outcomes ``0 .. k-1`` (point-in-time).
        A loss (``pnl < 0``) increments the consecutive-loss streak; a win (``pnl > 0``)
        resets the streak to 0; a breakeven (``pnl == 0``) leaves the streak unchanged.
        """
        sizes: list[float] = []
        losses = 0
        for pnl in prior_pnls:
            sizes.append(self(losses))
            if pnl < 0.0:
                losses = min(losses + 1, self.max_doublings)
            elif pnl > 0.0:
                losses = 0
        return sizes


@dataclass(frozen=True, slots=True)
class AntiMartingaleSizer:
    """Capped anti-martingale sizer: increases size by ``step * base`` per consecutive win.

    ``size = base * (1 + step * min(max(0, consecutive_wins), max_steps))``
    """

    base: float
    step: float = 0.5
    max_steps: int = 3
    max_weight: float | None = None

    def __post_init__(self) -> None:
        _validate_positive("base", self.base)
        _validate_non_negative("step", self.step)
        if self.max_steps < 0:
            raise ValueError(f"max_steps must be >= 0, got {self.max_steps!r}")
        if self.max_weight is not None:
            _validate_positive("max_weight", self.max_weight)

    @property
    def max_size(self) -> float:
        """Maximum allowed position size under ``max_steps`` (and optional ``max_weight``)."""
        capped = self.base * (1.0 + self.step * float(self.max_steps))
        return _clip_weight_scalar(capped, self.max_weight)

    def __call__(self, consecutive_wins: int) -> float:
        """Return position size given current ``consecutive_wins`` count."""
        steps = min(max(0, int(consecutive_wins)), self.max_steps)
        raw = self.base * (1.0 + self.step * float(steps))
        return _clip_weight_scalar(raw, self.max_weight)

    def size_sequence(self, prior_pnls: Iterable[float]) -> list[float]:
        """Compute sequential trade sizes given realized PnLs of each trade.

        Trade ``k`` is sized from outcomes ``0 .. k-1`` (point-in-time).
        A win (``pnl > 0``) increments the consecutive-win streak up to ``max_steps``;
        a loss (``pnl < 0``) resets the streak to 0.
        """
        sizes: list[float] = []
        wins = 0
        for pnl in prior_pnls:
            sizes.append(self(wins))
            if pnl > 0.0:
                wins = min(wins + 1, self.max_steps)
            elif pnl < 0.0:
                wins = 0
        return sizes


def vol_target(
    target_ann_vol: float = 0.10,
    *,
    max_weight: float | None = None,
    min_vol: float = 1e-6,
) -> VolTargetSizer:
    """Create a volatility-targeting position sizer."""
    return VolTargetSizer(target_ann_vol=target_ann_vol, max_weight=max_weight, min_vol=min_vol)


def atr_risk(
    risk_per_trade: float = 0.01,
    n_atr: float = 2.0,
    *,
    max_weight: float | None = None,
) -> AtrRiskSizer:
    """Create an ATR-stop risk position sizer."""
    return AtrRiskSizer(risk_per_trade=risk_per_trade, n_atr=n_atr, max_weight=max_weight)


def fractional_kelly(
    f: float = 0.25,
    *,
    max_weight: float | None = None,
) -> FractionalKellySizer:
    """Create a fractional Kelly position sizer."""
    return FractionalKellySizer(f=f, max_weight=max_weight)


def martingale(
    base: float,
    max_doublings: int = 3,
    *,
    max_weight: float | None = None,
) -> MartingaleSizer:
    """Create a capped martingale position sizer."""
    return MartingaleSizer(base=base, max_doublings=max_doublings, max_weight=max_weight)


def anti_martingale(
    base: float,
    step: float = 0.5,
    max_steps: int = 3,
    *,
    max_weight: float | None = None,
) -> AntiMartingaleSizer:
    """Create a capped anti-martingale position sizer."""
    return AntiMartingaleSizer(base=base, step=step, max_steps=max_steps, max_weight=max_weight)


def build_sizer_from_config(
    cfg: Mapping[str, Any],
) -> VolTargetSizer | AtrRiskSizer | FractionalKellySizer | MartingaleSizer | AntiMartingaleSizer:
    """Instantiate a position sizer from a YAML strategy ``sizing`` mapping."""
    method = str(cfg.get("method", "")).strip().lower()
    raw_max = cfg.get("max_weight")
    max_weight = float(raw_max) if raw_max else None
    if method == "vol_target":
        return vol_target(
            target_ann_vol=float(cfg.get("target_ann_vol", 0.10)),
            max_weight=max_weight,
        )
    if method == "atr_risk":
        return atr_risk(
            risk_per_trade=float(cfg.get("risk_per_trade", 0.01)),
            n_atr=float(cfg.get("n_atr", 2.0)),
            max_weight=max_weight,
        )
    if method == "fractional_kelly":
        return fractional_kelly(
            f=float(cfg.get("f", 0.25)),
            max_weight=max_weight,
        )
    if method == "martingale":
        return martingale(
            base=float(cfg.get("base", 0.02)),
            max_doublings=int(cfg.get("max_doublings", 3)),
            max_weight=max_weight,
        )
    if method == "anti_martingale":
        return anti_martingale(
            base=float(cfg.get("base", 0.02)),
            step=float(cfg.get("step", 0.5)),
            max_steps=int(cfg.get("max_steps", 3)),
            max_weight=max_weight,
        )
    raise ValueError(f"Unsupported sizing method: {method!r}")
