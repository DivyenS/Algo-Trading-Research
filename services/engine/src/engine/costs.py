"""Transaction cost and short-borrow model (``config/costs.yaml``).

Do NOT weaken cost assumptions to improve backtest results (no-weakening rule).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from common.config import load_yaml_config


@dataclass(frozen=True, slots=True)
class CostConfig:
    """Serializable configuration for transaction and borrow costs."""

    commission_bps: float = 0.0
    half_spread_spy_qqq_bps: float = 1.0
    spy_qqq_symbols: tuple[str, ...] = ("SPY", "QQQ")
    half_spread_etf_and_megacap_bps: float = 2.0
    megacap_threshold_usd: float = 200_000_000_000.0
    half_spread_default_bps: float = 5.0
    slippage_base_bps: float = 1.0
    slippage_impact_bps_per_adv_frac: float = 10.0
    short_borrow_annual_rate: float = 0.005
    intraday_half_spread_multiplier: float = 2.0
    trading_days_per_year: int = 252

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary matching ``config/costs.yaml``."""
        return {
            "commission_bps": self.commission_bps,
            "half_spread_bps": {
                "spy_qqq": self.half_spread_spy_qqq_bps,
                "spy_qqq_symbols": list(self.spy_qqq_symbols),
                "etf_and_megacap": self.half_spread_etf_and_megacap_bps,
                "megacap_threshold_usd": self.megacap_threshold_usd,
                "default": self.half_spread_default_bps,
            },
            "slippage": {
                "base_bps": self.slippage_base_bps,
                "impact_bps_per_adv_frac": self.slippage_impact_bps_per_adv_frac,
            },
            "short_borrow_annual_rate": self.short_borrow_annual_rate,
            "intraday_half_spread_multiplier": self.intraday_half_spread_multiplier,
            "trading_days_per_year": self.trading_days_per_year,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CostConfig:
        """Deserialize from a ``costs.yaml`` or stored ``backtest_runs.cost_config`` dict."""
        hs = raw.get("half_spread_bps", {})
        sl = raw.get("slippage", {})
        spy_qqq = tuple(
            str(s).strip().upper() for s in hs.get("spy_qqq_symbols", ["SPY", "QQQ"]) if s
        )
        return cls(
            commission_bps=float(raw.get("commission_bps", 0.0)),
            half_spread_spy_qqq_bps=float(hs.get("spy_qqq", 1.0)),
            spy_qqq_symbols=spy_qqq,
            half_spread_etf_and_megacap_bps=float(hs.get("etf_and_megacap", 2.0)),
            megacap_threshold_usd=float(hs.get("megacap_threshold_usd", 200_000_000_000.0)),
            half_spread_default_bps=float(hs.get("default", 5.0)),
            slippage_base_bps=float(sl.get("base_bps", 1.0)),
            slippage_impact_bps_per_adv_frac=float(sl.get("impact_bps_per_adv_frac", 10.0)),
            short_borrow_annual_rate=float(raw.get("short_borrow_annual_rate", 0.005)),
            intraday_half_spread_multiplier=float(raw.get("intraday_half_spread_multiplier", 2.0)),
            trading_days_per_year=int(raw.get("trading_days_per_year", 252)),
        )

    @classmethod
    def from_yaml(cls, config_dir: Path | None = None) -> CostConfig:
        """Load cost assumptions from ``config/costs.yaml``."""
        raw = load_yaml_config("costs.yaml", config_dir=config_dir)
        return cls.from_dict(raw)


@dataclass(frozen=True, slots=True)
class TradeCostBreakdown:
    """Itemised one-way transaction cost breakdown in USD and basis points."""

    commission: float
    spread_cost: float
    slippage_cost: float
    total_cost: float
    total_bps: float


class CostModel:
    """Transaction cost & short borrow calculator."""

    def __init__(
        self,
        config: CostConfig | None = None,
        *,
        etf_symbols: Sequence[str] | None = None,
        market_caps_usd: Mapping[str, float] | None = None,
    ) -> None:
        self.config = config or CostConfig()
        self._spy_qqq = frozenset(s.strip().upper() for s in self.config.spy_qqq_symbols)
        self._etfs = frozenset(s.strip().upper() for s in (etf_symbols or ()))
        self._market_caps = {
            k.strip().upper(): float(v) for k, v in (market_caps_usd or {}).items()
        }

    @classmethod
    def from_yaml(
        cls,
        config_dir: Path | None = None,
        *,
        market_caps_usd: Mapping[str, float] | None = None,
    ) -> CostModel:
        """Construct ``CostModel`` from ``config/costs.yaml`` and ``config/universe.yaml``."""
        cfg = CostConfig.from_yaml(config_dir=config_dir)
        universe = load_yaml_config("universe.yaml", config_dir=config_dir)
        etfs = [str(s).strip().upper() for s in universe.get("etfs", [])]
        return cls(cfg, etf_symbols=etfs, market_caps_usd=market_caps_usd)

    def half_spread_bps(self, symbol: str, *, is_intraday: bool = False) -> float:
        """Return effective half-spread in basis points for ``symbol``.

        Doubles half-spread when ``is_intraday=True``.
        """
        sym = symbol.strip().upper()
        if sym in self._spy_qqq:
            base = self.config.half_spread_spy_qqq_bps
        elif (
            sym in self._etfs or self._market_caps.get(sym, 0.0) > self.config.megacap_threshold_usd
        ):
            base = self.config.half_spread_etf_and_megacap_bps
        else:
            base = self.config.half_spread_default_bps

        if is_intraday:
            return base * self.config.intraday_half_spread_multiplier
        return base

    def half_spread_bps_array(
        self, symbols: Sequence[str], *, is_intraday: bool = False
    ) -> np.ndarray:
        """Return a float64 array of half-spread bps aligned to ``symbols``."""
        return np.array(
            [self.half_spread_bps(sym, is_intraday=is_intraday) for sym in symbols],
            dtype="float64",
        )

    def slippage_bps(self, order_notional: float, adv20_notional: float) -> float:
        """Return one-way slippage in bps: ``base + impact * (|order_notional| / ADV20)``."""
        notional = abs(float(order_notional))
        if notional <= 0.0:
            return 0.0
        adv = float(adv20_notional)
        if math.isfinite(adv) and adv > 0.0:
            impact = self.config.slippage_impact_bps_per_adv_frac * (notional / adv)
        else:
            impact = 0.0
        return self.config.slippage_base_bps + impact

    def trade_cost(
        self,
        symbol: str,
        order_notional: float,
        adv20_notional: float,
        *,
        is_intraday: bool = False,
    ) -> TradeCostBreakdown:
        """Compute itemised one-way trade cost in USD for a single order."""
        notional = abs(float(order_notional))
        if notional <= 0.0:
            return TradeCostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0)

        comm_bps = self.config.commission_bps
        sprd_bps = self.half_spread_bps(symbol, is_intraday=is_intraday)
        slip_bps = self.slippage_bps(notional, adv20_notional)

        commission = notional * (comm_bps / 10_000.0)
        spread_cost = notional * (sprd_bps / 10_000.0)
        slippage_cost = notional * (slip_bps / 10_000.0)
        total_bps = comm_bps + sprd_bps + slip_bps
        return TradeCostBreakdown(
            commission=commission,
            spread_cost=spread_cost,
            slippage_cost=slippage_cost,
            total_cost=commission + spread_cost + slippage_cost,
            total_bps=total_bps,
        )

    def daily_borrow_cost(self, signed_market_value: float) -> float:
        """Return one trading day of short borrow cost in USD (0 for long/flat)."""
        val = float(signed_market_value)
        if val >= 0.0 or not math.isfinite(val):
            return 0.0
        return abs(val) * (
            self.config.short_borrow_annual_rate / float(self.config.trading_days_per_year)
        )
