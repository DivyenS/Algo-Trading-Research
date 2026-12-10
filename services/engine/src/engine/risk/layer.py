"""Portfolio risk controls, drawdown pause switch, and pre-recommendation checks.

Every failed check blocks or clamps the target recommendation and records an auditable
entry for ``decision_log``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import Engine, text

from common.config import load_yaml_config
from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import DecisionLog
from common.time_utils import ensure_utc

logger = get_logger("engine.risk")


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Serializable risk limits loaded from ``config/risk.yaml``."""

    max_gross_exposure: float = 1.5
    max_net_exposure: float = 1.0
    max_symbol_weight: float = 0.10
    max_sector_weight: float = 0.30
    halve_exposure_at: float = -0.10
    pause_entries_at: float = -0.20
    max_data_staleness_sessions: int = 1
    max_price_deviation_from_last_close: float = 0.15
    require_symbol_active: bool = True

    def __post_init__(self) -> None:
        if self.max_gross_exposure <= 0.0:
            raise ValueError("max_gross_exposure must be > 0")
        if self.max_net_exposure <= 0.0:
            raise ValueError("max_net_exposure must be > 0")
        if self.max_symbol_weight <= 0.0:
            raise ValueError("max_symbol_weight must be > 0")
        if self.max_sector_weight <= 0.0:
            raise ValueError("max_sector_weight must be > 0")
        if self.halve_exposure_at >= 0.0 or self.pause_entries_at >= 0.0:
            raise ValueError("drawdown thresholds must be negative (e.g. -0.10, -0.20)")
        if self.pause_entries_at > self.halve_exposure_at:
            raise ValueError("pause_entries_at must be <= halve_exposure_at")
        if self.max_data_staleness_sessions < 0:
            raise ValueError("max_data_staleness_sessions must be >= 0")
        if self.max_price_deviation_from_last_close <= 0.0:
            raise ValueError("max_price_deviation_from_last_close must be > 0")

    @classmethod
    def from_yaml(cls, config_dir: Path | None = None) -> RiskConfig:
        """Load risk limits from ``config/risk.yaml``."""
        raw = load_yaml_config("risk.yaml", config_dir=config_dir)
        exp = raw.get("exposure", {})
        dd = raw.get("drawdown_pause_switch", {})
        pre = raw.get("pre_recommendation", {})
        return cls(
            max_gross_exposure=float(exp.get("max_gross_exposure", 1.5)),
            max_net_exposure=float(exp.get("max_net_exposure", 1.0)),
            max_symbol_weight=float(exp.get("max_symbol_weight", 0.10)),
            max_sector_weight=float(exp.get("max_sector_weight", 0.30)),
            halve_exposure_at=float(dd.get("halve_exposure_at", -0.10)),
            pause_entries_at=float(dd.get("pause_entries_at", -0.20)),
            max_data_staleness_sessions=int(pre.get("max_data_staleness_sessions", 1)),
            max_price_deviation_from_last_close=float(
                pre.get("max_price_deviation_from_last_close", 0.15)
            ),
            require_symbol_active=bool(pre.get("require_symbol_active", True)),
        )


@dataclass(frozen=True, slots=True)
class SymbolMarketState:
    """Point-in-time market metadata used by pre-recommendation risk checks."""

    symbol: str
    active: bool = True
    sessions_stale: int = 0
    current_price: float | None = None
    last_close: float | None = None
    sector: str = "Unknown"


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """Auditable per-symbol risk evaluation result mapped to ``decision_log``."""

    ts: datetime
    symbol: str
    action: Literal["approved", "adjusted", "blocked"]
    requested_weight: float
    approved_weight: float
    passed: bool
    failed_rules: tuple[str, ...]
    checks: dict[str, Any] = field(default_factory=dict)
    strategy_inputs: dict[str, Any] = field(default_factory=dict)
    meta_prob: float | None = None
    regime: dict[str, Any] | None = None
    llm_refs: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class RiskEvaluationResult:
    """Aggregated portfolio-level output of ``RiskLayer.evaluate``."""

    ts: datetime
    approved_weights: dict[str, float]
    decisions: tuple[RiskDecision, ...]
    blocked_symbols: tuple[str, ...]
    entries_paused: bool
    drawdown_scale: float
    gross_exposure: float
    net_exposure: float

    @property
    def failed_decisions(self) -> tuple[RiskDecision, ...]:
        """Decisions that were blocked or adjusted by one or more risk rules."""
        return tuple(d for d in self.decisions if not d.passed)


class RiskLayer:
    """Enforces all pre-recommendation, drawdown, and exposure constraints."""

    def __init__(
        self,
        config: RiskConfig | None = None,
        *,
        sector_map: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config or RiskConfig()
        self._sector_map: dict[str, str] = {
            k.strip().upper(): str(v) for k, v in (sector_map or {}).items()
        }

    @classmethod
    def from_yaml(cls, config_dir: Path | None = None) -> RiskLayer:
        """Instantiate ``RiskLayer`` from ``config/risk.yaml`` and ``config/universe.yaml``."""
        cfg = RiskConfig.from_yaml(config_dir=config_dir)
        universe = load_yaml_config("universe.yaml", config_dir=config_dir)
        s_map: dict[str, str] = {}
        for sector, syms in universe.get("sectors", {}).items():
            for raw in syms:
                s_map[str(raw).strip().upper()] = str(sector)
        for raw_etf in universe.get("etfs", []):
            s_map.setdefault(str(raw_etf).strip().upper(), "ETF")
        return cls(cfg, sector_map=s_map)

    @classmethod
    def from_db(cls, engine: Engine, *, config_dir: Path | None = None) -> RiskLayer:
        """Instantiate ``RiskLayer`` using SEC SIC sectors stored in the DB ``securities`` table.

        Unmapped or null sectors default to ``"Unknown"`` (still subject to the 30% sector cap).
        """
        cfg = RiskConfig.from_yaml(config_dir=config_dir)
        s_map: dict[str, str] = {}
        with engine.connect() as conn:
            rows = conn.execute(text("SELECT symbol, sector, asset_type FROM securities")).all()
        for sym_raw, sec_raw, asset_type_raw in rows:
            sym = str(sym_raw).strip().upper()
            asset_type = str(asset_type_raw or "stock").strip().lower()
            if asset_type == "etf":
                s_map[sym] = "ETF"
            else:
                sec = str(sec_raw).strip() if sec_raw else "Unknown"
                s_map[sym] = sec or "Unknown"
        return cls(cfg, sector_map=s_map)

    def _sector_for(self, symbol: str, state: SymbolMarketState | None) -> str:
        if state is not None and state.sector and state.sector != "Unknown":
            return state.sector
        return self._sector_map.get(symbol, "Unknown")

    def evaluate(
        self,
        *,
        ts: datetime,
        target_weights: Mapping[str, float],
        current_weights: Mapping[str, float] | None = None,
        market_states: Mapping[str, SymbolMarketState] | None = None,
        current_drawdown: float = 0.0,
        manual_entries_paused: bool = False,
        strategy_inputs: Mapping[str, Mapping[str, Any]] | None = None,
        regime: Mapping[str, Any] | None = None,
        meta_probs: Mapping[str, float] | None = None,
    ) -> RiskEvaluationResult:
        """Evaluate all risk checks and return approved target weights + audit decisions.

        Rule evaluation order:
        1. Pre-recommendation per-symbol gates (active, staleness <= 1 session, price within ±15%).
           Failures block the recommendation (holding existing weight or 0 if flat).
        2. Drawdown pause switch (``-20%`` pauses new entries; ``-10%`` halves exposure) +
           manual ``entries_paused`` flag.
        3. Exposure caps: ``max_symbol_weight (10%)`` -> ``max_sector_weight (30%)`` ->
           ``max_gross_exposure (1.5)`` -> ``max_net_exposure (1.0)`` (dominant-side scale).
        """
        ts_utc = ensure_utc(ts)
        cfg = self.config
        curr_map = {k.strip().upper(): float(v) for k, v in (current_weights or {}).items()}
        req_map = {k.strip().upper(): float(v) for k, v in target_weights.items()}
        state_map = {k.strip().upper(): v for k, v in (market_states or {}).items()}
        strat_in = {k.strip().upper(): dict(v) for k, v in (strategy_inputs or {}).items()}
        meta_map = {k.strip().upper(): float(v) for k, v in (meta_probs or {}).items()}

        all_syms = sorted(set(req_map.keys()) | set(curr_map.keys()))
        working: dict[str, float] = {}
        failed_by_sym: dict[str, list[str]] = {s: [] for s in all_syms}
        checks_by_sym: dict[str, dict[str, Any]] = {s: {} for s in all_syms}
        blocked_syms: set[str] = set()

        # ------------------------------------------------------------------
        # Pre-recommendation hard checks (per symbol)
        # ------------------------------------------------------------------
        for sym in all_syms:
            req_w = req_map.get(sym, 0.0)
            cur_w = curr_map.get(sym, 0.0)
            st = state_map.get(sym)

            if not math.isfinite(req_w):
                failed_by_sym[sym].append("invalid_target_weight")
                checks_by_sym[sym]["invalid_target_weight"] = {"requested": str(req_w)}
                blocked_syms.add(sym)
                working[sym] = cur_w
                continue

            # Only run pre-recommendation market checks when recommending a non-zero action
            is_trade_or_hold = abs(req_w) > 1e-12 or abs(req_w - cur_w) > 1e-12
            sym_blocked = False

            if is_trade_or_hold and st is not None:
                # 1a. Symbol active / valid
                if cfg.require_symbol_active and not st.active:
                    failed_by_sym[sym].append("symbol_inactive")
                    checks_by_sym[sym]["symbol_active"] = {"passed": False, "active": st.active}
                    sym_blocked = True
                else:
                    checks_by_sym[sym]["symbol_active"] = {"passed": True, "active": st.active}

                # 1b. Data freshness (<= 1 session old)
                if st.sessions_stale > cfg.max_data_staleness_sessions:
                    failed_by_sym[sym].append("stale_data")
                    checks_by_sym[sym]["data_freshness"] = {
                        "passed": False,
                        "sessions_stale": st.sessions_stale,
                        "limit": cfg.max_data_staleness_sessions,
                    }
                    sym_blocked = True
                else:
                    checks_by_sym[sym]["data_freshness"] = {
                        "passed": True,
                        "sessions_stale": st.sessions_stale,
                    }

                # 1c. Price within ±15% of last close
                if st.current_price is not None and st.last_close is not None:
                    if (
                        not math.isfinite(st.current_price)
                        or not math.isfinite(st.last_close)
                        or st.current_price <= 0.0
                        or st.last_close <= 0.0
                    ):
                        failed_by_sym[sym].append("price_deviation")
                        checks_by_sym[sym]["price_deviation"] = {
                            "passed": False,
                            "current_price": st.current_price,
                            "last_close": st.last_close,
                        }
                        sym_blocked = True
                    else:
                        dev = abs(st.current_price - st.last_close) / st.last_close
                        if dev > cfg.max_price_deviation_from_last_close:
                            failed_by_sym[sym].append("price_deviation")
                            checks_by_sym[sym]["price_deviation"] = {
                                "passed": False,
                                "deviation": dev,
                                "limit": cfg.max_price_deviation_from_last_close,
                            }
                            sym_blocked = True
                        else:
                            checks_by_sym[sym]["price_deviation"] = {
                                "passed": True,
                                "deviation": dev,
                            }
            elif (
                is_trade_or_hold
                and st is None
                and cfg.require_symbol_active
                and market_states is not None
            ):
                # Caller provided an active universe map, and symbol is missing from it!
                failed_by_sym[sym].append("symbol_unknown")
                checks_by_sym[sym]["symbol_active"] = {"passed": False, "reason": "not_in_universe"}
                sym_blocked = True

            if sym_blocked:
                blocked_syms.add(sym)
                # Block recommendation: do not open/change position on corrupt/stale/inactive data
                working[sym] = cur_w
            else:
                working[sym] = req_w

        # ------------------------------------------------------------------
        # Drawdown pause switch & manual pause flag
        # ------------------------------------------------------------------
        dd = float(current_drawdown)
        dd_pause_triggered = dd <= cfg.pause_entries_at
        entries_paused = bool(manual_entries_paused or dd_pause_triggered)
        drawdown_scale = 1.0

        if entries_paused:
            reason_tag = "drawdown_pause_entries" if dd_pause_triggered else "manual_entries_paused"
            for sym in all_syms:
                if sym in blocked_syms:
                    continue
                cur_w = curr_map.get(sym, 0.0)
                w = working[sym]
                # Block fresh entries, increases, and opposite flips; allow exits & reductions
                if abs(cur_w) <= 1e-12 and abs(w) > 1e-12:
                    working[sym] = 0.0
                    failed_by_sym[sym].append(reason_tag)
                    checks_by_sym[sym]["drawdown_pause_switch"] = {
                        "passed": False,
                        "drawdown": dd,
                        "threshold": cfg.pause_entries_at,
                        "manual_paused": manual_entries_paused,
                    }
                    blocked_syms.add(sym)
                elif cur_w * w < 0.0:
                    # Flip requested: allow closing existing leg to 0, block opening opposite leg
                    working[sym] = 0.0
                    failed_by_sym[sym].append(reason_tag)
                    checks_by_sym[sym]["drawdown_pause_switch"] = {
                        "passed": False,
                        "drawdown": dd,
                        "action": "exit_allowed_new_opposite_entry_blocked",
                    }
                elif abs(w) > abs(cur_w) + 1e-12:
                    working[sym] = cur_w
                    failed_by_sym[sym].append(reason_tag)
                    checks_by_sym[sym]["drawdown_pause_switch"] = {
                        "passed": False,
                        "drawdown": dd,
                        "action": "position_increase_blocked",
                    }
        elif dd <= cfg.halve_exposure_at:
            drawdown_scale = 0.5
            for sym in all_syms:
                if sym in blocked_syms:
                    continue
                if abs(working[sym]) > 1e-12:
                    working[sym] *= 0.5
                    failed_by_sym[sym].append("drawdown_halve_exposure")
                    checks_by_sym[sym]["drawdown_pause_switch"] = {
                        "passed": False,
                        "drawdown": dd,
                        "threshold": cfg.halve_exposure_at,
                        "scale": 0.5,
                    }

        # ------------------------------------------------------------------
        # Portfolio exposure caps (symbol -> sector -> gross -> net)
        # ------------------------------------------------------------------
        # 3a. Max per-symbol weight (10%)
        for sym in all_syms:
            w = working[sym]
            if abs(w) > cfg.max_symbol_weight + 1e-12:
                clamped = math.copysign(cfg.max_symbol_weight, w)
                failed_by_sym[sym].append("max_symbol_weight")
                checks_by_sym[sym]["max_symbol_weight"] = {
                    "passed": False,
                    "before": w,
                    "after": clamped,
                    "limit": cfg.max_symbol_weight,
                }
                working[sym] = clamped

        # 3b. Max per-sector gross weight (30%)
        by_sector: dict[str, list[str]] = {}
        for sym in all_syms:
            if abs(working[sym]) > 1e-12:
                sec = self._sector_for(sym, state_map.get(sym))
                by_sector.setdefault(sec, []).append(sym)

        for sec, sec_syms in by_sector.items():
            sec_gross = sum(abs(working[s]) for s in sec_syms)
            if sec_gross > cfg.max_sector_weight + 1e-12:
                scale = cfg.max_sector_weight / sec_gross
                for sym in sec_syms:
                    before = working[sym]
                    working[sym] = before * scale
                    failed_by_sym[sym].append("max_sector_weight")
                    checks_by_sym[sym]["max_sector_weight"] = {
                        "passed": False,
                        "sector": sec,
                        "sector_gross_before": sec_gross,
                        "limit": cfg.max_sector_weight,
                        "scale": scale,
                    }

        # 3c. Max portfolio gross exposure (1.5)
        gross_before = sum(abs(v) for v in working.values())
        if gross_before > cfg.max_gross_exposure + 1e-12:
            g_scale = cfg.max_gross_exposure / gross_before
            for sym in all_syms:
                if abs(working[sym]) > 1e-12:
                    working[sym] *= g_scale
                    failed_by_sym[sym].append("max_gross_exposure")
                    checks_by_sym[sym]["max_gross_exposure"] = {
                        "passed": False,
                        "gross_before": gross_before,
                        "limit": cfg.max_gross_exposure,
                        "scale": g_scale,
                    }

        # 3d. Max portfolio net exposure (1.0) - scale dominant side only so all prior caps hold!
        long_sum = sum(v for v in working.values() if v > 0.0)
        short_sum = sum(-v for v in working.values() if v < 0.0)
        net_before = long_sum - short_sum
        if abs(net_before) > cfg.max_net_exposure + 1e-12:
            if net_before > 0.0 and long_sum > 0.0:
                target_long = short_sum + cfg.max_net_exposure
                n_scale = max(0.0, target_long / long_sum)
                for sym in all_syms:
                    if working[sym] > 1e-12:
                        working[sym] *= n_scale
                        failed_by_sym[sym].append("max_net_exposure")
                        checks_by_sym[sym]["max_net_exposure"] = {
                            "passed": False,
                            "net_before": net_before,
                            "limit": cfg.max_net_exposure,
                            "scale": n_scale,
                        }
            elif net_before < 0.0 and short_sum > 0.0:
                target_short = long_sum + cfg.max_net_exposure
                n_scale = max(0.0, target_short / short_sum)
                for sym in all_syms:
                    if working[sym] < -1e-12:
                        working[sym] *= n_scale
                        failed_by_sym[sym].append("max_net_exposure")
                        checks_by_sym[sym]["max_net_exposure"] = {
                            "passed": False,
                            "net_before": net_before,
                            "limit": cfg.max_net_exposure,
                            "scale": n_scale,
                        }

        # ------------------------------------------------------------------
        # Build auditable per-symbol RiskDecision records
        # ------------------------------------------------------------------
        decisions: list[RiskDecision] = []
        regime_dict = dict(regime) if regime is not None else None
        for sym in all_syms:
            req_w = req_map.get(sym, 0.0)
            app_w = working[sym]
            fails = tuple(dict.fromkeys(failed_by_sym[sym]))
            if sym in blocked_syms:
                action: Literal["approved", "adjusted", "blocked"] = "blocked"
            elif fails:
                action = "adjusted"
            else:
                action = "approved"

            checks_payload = {
                "passed": len(fails) == 0,
                "failed_rules": list(fails),
                "requested_weight": req_w if math.isfinite(req_w) else None,
                "approved_weight": app_w,
                "details": checks_by_sym[sym],
            }
            decisions.append(
                RiskDecision(
                    ts=ts_utc,
                    symbol=sym,
                    action=action,
                    requested_weight=req_w if math.isfinite(req_w) else 0.0,
                    approved_weight=app_w,
                    passed=len(fails) == 0,
                    failed_rules=fails,
                    checks=checks_payload,
                    strategy_inputs=strat_in.get(sym, {}),
                    meta_prob=meta_map.get(sym),
                    regime=regime_dict,
                )
            )

        final_gross = sum(abs(v) for v in working.values())
        final_net = sum(working.values())
        return RiskEvaluationResult(
            ts=ts_utc,
            approved_weights=working,
            decisions=tuple(decisions),
            blocked_symbols=tuple(sorted(blocked_syms)),
            entries_paused=entries_paused,
            drawdown_scale=drawdown_scale,
            gross_exposure=final_gross,
            net_exposure=final_net,
        )


def persist_risk_decisions(
    engine: Engine,
    decisions: Sequence[RiskDecision],
    *,
    only_failed: bool = True,
) -> int:
    """Persist risk decisions (default: failed/blocked/adjusted checks) into ``decision_log``."""
    to_write = [d for d in decisions if (not d.passed if only_failed else True)]
    if not to_write:
        return 0

    session_factory = create_session_factory(engine)
    with session_scope(session_factory) as session:
        for d in to_write:
            session.add(
                DecisionLog(
                    ts=ensure_utc(d.ts),
                    symbol=d.symbol,
                    action=d.action,
                    strategy_inputs=d.strategy_inputs,
                    meta_prob=d.meta_prob,
                    regime=d.regime,
                    risk_checks=d.checks,
                    llm_refs=d.llm_refs,
                    recommendation_id=None,
                )
            )

    logger.info("risk_decisions_logged", count=len(to_write), only_failed=only_failed)
    return len(to_write)
