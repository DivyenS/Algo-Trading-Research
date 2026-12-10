"""Unit tests covering every single risk rule in config/risk.yaml."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from engine.risk import RiskConfig, RiskLayer, SymbolMarketState

TS = datetime(2024, 6, 3, 21, 0, tzinfo=UTC)


@pytest.mark.unit
def test_risk_config_loads_from_yaml() -> None:
    cfg = RiskConfig.from_yaml()
    assert cfg.max_gross_exposure == 1.5
    assert cfg.max_net_exposure == 1.0
    assert cfg.max_symbol_weight == 0.10
    assert cfg.max_sector_weight == 0.30
    assert cfg.halve_exposure_at == -0.10
    assert cfg.pause_entries_at == -0.20
    assert cfg.max_data_staleness_sessions == 1
    assert cfg.max_price_deviation_from_last_close == 0.15
    assert cfg.require_symbol_active is True


@pytest.mark.unit
def test_rule_max_symbol_weight_caps_long_and_short() -> None:
    layer = RiskLayer(RiskConfig())
    res = layer.evaluate(ts=TS, target_weights={"AAPL": 0.25, "MSFT": -0.18, "JPM": 0.08})

    assert math.isclose(res.approved_weights["AAPL"], 0.10, rel_tol=1e-12)
    assert math.isclose(res.approved_weights["MSFT"], -0.10, rel_tol=1e-12)
    assert math.isclose(res.approved_weights["JPM"], 0.08, rel_tol=1e-12)

    by_sym = {d.symbol: d for d in res.decisions}
    assert "max_symbol_weight" in by_sym["AAPL"].failed_rules
    assert "max_symbol_weight" in by_sym["MSFT"].failed_rules
    assert by_sym["JPM"].passed is True


@pytest.mark.unit
def test_rule_max_sector_weight_scales_breaching_sector_proportionally() -> None:
    sector_map = {
        "AAPL": "Technology",
        "MSFT": "Technology",
        "NVDA": "Technology",
        "ORCL": "Technology",
        "JPM": "Financials",
    }
    layer = RiskLayer(RiskConfig(), sector_map=sector_map)
    # 4 tech stocks at 0.10 each = 0.40 > 0.30 cap -> each scaled to 0.075; JPM untouched
    res = layer.evaluate(
        ts=TS,
        target_weights={"AAPL": 0.10, "MSFT": 0.10, "NVDA": 0.10, "ORCL": 0.10, "JPM": 0.10},
    )
    tech_total = sum(abs(res.approved_weights[s]) for s in ("AAPL", "MSFT", "NVDA", "ORCL"))
    assert math.isclose(tech_total, 0.30, rel_tol=1e-12)
    assert math.isclose(res.approved_weights["AAPL"], 0.075, rel_tol=1e-12)
    assert math.isclose(res.approved_weights["JPM"], 0.10, rel_tol=1e-12)


@pytest.mark.unit
def test_rule_max_gross_exposure_scales_down_to_1_5() -> None:
    # 20 symbols across 10 sectors: 10 longs at +0.10 (=1.0) and 10 shorts at -0.10 (=-1.0)
    # Gross = 2.0 > 1.5, Net = 0.0 -> scaled by 1.5 / 2.0 = 0.75
    sector_map = {f"L{i}": f"Sec{i}" for i in range(10)} | {f"S{i}": f"Sec{i}" for i in range(10)}
    targets = {f"L{i}": 0.10 for i in range(10)} | {f"S{i}": -0.10 for i in range(10)}
    layer = RiskLayer(RiskConfig(), sector_map=sector_map)
    res = layer.evaluate(ts=TS, target_weights=targets)

    assert math.isclose(res.gross_exposure, 1.50, rel_tol=1e-12)
    assert math.isclose(res.net_exposure, 0.0, abs_tol=1e-12)
    assert math.isclose(res.approved_weights["L0"], 0.075, rel_tol=1e-12)


@pytest.mark.unit
def test_rule_max_net_exposure_scales_dominant_side_to_1_0() -> None:
    # 13 long symbols across distinct sectors at +0.10 each: gross=1.30 (<=1.5), net=1.30 (>1.0)
    sector_map = {f"S{i}": f"Sec{i}" for i in range(13)}
    targets = {f"S{i}": 0.10 for i in range(13)}
    layer = RiskLayer(RiskConfig(), sector_map=sector_map)
    res = layer.evaluate(ts=TS, target_weights=targets)

    assert math.isclose(res.net_exposure, 1.00, rel_tol=1e-12)
    assert res.gross_exposure <= 1.50 + 1e-12
    assert all("max_net_exposure" in d.failed_rules for d in res.decisions)


@pytest.mark.unit
def test_rule_drawdown_halve_exposure_at_minus_10_pct() -> None:
    layer = RiskLayer(RiskConfig())
    res = layer.evaluate(
        ts=TS,
        target_weights={"AAPL": 0.10, "JPM": -0.06},
        current_drawdown=-0.12,
    )
    assert res.entries_paused is False
    assert math.isclose(res.drawdown_scale, 0.5, rel_tol=1e-12)
    assert math.isclose(res.approved_weights["AAPL"], 0.05, rel_tol=1e-12)
    assert math.isclose(res.approved_weights["JPM"], -0.03, rel_tol=1e-12)


@pytest.mark.unit
def test_rule_drawdown_pause_entries_at_minus_20_pct_allows_exits_blocks_entries() -> None:
    layer = RiskLayer(RiskConfig())
    res = layer.evaluate(
        ts=TS,
        target_weights={
            "NEW_LONG": 0.08,  # fresh entry -> must be BLOCKED (0.0)
            "HOLD_ADD": 0.09,  # increasing existing 0.05 -> capped at 0.05
            "EXIT_ME": 0.00,  # exit from 0.06 -> must be ALLOWED (0.0)
            "REDUCE_ME": 0.03,  # reduction from 0.06 -> must be ALLOWED (0.03)
        },
        current_weights={"NEW_LONG": 0.0, "HOLD_ADD": 0.05, "EXIT_ME": 0.06, "REDUCE_ME": 0.06},
        current_drawdown=-0.22,
    )
    assert res.entries_paused is True
    assert res.approved_weights["NEW_LONG"] == 0.0
    assert "NEW_LONG" in res.blocked_symbols
    assert math.isclose(res.approved_weights["HOLD_ADD"], 0.05, rel_tol=1e-12)
    assert res.approved_weights["EXIT_ME"] == 0.0
    assert math.isclose(res.approved_weights["REDUCE_ME"], 0.03, rel_tol=1e-12)


@pytest.mark.unit
def test_rule_pre_recommendation_stale_data_blocks() -> None:
    layer = RiskLayer(RiskConfig())
    states = {
        "FRESH": SymbolMarketState(
            "FRESH", active=True, sessions_stale=1, current_price=100.0, last_close=100.0
        ),
        "STALE": SymbolMarketState(
            "STALE", active=True, sessions_stale=2, current_price=100.0, last_close=100.0
        ),
    }
    res = layer.evaluate(ts=TS, target_weights={"FRESH": 0.05, "STALE": 0.05}, market_states=states)

    assert math.isclose(res.approved_weights["FRESH"], 0.05, rel_tol=1e-12)
    assert res.approved_weights["STALE"] == 0.0
    assert "STALE" in res.blocked_symbols
    by_sym = {d.symbol: d for d in res.decisions}
    assert "stale_data" in by_sym["STALE"].failed_rules
    assert by_sym["STALE"].action == "blocked"


@pytest.mark.unit
def test_rule_pre_recommendation_price_deviation_blocks() -> None:
    layer = RiskLayer(RiskConfig())
    states = {
        "OK": SymbolMarketState(
            "OK", active=True, sessions_stale=0, current_price=114.0, last_close=100.0
        ),
        "JUMP": SymbolMarketState(
            "JUMP", active=True, sessions_stale=0, current_price=120.0, last_close=100.0
        ),
        "CRASH": SymbolMarketState(
            "CRASH", active=True, sessions_stale=0, current_price=80.0, last_close=100.0
        ),
    }
    res = layer.evaluate(
        ts=TS,
        target_weights={"OK": 0.05, "JUMP": 0.05, "CRASH": 0.05},
        market_states=states,
    )
    assert math.isclose(res.approved_weights["OK"], 0.05, rel_tol=1e-12)
    assert res.approved_weights["JUMP"] == 0.0
    assert res.approved_weights["CRASH"] == 0.0
    assert set(res.blocked_symbols) == {"JUMP", "CRASH"}


@pytest.mark.unit
def test_rule_pre_recommendation_inactive_or_unknown_symbol_blocks() -> None:
    layer = RiskLayer(RiskConfig())
    states = {
        "ACTIVE": SymbolMarketState(
            "ACTIVE", active=True, sessions_stale=0, current_price=100.0, last_close=100.0
        ),
        "DELISTED": SymbolMarketState(
            "DELISTED", active=False, sessions_stale=0, current_price=10.0, last_close=10.0
        ),
    }
    res = layer.evaluate(
        ts=TS,
        target_weights={"ACTIVE": 0.05, "DELISTED": 0.05, "UNKNOWN": 0.05},
        market_states=states,
    )
    assert math.isclose(res.approved_weights["ACTIVE"], 0.05, rel_tol=1e-12)
    assert res.approved_weights["DELISTED"] == 0.0
    assert res.approved_weights["UNKNOWN"] == 0.0
    assert set(res.blocked_symbols) == {"DELISTED", "UNKNOWN"}
