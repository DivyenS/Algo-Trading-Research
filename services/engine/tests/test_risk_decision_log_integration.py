"""Integration test verifying failed risk checks persist to ``decision_log``."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import delete, select

from common.db import create_db_engine, create_session_factory, session_scope
from common.models import DecisionLog
from engine.risk import RiskConfig, RiskLayer, SymbolMarketState, persist_risk_decisions
from engine.settings import EngineSettings


@pytest.mark.integration
def test_failed_risk_checks_write_to_decision_log() -> None:
    settings = EngineSettings()
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    test_sym = "ZZRISK1"
    ts = datetime(2024, 6, 4, 21, 0, tzinfo=UTC)

    try:
        layer = RiskLayer(RiskConfig())
        res = layer.evaluate(
            ts=ts,
            target_weights={test_sym: 0.08},
            market_states={
                test_sym: SymbolMarketState(
                    symbol=test_sym,
                    active=True,
                    sessions_stale=3,
                    current_price=100.0,
                    last_close=100.0,
                )
            },
            strategy_inputs={test_sym: {"trend_ma_adx": 0.08}},
        )
        assert test_sym in res.blocked_symbols
        written = persist_risk_decisions(engine, res.decisions, only_failed=True)
        assert written == 1

        with session_scope(session_factory) as session:
            row = session.execute(
                select(DecisionLog).where(DecisionLog.symbol == test_sym)
            ).scalar_one()
            assert row.action == "blocked"
            assert row.risk_checks["passed"] is False
            assert "stale_data" in row.risk_checks["failed_rules"]
            assert row.strategy_inputs == {"trend_ma_adx": 0.08}
    finally:
        with session_scope(session_factory) as session:
            session.execute(delete(DecisionLog).where(DecisionLog.symbol == test_sym))
        engine.dispose()
