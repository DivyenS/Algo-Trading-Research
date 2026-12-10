"""Integration tests for typed idempotent upsert repositories."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import Engine, select, text

from common.db import create_db_engine, create_session_factory, session_scope
from common.models import BarDaily, BarMinute, MetaScore, Signal
from common.repositories import (
    BarRecord,
    BookPositionRecord,
    CorporateActionRecord,
    FeatureRecord,
    HeartbeatRecord,
    MetaScoreRecord,
    PortfolioSnapshotRecord,
    RegimeRecord,
    SecurityRecord,
    SignalRecord,
    UniverseMembershipRecord,
    get_max_bar_ts,
    upsert_bars,
    upsert_book_positions,
    upsert_corporate_actions,
    upsert_features,
    upsert_heartbeat,
    upsert_meta_scores,
    upsert_portfolio_snapshots,
    upsert_regimes,
    upsert_securities,
    upsert_signals,
    upsert_system_state,
    upsert_universe_membership,
)
from common.settings import BaseAppSettings


def _test_settings() -> BaseAppSettings:
    return BaseAppSettings(
        _env_file=None,  # type: ignore[call-arg]
        postgres_host=os.environ.get("POSTGRES_HOST", "localhost"),
        postgres_port=int(os.environ.get("POSTGRES_PORT", "5432")),
        postgres_db=os.environ.get("POSTGRES_DB", "trading"),
        postgres_user=os.environ.get("POSTGRES_USER", "postgres"),
        postgres_password=os.environ.get("POSTGRES_PASSWORD", "change-me"),
    )


@pytest.fixture
def db_engine() -> Iterator[Engine]:
    """Provide a SQLAlchemy engine pointing at local TimescaleDB."""
    engine = create_db_engine(_test_settings())
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.mark.integration
def test_upsert_1000_bars_twice_produces_1000_rows(db_engine: Engine) -> None:
    """Writing the same 1,000 bars twice leaves exactly 1,000 rows."""
    sym = "_TEST_UPSERT_1K"
    start = datetime(2020, 1, 1, 21, 0, tzinfo=UTC)
    bars = [
        BarRecord(
            symbol=sym.lower(),  # verify uppercase normalization
            ts=start + timedelta(days=i),
            open=100.0 + i * 0.1,
            high=101.0 + i * 0.1,
            low=99.0 + i * 0.1,
            close=100.5 + i * 0.1,
            volume=1_000_000 + i,
            vwap=100.25 + i * 0.1,
            trade_count=5000 + i,
            source="test",
        )
        for i in range(1000)
    ]

    factory = create_session_factory(db_engine)
    try:
        with session_scope(factory) as session:
            written1 = upsert_bars(session, bars, timeframe="1Day", chunk_size=250)
            assert written1 == 1000

        # Second write with updated close on row 0 to verify ON CONFLICT DO UPDATE
        updated_bars = [
            BarRecord(
                symbol=sym,
                ts=bars[0].ts,
                open=bars[0].open,
                high=bars[0].high,
                low=bars[0].low,
                close=123.45,
                volume=bars[0].volume,
                vwap=bars[0].vwap,
                trade_count=bars[0].trade_count,
                source="test",
            ),
            *bars[1:],
        ]
        with session_scope(factory) as session:
            written2 = upsert_bars(session, updated_bars, timeframe="1Day", chunk_size=250)
            assert written2 == 1000

        with session_scope(factory) as session:
            count = session.execute(
                text("SELECT count(*) FROM bars_daily WHERE symbol = :s"), {"s": sym}
            ).scalar_one()
            assert count == 1000

            first_close = session.execute(
                select(BarDaily.close).where(BarDaily.symbol == sym, BarDaily.ts == bars[0].ts)
            ).scalar_one()
            assert first_close == pytest.approx(123.45)

            max_ts = get_max_bar_ts(session, sym, timeframe="1Day")
            assert max_ts == bars[-1].ts
    finally:
        with db_engine.begin() as conn:
            conn.execute(text("DELETE FROM bars_daily WHERE symbol = :s"), {"s": sym})


@pytest.mark.integration
def test_upsert_minute_bars_and_other_repositories_idempotent(db_engine: Engine) -> None:
    """Verify idempotent upserts across bars_minute, signals, meta_scores, features, and ops."""
    sym = "_TEST_REPO"
    ts = datetime(2024, 6, 10, 14, 0, tzinfo=UTC)
    factory = create_session_factory(db_engine)

    try:
        with session_scope(factory) as session:
            sec = SecurityRecord(
                symbol=sym,
                name="Test Corp",
                sector="Technology",
                asset_type="stock",
                cik="0000000001",
            )
            upsert_securities(session, [sec, sec])
            upsert_universe_membership(
                session,
                [
                    UniverseMembershipRecord(
                        symbol=sym, start_date=date(2016, 1, 1), universe="core"
                    ),
                    UniverseMembershipRecord(
                        symbol=sym, start_date=date(2016, 1, 1), universe="core"
                    ),
                ],
            )
            upsert_corporate_actions(
                session,
                [
                    CorporateActionRecord(
                        symbol=sym, ex_date=date(2024, 6, 10), action_type="split", ratio=2.0
                    ),
                    CorporateActionRecord(
                        symbol=sym, ex_date=date(2024, 6, 10), action_type="split", ratio=2.0
                    ),
                ],
            )
            bar_min = BarRecord(
                symbol=sym, ts=ts, open=50.0, high=51.0, low=49.5, close=50.5, volume=10_000
            )
            upsert_bars(session, [bar_min, bar_min], timeframe="1Min")

            feat = FeatureRecord(
                symbol=sym, ts=ts, feature_set_version=1, values={"rsi_14": 55.2, "ret_1d": 0.01}
            )
            upsert_features(session, [feat, feat])

            sig = SignalRecord(
                strategy="_test_strat",
                strategy_version="1.0",
                symbol=sym,
                ts=ts,
                side=1,
                strength=0.8,
                meta={"adx": 30.0},
            )
            upsert_signals(session, [sig, sig])

            upsert_regimes(
                session,
                [
                    RegimeRecord(
                        ts=ts, model_version="_test_hmm", probs={"0": 0.8, "1": 0.2}, state=0
                    ),
                    RegimeRecord(
                        ts=ts, model_version="_test_hmm", probs={"0": 0.9, "1": 0.1}, state=0
                    ),
                ],
            )
            upsert_heartbeat(
                session,
                HeartbeatRecord(service="_test_svc", status="ok", ts=ts, details={"v": 1}),
            )
            upsert_heartbeat(
                session,
                HeartbeatRecord(service="_test_svc", status="ok", ts=ts, details={"v": 2}),
            )
            upsert_book_positions(
                session,
                [
                    BookPositionRecord(
                        as_of=ts,
                        symbol=sym,
                        qty=10.0,
                        avg_price=50.0,
                        market_value=505.0,
                        book="model",
                    ),
                    BookPositionRecord(
                        as_of=ts,
                        symbol=sym,
                        qty=12.0,
                        avg_price=50.0,
                        market_value=606.0,
                        book="model",
                    ),
                ],
            )
            upsert_portfolio_snapshots(
                session,
                [
                    PortfolioSnapshotRecord(
                        ts=ts,
                        equity=10_000.0,
                        cash=5_000.0,
                        gross_exposure=0.5,
                        net_exposure=0.5,
                        drawdown=0.0,
                        book="model",
                    ),
                ],
            )
            upsert_system_state(session, "_test_pause", {"entries_paused": True}, updated_at=ts)

        with session_scope(factory) as session:
            sig_id = session.execute(
                select(Signal.id).where(Signal.strategy == "_test_strat", Signal.symbol == sym)
            ).scalar_one()
            upsert_meta_scores(
                session,
                [
                    MetaScoreRecord(signal_id=sig_id, model_version="m1", prob=0.62, bet_size=0.3),
                    MetaScoreRecord(signal_id=sig_id, model_version="m1", prob=0.70, bet_size=0.5),
                ],
            )

        with session_scope(factory) as session:
            assert (
                session.execute(select(BarMinute).where(BarMinute.symbol == sym))
                .scalars()
                .all()
                .__len__()
                == 1
            )
            ms = session.execute(
                select(MetaScore).where(MetaScore.model_version == "m1")
            ).scalar_one()
            assert ms.prob == pytest.approx(0.70)
            assert ms.bet_size == pytest.approx(0.5)
            hb_details = session.execute(
                text("SELECT details FROM service_heartbeats WHERE service = '_test_svc'")
            ).scalar_one()
            assert hb_details == {"v": 2}
            bp_qty = session.execute(
                text("SELECT qty FROM book_positions WHERE symbol = :s AND book = 'model'"),
                {"s": sym},
            ).scalar_one()
            assert bp_qty == pytest.approx(12.0)
            paused = session.execute(
                text("SELECT value FROM system_state WHERE key = '_test_pause'")
            ).scalar_one()
            assert paused == {"entries_paused": True}
    finally:
        with db_engine.begin() as conn:
            conn.execute(text("DELETE FROM system_state WHERE key = '_test_pause'"))
            conn.execute(
                text("DELETE FROM portfolio_snapshots WHERE ts = :ts AND book = 'model'"),
                {"ts": ts},
            )
            conn.execute(text("DELETE FROM book_positions WHERE symbol = :s"), {"s": sym})
            conn.execute(text("DELETE FROM meta_scores WHERE model_version = 'm1'"))
            conn.execute(text("DELETE FROM signals WHERE strategy = '_test_strat'"))
            conn.execute(text("DELETE FROM features WHERE symbol = :s"), {"s": sym})
            conn.execute(text("DELETE FROM bars_minute WHERE symbol = :s"), {"s": sym})
            conn.execute(text("DELETE FROM corporate_actions WHERE symbol = :s"), {"s": sym})
            conn.execute(text("DELETE FROM regimes WHERE model_version = '_test_hmm'"))
            conn.execute(text("DELETE FROM service_heartbeats WHERE service = '_test_svc'"))
            conn.execute(text("DELETE FROM universe_membership WHERE symbol = :s"), {"s": sym})
            conn.execute(text("DELETE FROM securities WHERE symbol = :s"), {"s": sym})
