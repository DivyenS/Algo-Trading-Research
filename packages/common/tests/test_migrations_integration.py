"""Integration tests verifying Alembic schema, hypertables, views, HNSW, and roles."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import date

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError, ProgrammingError

from common.db import create_db_engine
from common.settings import BaseAppSettings
from common.time_utils import daily_bar_ts

EXPECTED_TABLES = {
    # §4.1 Reference
    "securities",
    "universe_membership",
    "corporate_actions",
    # §4.2 Market data
    "bars_daily",
    "bars_minute",
    # §4.3 Research and recommendations
    "features",
    "signals",
    "meta_scores",
    "regimes",
    "backtest_runs",
    "backtest_results",
    "recommendations",
    "journal_trades",
    "book_positions",
    "portfolio_snapshots",
    "decision_log",
    "system_state",
    # §4.4 LLM
    "documents",
    "llm_extractions",
    "embeddings",
    "llm_calls",
    # §4.5 Ops
    "data_quality_checks",
    "service_heartbeats",
    "alerts",
}

EXPECTED_HYPERTABLES = {
    "bars_daily",
    "bars_minute",
    "features",
    "signals",
    "portfolio_snapshots",
}

EXPECTED_ROLES = {"ingest_writer", "engine_rw", "llm_rw", "readonly"}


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
    """Provide a SQLAlchemy engine pointing at the local TimescaleDB instance."""
    engine = create_db_engine(_test_settings())
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.mark.integration
def test_all_tables_hypertables_caggs_hnsw_and_roles_exist(db_engine: Engine) -> None:
    """Assert every schema table, hypertable, policy, cagg, view, HNSW index, and role exists."""
    with db_engine.connect() as conn:
        tables = set(
            conn.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
                )
            ).scalars()
        )
        assert EXPECTED_TABLES.issubset(tables), f"Missing tables: {EXPECTED_TABLES - tables}"
        # Broker execution tables must NOT exist
        assert {"orders", "fills", "positions"}.isdisjoint(tables)

        hypertables = set(
            conn.execute(
                text(
                    "SELECT hypertable_name FROM timescaledb_information.hypertables "
                    "WHERE hypertable_schema = 'public'"
                )
            ).scalars()
        )
        assert EXPECTED_HYPERTABLES.issubset(hypertables), (
            f"Missing hypertables: {EXPECTED_HYPERTABLES - hypertables}"
        )

        # Compression policy on bars_minute
        compression_jobs = conn.execute(
            text(
                "SELECT hypertable_name FROM timescaledb_information.jobs "
                "WHERE proc_name = 'policy_compression' AND hypertable_name = 'bars_minute'"
            )
        ).scalars()
        assert "bars_minute" in set(compression_jobs)

        # Continuous aggregates bars_5min and bars_1h
        caggs = set(
            conn.execute(
                text(
                    "SELECT view_name FROM timescaledb_information.continuous_aggregates "
                    "WHERE view_schema = 'public'"
                )
            ).scalars()
        )
        assert {"bars_5min", "bars_1h"}.issubset(caggs)

        # Adjusted daily bars view
        views = set(
            conn.execute(
                text(
                    "SELECT table_name FROM information_schema.views WHERE table_schema = 'public'"
                )
            ).scalars()
        )
        assert "bars_daily_adj" in views

        # pgvector extension and HNSW index on embeddings
        extensions = set(conn.execute(text("SELECT extname FROM pg_extension")).scalars())
        assert {"timescaledb", "vector"}.issubset(extensions)

        hnsw_def = conn.execute(
            text(
                "SELECT indexdef FROM pg_indexes "
                "WHERE schemaname = 'public' AND tablename = 'embeddings' "
                "AND indexname = 'ix_embeddings_hnsw'"
            )
        ).scalar_one_or_none()
        assert hnsw_def is not None
        assert "USING hnsw" in hnsw_def
        assert "vector_cosine_ops" in hnsw_def

        # All 4 least-privilege roles exist
        roles = set(
            conn.execute(
                text("SELECT rolname FROM pg_roles WHERE rolname = ANY(:names)"),
                {"names": list(EXPECTED_ROLES)},
            ).scalars()
        )
        assert roles == EXPECTED_ROLES


@pytest.mark.integration
def test_readonly_role_cannot_write() -> None:
    """Verify the readonly role can SELECT but is denied INSERT."""
    settings = _test_settings()
    ro_pwd = os.environ.get("DB_READONLY_PASSWORD") or "change-me-readonly"
    ro_engine = create_db_engine(settings, user="readonly", password=ro_pwd)
    try:
        with ro_engine.connect() as conn:
            count = conn.execute(text("SELECT count(*) FROM securities")).scalar_one()
            assert count >= 0
            with pytest.raises(ProgrammingError):
                conn.execute(
                    text("INSERT INTO service_heartbeats(service, status) VALUES ('test_ro', 'ok')")
                )
    finally:
        ro_engine.dispose()


@pytest.mark.integration
def test_meta_scores_rejects_unknown_signal_id(db_engine: Engine) -> None:
    """Trigger enforces referential integrity from meta_scores.signal_id to signals.id."""
    with db_engine.begin() as conn, pytest.raises(IntegrityError):
        conn.execute(
            text(
                "INSERT INTO meta_scores (signal_id, model_version, prob, bet_size) "
                "VALUES (-999999, 'v1', 0.65, 0.5)"
            )
        )


@pytest.mark.integration
def test_bars_daily_adj_handles_split_and_dividend(db_engine: Engine) -> None:
    """Verify bars_daily_adj applies backward split and dividend adjustments cleanly."""
    sym = "_TEST_ADJ"
    ts_pre = daily_bar_ts(date(2024, 6, 7))
    ts_post = daily_bar_ts(date(2024, 6, 10))
    ts_div = daily_bar_ts(date(2024, 6, 12))

    try:
        with db_engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO bars_daily "
                    "(symbol, ts, open, high, low, close, volume, vwap, trade_count, source) "
                    "VALUES "
                    "(:s, :t1, 1000.0, 1020.0, 990.0, 1000.0, 1000000, 1005.0, 5000, 'test'), "
                    "(:s, :t2, 100.0, 102.0, 99.0, 100.0, 10000000, 100.5, 50000, 'test'), "
                    "(:s, :t3, 98.0, 99.0, 97.0, 98.0, 10000000, 98.0, 50000, 'test')"
                ),
                {"s": sym, "t1": ts_pre, "t2": ts_post, "t3": ts_div},
            )
            # 10:1 split on 2024-06-10 + $2 cash dividend on 2024-06-12 (prev close 100 -> 0.98)
            conn.execute(
                text(
                    "INSERT INTO corporate_actions "
                    "(symbol, ex_date, action_type, ratio, cash_amount) "
                    "VALUES "
                    "(:s, '2024-06-10', 'split', 10.0, NULL), "
                    "(:s, '2024-06-12', 'dividend', NULL, 2.0)"
                ),
                {"s": sym},
            )

        with db_engine.connect() as conn:
            rows = (
                conn.execute(
                    text(
                        "SELECT ts, close, volume, split_factor, div_factor, adj_factor "
                        "FROM bars_daily_adj WHERE symbol = :s ORDER BY ts ASC"
                    ),
                    {"s": sym},
                )
                .mappings()
                .all()
            )
            assert len(rows) == 3

            # Pre-split & pre-dividend: close = 1000 * 0.1 * 0.98 = 98.0; volume = 1M * 10 = 10M
            assert rows[0]["close"] == pytest.approx(98.0, rel=1e-9)
            assert rows[0]["volume"] == 10_000_000
            assert rows[0]["split_factor"] == pytest.approx(0.1, rel=1e-9)
            assert rows[0]["div_factor"] == pytest.approx(0.98, rel=1e-9)

            # Post-split & pre-dividend: close = 100 * 1.0 * 0.98 = 98.0; volume untouched
            assert rows[1]["close"] == pytest.approx(98.0, rel=1e-9)
            assert rows[1]["volume"] == 10_000_000

            # Post-split & post-dividend: unadjusted
            assert rows[2]["close"] == pytest.approx(98.0, rel=1e-9)
            assert rows[2]["adj_factor"] == pytest.approx(1.0, rel=1e-9)

            # Raw bars_daily remained completely untouched
            raw_pre_close = conn.execute(
                text("SELECT close FROM bars_daily WHERE symbol = :s AND ts = :t1"),
                {"s": sym, "t1": ts_pre},
            ).scalar_one()
            assert raw_pre_close == pytest.approx(1000.0)
    finally:
        with db_engine.begin() as conn:
            conn.execute(text("DELETE FROM corporate_actions WHERE symbol = :s"), {"s": sym})
            conn.execute(text("DELETE FROM bars_daily WHERE symbol = :s"), {"s": sym})
