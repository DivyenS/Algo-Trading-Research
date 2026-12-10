"""Initial trading platform schema: tables, hypertables, cagg views, pgvector HNSW, and roles.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-09
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ROLE_ENV_DEFAULTS: tuple[tuple[str, str, str], ...] = (
    ("ingest_writer", "DB_INGEST_PASSWORD", "change-me-ingest"),
    ("engine_rw", "DB_ENGINE_PASSWORD", "change-me-engine"),
    ("llm_rw", "DB_LLM_PASSWORD", "change-me-llm"),
    ("readonly", "DB_READONLY_PASSWORD", "change-me-readonly"),
)


def _embedding_dim() -> int:
    raw = os.environ.get("EMBEDDING_DIM", "1536")
    dim = int(raw)
    if dim <= 0 or dim > 2000:
        raise ValueError(f"EMBEDDING_DIM must be between 1 and 2000 for HNSW, got {dim}")
    return dim


def _create_role_if_missing(role_name: str, password: str) -> None:
    conn = op.get_bind()
    conn.execute(sa.text("SELECT set_config('app.role_pwd', :pwd, true)"), {"pwd": password})
    conn.execute(
        sa.text(
            f"""
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role_name}') THEN
                    EXECUTE format(
                        'CREATE ROLE %I LOGIN PASSWORD %L',
                        '{role_name}',
                        current_setting('app.role_pwd')
                    );
                END IF;
            END
            $$;
            """
        )
    )


def upgrade() -> None:
    """Create all §4 tables, TimescaleDB hypertables, continuous aggregates, views, and roles."""
    op.execute("CREATE EXTENSION IF NOT EXISTS timescaledb;")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    emb_dim = _embedding_dim()

    # ------------------------------------------------------------------
    # §4.1 Reference
    # ------------------------------------------------------------------
    op.create_table(
        "securities",
        sa.Column("symbol", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False, server_default=""),
        sa.Column("sector", sa.Text(), nullable=True),
        sa.Column("industry", sa.Text(), nullable=True),
        sa.Column("exchange", sa.Text(), nullable=True),
        sa.Column("asset_type", sa.Text(), nullable=False),
        sa.Column("cik", sa.Text(), nullable=True),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "added_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("asset_type IN ('stock', 'etf')", name="ck_securities_asset_type"),
    )

    op.create_table(
        "universe_membership",
        sa.Column(
            "symbol",
            sa.Text(),
            sa.ForeignKey("securities.symbol", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("start_date", sa.Date(), nullable=False),
        sa.Column("end_date", sa.Date(), nullable=True),
        sa.Column("universe", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("symbol", "start_date", "universe", name="pk_universe_membership"),
        sa.CheckConstraint("universe IN ('core', 'sp500')", name="ck_universe_membership_universe"),
    )

    op.create_table(
        "corporate_actions",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("ex_date", sa.Date(), nullable=False),
        sa.Column("action_type", sa.Text(), nullable=False),
        sa.Column("ratio", sa.Double(), nullable=True),
        sa.Column("cash_amount", sa.Double(), nullable=True),
        sa.CheckConstraint(
            "action_type IN ('split', 'dividend')", name="ck_corporate_actions_action_type"
        ),
        sa.UniqueConstraint(
            "symbol", "ex_date", "action_type", name="uq_corporate_actions_natural"
        ),
    )
    op.create_index(
        "ix_corporate_actions_symbol_ex_date", "corporate_actions", ["symbol", "ex_date"]
    )

    # ------------------------------------------------------------------
    # §4.2 Market data (Hypertables)
    # ------------------------------------------------------------------
    for table_name in ("bars_daily", "bars_minute"):
        op.create_table(
            table_name,
            sa.Column("symbol", sa.Text(), nullable=False),
            sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
            sa.Column("open", sa.Double(), nullable=False),
            sa.Column("high", sa.Double(), nullable=False),
            sa.Column("low", sa.Double(), nullable=False),
            sa.Column("close", sa.Double(), nullable=False),
            sa.Column("volume", sa.BigInteger(), nullable=False),
            sa.Column("vwap", sa.Double(), nullable=True),
            sa.Column("trade_count", sa.BigInteger(), nullable=True),
            sa.Column("source", sa.Text(), nullable=False, server_default="alpaca"),
            sa.Column(
                "ingested_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.text("now()"),
            ),
            sa.PrimaryKeyConstraint("symbol", "ts", name=f"pk_{table_name}"),
        )

    op.execute(
        "SELECT create_hypertable('bars_daily', 'ts', "
        "chunk_time_interval => INTERVAL '1 year', if_not_exists => TRUE);"
    )
    op.execute(
        "SELECT create_hypertable('bars_minute', 'ts', "
        "chunk_time_interval => INTERVAL '7 days', if_not_exists => TRUE);"
    )
    op.execute(
        """
        ALTER TABLE bars_minute SET (
            timescaledb.compress,
            timescaledb.compress_segmentby = 'symbol',
            timescaledb.compress_orderby = 'ts DESC'
        );
        """
    )
    op.execute(
        "SELECT add_compression_policy('bars_minute', INTERVAL '30 days', if_not_exists => TRUE);"
    )

    # Split- and dividend-adjusted daily bars view (raw bars_daily remains untouched)
    op.execute(
        """
        CREATE OR REPLACE VIEW bars_daily_adj AS
        WITH split_events AS (
            SELECT
                symbol,
                ex_date,
                ratio
            FROM corporate_actions
            WHERE action_type = 'split'
              AND ratio IS NOT NULL
              AND ratio > 0
        ),
        div_events AS (
            SELECT
                ca.symbol,
                ca.ex_date,
                CASE
                    WHEN prev_bar.close IS NOT NULL
                     AND prev_bar.close > 0
                     AND ca.cash_amount IS NOT NULL
                     AND ca.cash_amount > 0
                     AND ca.cash_amount < (prev_bar.close / COALESCE(same_day_split.ratio, 1.0))
                    THEN ((prev_bar.close / COALESCE(same_day_split.ratio, 1.0)) - ca.cash_amount)
                         / (prev_bar.close / COALESCE(same_day_split.ratio, 1.0))
                    ELSE 1.0
                END AS div_factor
            FROM corporate_actions ca
            LEFT JOIN split_events same_day_split
                ON same_day_split.symbol = ca.symbol
               AND same_day_split.ex_date = ca.ex_date
            LEFT JOIN LATERAL (
                SELECT b.close
                FROM bars_daily b
                WHERE b.symbol = ca.symbol
                  AND (b.ts AT TIME ZONE 'America/New_York')::date < ca.ex_date
                ORDER BY b.ts DESC
                LIMIT 1
            ) prev_bar ON TRUE
            WHERE ca.action_type = 'dividend'
        ),
        bar_factors AS (
            SELECT
                b.symbol,
                b.ts,
                b.open,
                b.high,
                b.low,
                b.close,
                b.volume,
                b.vwap,
                b.trade_count,
                b.source,
                b.ingested_at,
                COALESCE(
                    (
                        SELECT exp(sum(ln(1.0 / s.ratio)))
                        FROM split_events s
                        WHERE s.symbol = b.symbol
                          AND (b.ts AT TIME ZONE 'America/New_York')::date < s.ex_date
                    ),
                    1.0
                ) AS split_factor,
                COALESCE(
                    (
                        SELECT exp(sum(ln(d.div_factor)))
                        FROM div_events d
                        WHERE d.symbol = b.symbol
                          AND (b.ts AT TIME ZONE 'America/New_York')::date < d.ex_date
                          AND d.div_factor > 0
                    ),
                    1.0
                ) AS div_factor
            FROM bars_daily b
        )
        SELECT
            symbol,
            ts,
            open * split_factor * div_factor AS open,
            high * split_factor * div_factor AS high,
            low * split_factor * div_factor AS low,
            close * split_factor * div_factor AS close,
            round(volume / split_factor)::bigint AS volume,
            CASE WHEN vwap IS NOT NULL THEN vwap * split_factor * div_factor ELSE NULL END AS vwap,
            trade_count,
            source,
            ingested_at,
            split_factor,
            div_factor,
            split_factor * div_factor AS adj_factor
        FROM bar_factors;
        """
    )

    # ------------------------------------------------------------------
    # §4.3 Research and trading
    # ------------------------------------------------------------------
    op.create_table(
        "features",
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("feature_set_version", sa.Integer(), nullable=False),
        sa.Column("values", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.PrimaryKeyConstraint("symbol", "ts", "feature_set_version", name="pk_features"),
    )
    op.execute(
        "SELECT create_hypertable('features', 'ts', "
        "chunk_time_interval => INTERVAL '1 year', if_not_exists => TRUE);"
    )

    op.create_table(
        "signals",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("strategy_version", sa.Text(), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("side", sa.SmallInteger(), nullable=False),
        sa.Column("strength", sa.Double(), nullable=False),
        sa.Column(
            "meta",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.PrimaryKeyConstraint("id", "ts", name="pk_signals"),
        sa.CheckConstraint("side IN (-1, 0, 1)", name="ck_signals_side"),
        sa.UniqueConstraint(
            "strategy", "strategy_version", "symbol", "ts", name="uq_signals_natural"
        ),
    )
    op.create_index("ix_signals_id", "signals", ["id"])
    op.execute(
        "SELECT create_hypertable('signals', 'ts', "
        "chunk_time_interval => INTERVAL '1 year', if_not_exists => TRUE);"
    )

    op.create_table(
        "meta_scores",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("signal_id", sa.BigInteger(), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("prob", sa.Double(), nullable=False),
        sa.Column("bet_size", sa.Double(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("prob >= 0.0 AND prob <= 1.0", name="ck_meta_scores_prob"),
        sa.UniqueConstraint("signal_id", "model_version", name="uq_meta_scores_signal_model"),
    )
    op.create_index("ix_meta_scores_signal_id", "meta_scores", ["signal_id"])
    op.execute(
        """
        CREATE OR REPLACE FUNCTION check_meta_scores_signal_exists()
        RETURNS TRIGGER AS $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM signals WHERE id = NEW.signal_id) THEN
                RAISE EXCEPTION 'meta_scores.signal_id % does not exist in signals', NEW.signal_id
                    USING ERRCODE = 'foreign_key_violation';
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        CREATE TRIGGER trg_meta_scores_check_signal
        BEFORE INSERT OR UPDATE ON meta_scores
        FOR EACH ROW
        EXECUTE FUNCTION check_meta_scores_signal_exists();
        """
    )

    op.create_table(
        "regimes",
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("probs", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("state", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("ts", "model_version", name="pk_regimes"),
    )

    op.create_table(
        "backtest_runs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column(
            "params",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "cost_config",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("git_hash", sa.Text(), nullable=False),
        sa.Column("feature_set_version", sa.Integer(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False, server_default="42"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("status", sa.Text(), nullable=False, server_default="pending"),
    )

    op.create_table(
        "backtest_results",
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("backtest_runs.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("equity_curve", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("trades_path", sa.Text(), nullable=True),
    )

    op.create_table(
        "orders",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("client_order_id", sa.Text(), nullable=False, unique=True),
        sa.Column("broker_order_id", sa.Text(), nullable=True),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("side", sa.Text(), nullable=False),
        sa.Column("qty", sa.Double(), nullable=False),
        sa.Column("type", sa.Text(), nullable=False),
        sa.Column("limit_price", sa.Double(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column(
            "submitted_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("run_mode", sa.Text(), nullable=False),
        sa.CheckConstraint("side IN ('buy', 'sell')", name="ck_orders_side"),
        sa.CheckConstraint("qty > 0", name="ck_orders_qty"),
        sa.CheckConstraint(
            "run_mode IN ('backtest', 'dry_run', 'paper')", name="ck_orders_run_mode"
        ),
    )

    op.create_table(
        "fills",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "order_id",
            sa.BigInteger(),
            sa.ForeignKey("orders.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("qty", sa.Double(), nullable=False),
        sa.Column("price", sa.Double(), nullable=False),
        sa.CheckConstraint("qty > 0", name="ck_fills_qty"),
        sa.CheckConstraint("price > 0", name="ck_fills_price"),
    )

    op.create_table(
        "positions",
        sa.Column("as_of", sa.DateTime(timezone=True), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("qty", sa.Double(), nullable=False),
        sa.Column("avg_price", sa.Double(), nullable=False),
        sa.Column("market_value", sa.Double(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("as_of", "symbol", "source", name="pk_positions"),
        sa.CheckConstraint("source IN ('db', 'broker')", name="ck_positions_source"),
    )

    op.create_table(
        "portfolio_snapshots",
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("equity", sa.Double(), nullable=False),
        sa.Column("cash", sa.Double(), nullable=False),
        sa.Column("gross_exposure", sa.Double(), nullable=False),
        sa.Column("net_exposure", sa.Double(), nullable=False),
        sa.Column("drawdown", sa.Double(), nullable=False),
        sa.Column("mode", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("ts", "mode", name="pk_portfolio_snapshots"),
        sa.CheckConstraint(
            "mode IN ('backtest', 'dry_run', 'paper')", name="ck_portfolio_snapshots_mode"
        ),
    )
    op.execute(
        "SELECT create_hypertable('portfolio_snapshots', 'ts', "
        "chunk_time_interval => INTERVAL '1 year', if_not_exists => TRUE);"
    )

    op.create_table(
        "decision_log",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column(
            "strategy_inputs",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("meta_prob", sa.Double(), nullable=True),
        sa.Column("regime", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "risk_checks",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "llm_refs",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "order_id",
            sa.BigInteger(),
            sa.ForeignKey("orders.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.create_index("ix_decision_log_symbol_ts", "decision_log", ["symbol", "ts"])

    # ------------------------------------------------------------------
    # §4.4 LLM
    # ------------------------------------------------------------------
    op.create_table(
        "documents",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("doc_type", sa.Text(), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=True),
        sa.Column("cik", sa.Text(), nullable=True),
        sa.Column("accession_no", sa.Text(), nullable=True),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("text_hash", sa.Text(), nullable=False, unique=True),
        sa.Column("section", sa.Text(), nullable=True),
        sa.Column(
            "parent_id",
            sa.BigInteger(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.CheckConstraint("source IN ('sec', 'news')", name="ck_documents_source"),
        sa.CheckConstraint(
            "doc_type IN ('8-K', '10-K', '10-Q', 'news')", name="ck_documents_doc_type"
        ),
    )
    op.create_index("ix_documents_symbol_available_at", "documents", ["symbol", "available_at"])
    op.create_index(
        "ix_documents_source_type_available_at", "documents", ["source", "doc_type", "available_at"]
    )

    op.create_table(
        "llm_extractions",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "document_id",
            sa.BigInteger(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("schema_name", sa.Text(), nullable=False),
        sa.Column("prompt_version", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("output", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("valid", sa.Boolean(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("confidence", sa.Double(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "document_id",
            "schema_name",
            "prompt_version",
            "model",
            name="uq_llm_extractions_natural",
        ),
    )

    op.create_table(
        "embeddings",
        sa.Column(
            "document_id",
            sa.BigInteger(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(emb_dim), nullable=False),
        sa.PrimaryKeyConstraint("document_id", "model", name="pk_embeddings"),
    )
    op.execute(
        "CREATE INDEX ix_embeddings_hnsw ON embeddings USING hnsw (embedding vector_cosine_ops);"
    )

    op.create_table(
        "llm_calls",
        sa.Column("cache_key", sa.Text(), primary_key=True),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("prompt_version", sa.Text(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_usd", sa.Double(), nullable=False, server_default="0"),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("response", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )

    # ------------------------------------------------------------------
    # §4.5 Ops
    # ------------------------------------------------------------------
    op.create_table(
        "data_quality_checks",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "ts",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("check_name", sa.Text(), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=True),
        sa.Column("severity", sa.Text(), nullable=False),
        sa.Column(
            "details",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.CheckConstraint(
            "severity IN ('info', 'warning', 'error')", name="ck_data_quality_checks_severity"
        ),
    )
    op.create_index("ix_data_quality_checks_ts", "data_quality_checks", ["ts"])

    op.create_table(
        "service_heartbeats",
        sa.Column("service", sa.Text(), primary_key=True),
        sa.Column(
            "ts",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column(
            "details",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )

    op.create_table(
        "alerts",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "ts",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("severity", sa.Text(), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("acknowledged", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.CheckConstraint(
            "severity IN ('info', 'warning', 'error', 'critical')", name="ck_alerts_severity"
        ),
    )
    op.create_index("ix_alerts_ts", "alerts", ["ts"])

    # ------------------------------------------------------------------
    # §4.2 Continuous aggregates (must run outside transaction block)
    # ------------------------------------------------------------------
    with op.get_context().autocommit_block():
        op.execute(
            """
            CREATE MATERIALIZED VIEW bars_5min
            WITH (timescaledb.continuous) AS
            SELECT
                symbol,
                time_bucket(INTERVAL '5 minutes', ts) AS ts,
                first(open, ts) AS open,
                max(high) AS high,
                min(low) AS low,
                last(close, ts) AS close,
                sum(volume) AS volume,
                CASE WHEN sum(volume) > 0
                     THEN sum(vwap * volume) / sum(volume)
                     ELSE NULL END AS vwap,
                sum(trade_count) AS trade_count
            FROM bars_minute
            GROUP BY symbol, time_bucket(INTERVAL '5 minutes', ts)
            WITH NO DATA;
            """
        )
        op.execute(
            """
            SELECT add_continuous_aggregate_policy(
                'bars_5min',
                start_offset => INTERVAL '2 days',
                end_offset => INTERVAL '5 minutes',
                schedule_interval => INTERVAL '5 minutes',
                if_not_exists => TRUE
            );
            """
        )

        op.execute(
            """
            CREATE MATERIALIZED VIEW bars_1h
            WITH (timescaledb.continuous) AS
            SELECT
                symbol,
                time_bucket(INTERVAL '1 hour', ts) AS ts,
                first(open, ts) AS open,
                max(high) AS high,
                min(low) AS low,
                last(close, ts) AS close,
                sum(volume) AS volume,
                CASE WHEN sum(volume) > 0
                     THEN sum(vwap * volume) / sum(volume)
                     ELSE NULL END AS vwap,
                sum(trade_count) AS trade_count
            FROM bars_minute
            GROUP BY symbol, time_bucket(INTERVAL '1 hour', ts)
            WITH NO DATA;
            """
        )
        op.execute(
            """
            SELECT add_continuous_aggregate_policy(
                'bars_1h',
                start_offset => INTERVAL '7 days',
                end_offset => INTERVAL '1 hour',
                schedule_interval => INTERVAL '1 hour',
                if_not_exists => TRUE
            );
            """
        )

    # ------------------------------------------------------------------
    # §4.6 Least-privilege roles
    # ------------------------------------------------------------------
    for role_name, env_var, default_pwd in _ROLE_ENV_DEFAULTS:
        password = os.environ.get(env_var) or default_pwd
        _create_role_if_missing(role_name, password)
        op.execute(f"GRANT USAGE ON SCHEMA public TO {role_name};")

    # readonly: SELECT only on all tables & views
    op.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO readonly;")
    op.execute("ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO readonly;")

    # ingest_writer: read/write market data, reference, and ops tables
    ingest_rw_tables = (
        "securities, universe_membership, corporate_actions, "
        "bars_daily, bars_minute, "
        "data_quality_checks, service_heartbeats, alerts"
    )
    op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {ingest_rw_tables} TO ingest_writer;")
    op.execute("GRANT SELECT ON bars_daily_adj, bars_5min, bars_1h TO ingest_writer;")
    op.execute(
        "GRANT USAGE, SELECT ON SEQUENCE "
        "corporate_actions_id_seq, data_quality_checks_id_seq, alerts_id_seq "
        "TO ingest_writer;"
    )

    # engine_rw: read all; write research, trading, and ops tables
    engine_write_tables = (
        "features, signals, meta_scores, regimes, "
        "backtest_runs, backtest_results, "
        "orders, fills, positions, portfolio_snapshots, decision_log, "
        "data_quality_checks, service_heartbeats, alerts"
    )
    op.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO engine_rw;")
    op.execute(f"GRANT INSERT, UPDATE, DELETE ON {engine_write_tables} TO engine_rw;")
    op.execute(
        "GRANT USAGE, SELECT ON SEQUENCE "
        "signals_id_seq, meta_scores_id_seq, orders_id_seq, fills_id_seq, "
        "decision_log_id_seq, data_quality_checks_id_seq, alerts_id_seq "
        "TO engine_rw;"
    )

    # llm_rw: read all; write LLM tables (+ service_heartbeats & alerts for ops health/budget)
    llm_write_tables = (
        "documents, llm_extractions, embeddings, llm_calls, service_heartbeats, alerts"
    )
    op.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO llm_rw;")
    op.execute(f"GRANT INSERT, UPDATE, DELETE ON {llm_write_tables} TO llm_rw;")
    op.execute(
        "GRANT USAGE, SELECT ON SEQUENCE "
        "documents_id_seq, llm_extractions_id_seq, alerts_id_seq "
        "TO llm_rw;"
    )


def downgrade() -> None:
    """Drop all roles' grants, continuous aggregates, views, triggers, and tables."""
    # Revoke grants and default privileges before dropping objects/roles
    for role_name, _, _ in _ROLE_ENV_DEFAULTS:
        op.execute(
            f"""
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role_name}') THEN
                    EXECUTE 'REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {role_name}';
                    EXECUTE 'REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {role_name}';
                    EXECUTE 'REVOKE USAGE ON SCHEMA public FROM {role_name}';
                END IF;
            END
            $$;
            """
        )
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'readonly') THEN
                EXECUTE
                    'ALTER DEFAULT PRIVILEGES IN SCHEMA public '
                    'REVOKE SELECT ON TABLES FROM readonly';
            END IF;
        END
        $$;
        """
    )

    with op.get_context().autocommit_block():
        op.execute("DROP MATERIALIZED VIEW IF EXISTS bars_1h CASCADE;")
        op.execute("DROP MATERIALIZED VIEW IF EXISTS bars_5min CASCADE;")

    op.execute("DROP VIEW IF EXISTS bars_daily_adj;")
    op.execute("DROP TRIGGER IF EXISTS trg_meta_scores_check_signal ON meta_scores;")
    op.execute("DROP FUNCTION IF EXISTS check_meta_scores_signal_exists();")

    # Drop tables in reverse FK order
    for table_name in (
        "alerts",
        "service_heartbeats",
        "data_quality_checks",
        "llm_calls",
        "embeddings",
        "llm_extractions",
        "documents",
        "decision_log",
        "portfolio_snapshots",
        "positions",
        "fills",
        "orders",
        "backtest_results",
        "backtest_runs",
        "regimes",
        "meta_scores",
        "signals",
        "features",
        "bars_minute",
        "bars_daily",
        "corporate_actions",
        "universe_membership",
        "securities",
    ):
        op.drop_table(table_name)

    for role_name, _, _ in _ROLE_ENV_DEFAULTS:
        op.execute(
            f"""
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role_name}') THEN
                    EXECUTE 'DROP ROLE {role_name}';
                END IF;
            END
            $$;
            """
        )
