"""Replace broker execution tables with recommendations, journal, books, and system_state.

Revision ID: 0002_recommendations_schema
Revises: 0001_initial_schema
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_recommendations_schema"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Transition §4.3 schema from paper-trading orders/fills to recommendations & books."""
    # Remove order_id FK from decision_log before dropping orders
    op.drop_column("decision_log", "order_id")

    # Drop broker execution tables
    op.drop_table("fills")
    op.drop_table("orders")
    op.drop_table("positions")

    # Create recommendations table
    op.create_table(
        "recommendations",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column("shares", sa.Double(), nullable=False),
        sa.Column("amount_usd", sa.Double(), nullable=False),
        sa.Column("amount_gbp", sa.Double(), nullable=False),
        sa.Column("equity_pct", sa.Double(), nullable=False),
        sa.Column("stop_price", sa.Double(), nullable=True),
        sa.Column("target_price", sa.Double(), nullable=True),
        sa.Column("max_hold_days", sa.Integer(), nullable=True),
        sa.Column("confidence", sa.Double(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=False, server_default=""),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="pending"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint(
            "action IN ('buy', 'sell', 'hold', 'exit')", name="ck_recommendations_action"
        ),
        sa.CheckConstraint("shares >= 0", name="ck_recommendations_shares"),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_recommendations_confidence",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'notified', 'followed', 'skipped', 'expired')",
            name="ck_recommendations_status",
        ),
    )
    op.create_index("ix_recommendations_ts_symbol", "recommendations", ["ts", "symbol"])

    # Create manual trade journal table
    op.create_table(
        "journal_trades",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "recommendation_id",
            sa.BigInteger(),
            sa.ForeignKey("recommendations.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("executed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("side", sa.Text(), nullable=False),
        sa.Column("shares", sa.Double(), nullable=False),
        sa.Column("price", sa.Double(), nullable=False),
        sa.Column("currency", sa.Text(), nullable=False, server_default="USD"),
        sa.Column("fees", sa.Double(), nullable=False, server_default="0"),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("side IN ('buy', 'sell')", name="ck_journal_trades_side"),
        sa.CheckConstraint("shares > 0", name="ck_journal_trades_shares"),
        sa.CheckConstraint("price > 0", name="ck_journal_trades_price"),
    )
    op.create_index(
        "ix_journal_trades_symbol_executed_at", "journal_trades", ["symbol", "executed_at"]
    )

    # Create model vs actual book positions table
    op.create_table(
        "book_positions",
        sa.Column("as_of", sa.DateTime(timezone=True), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("qty", sa.Double(), nullable=False),
        sa.Column("avg_price", sa.Double(), nullable=False),
        sa.Column("market_value", sa.Double(), nullable=False),
        sa.Column("book", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("as_of", "symbol", "book", name="pk_book_positions"),
        sa.CheckConstraint("book IN ('model', 'actual')", name="ck_book_positions_book"),
    )

    # Create persistent system_state table (pause switch flag, etc.)
    op.create_table(
        "system_state",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column(
            "value",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )

    # Link decision_log to recommendations
    op.add_column(
        "decision_log",
        sa.Column(
            "recommendation_id",
            sa.BigInteger(),
            sa.ForeignKey("recommendations.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )

    # Update portfolio_snapshots hypertable column mode -> book ('backtest'|'model'|'actual')
    op.drop_constraint("ck_portfolio_snapshots_mode", "portfolio_snapshots", type_="check")
    op.alter_column("portfolio_snapshots", "mode", new_column_name="book")
    op.execute("UPDATE portfolio_snapshots SET book = 'model' WHERE book IN ('dry_run', 'paper');")
    op.create_check_constraint(
        "ck_portfolio_snapshots_book",
        "portfolio_snapshots",
        "book IN ('backtest', 'model', 'actual')",
    )

    # Align core universe start_date to Alpaca free-plan HISTORY_START (2016-01-01)
    op.execute(
        """
        UPDATE universe_membership u
        SET start_date = DATE '2016-01-01'
        WHERE u.universe = 'core'
          AND u.start_date = DATE '2015-01-01'
          AND NOT EXISTS (
              SELECT 1 FROM universe_membership u2
              WHERE u2.symbol = u.symbol
                AND u2.universe = 'core'
                AND u2.start_date = DATE '2016-01-01'
          );
        """
    )

    # Grant least-privilege role permissions on new tables
    new_tables = "recommendations, journal_trades, book_positions, system_state"
    op.execute(f"GRANT SELECT ON {new_tables} TO readonly;")
    op.execute(f"GRANT SELECT ON {new_tables} TO llm_rw;")
    op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {new_tables} TO engine_rw;")
    op.execute(
        "GRANT USAGE, SELECT ON SEQUENCE recommendations_id_seq, journal_trades_id_seq "
        "TO engine_rw;"
    )


def downgrade() -> None:
    """Revert §4.3 schema back to 0001_initial_schema."""
    op.drop_constraint("ck_portfolio_snapshots_book", "portfolio_snapshots", type_="check")
    op.execute("UPDATE portfolio_snapshots SET book = 'dry_run' WHERE book IN ('model', 'actual');")
    op.alter_column("portfolio_snapshots", "book", new_column_name="mode")
    op.create_check_constraint(
        "ck_portfolio_snapshots_mode",
        "portfolio_snapshots",
        "mode IN ('backtest', 'dry_run', 'paper')",
    )

    op.drop_column("decision_log", "recommendation_id")
    op.drop_table("system_state")
    op.drop_table("book_positions")
    op.drop_table("journal_trades")
    op.drop_table("recommendations")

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

    op.add_column(
        "decision_log",
        sa.Column(
            "order_id",
            sa.BigInteger(),
            sa.ForeignKey("orders.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )

    old_tables = "orders, fills, positions"
    op.execute(f"GRANT SELECT ON {old_tables} TO readonly;")
    op.execute(f"GRANT SELECT ON {old_tables} TO llm_rw;")
    op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {old_tables} TO engine_rw;")
    op.execute("GRANT USAGE, SELECT ON SEQUENCE orders_id_seq, fills_id_seq TO engine_rw;")
