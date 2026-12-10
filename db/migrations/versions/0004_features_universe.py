"""Add universe column to features PK so sp500_pit coexists without touching core-53 rows.

Revision ID: 0004_features_universe
Revises: 0003_optimize_bars_daily_adj
Create Date: 2026-12-10
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_features_universe"
down_revision: str | Sequence[str] | None = "0003_optimize_bars_daily_adj"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add ``universe`` to ``features`` primary key (existing rows default to ``'core'``)."""
    op.add_column(
        "features",
        sa.Column("universe", sa.Text(), nullable=False, server_default=sa.text("'core'")),
    )
    op.drop_constraint("pk_features", "features", type_="primary")
    op.create_primary_key(
        "pk_features",
        "features",
        ["symbol", "ts", "feature_set_version", "universe"],
    )
    op.create_index(
        "ix_features_ver_universe_ts",
        "features",
        ["feature_set_version", "universe", "ts"],
    )


def downgrade() -> None:
    """Remove non-core rows and restore original 3-column primary key on ``features``."""
    op.drop_index("ix_features_ver_universe_ts", table_name="features")
    op.execute("DELETE FROM features WHERE universe <> 'core';")
    op.drop_constraint("pk_features", "features", type_="primary")
    op.create_primary_key(
        "pk_features",
        "features",
        ["symbol", "ts", "feature_set_version"],
    )
    op.drop_column("features", "universe")
