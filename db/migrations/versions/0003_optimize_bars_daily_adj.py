"""Optimize bars_daily_adj view with suffix-product interval join (O(N log N)).

Revision ID: 0003_optimize_bars_daily_adj
Revises: 0002_recommendations_schema
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0003_optimize_bars_daily_adj"
down_revision: str | Sequence[str] | None = "0002_recommendations_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OPTIMIZED_VIEW_SQL = """
CREATE OR REPLACE VIEW bars_daily_adj AS
WITH split_by_date AS (
    SELECT
        symbol,
        ex_date,
        exp(sum(ln(ratio))) AS split_ratio
    FROM corporate_actions
    WHERE action_type = 'split'
      AND ratio IS NOT NULL
      AND ratio > 0
    GROUP BY symbol, ex_date
),
div_by_date AS (
    SELECT
        symbol,
        ex_date,
        sum(cash_amount) AS cash_amount
    FROM corporate_actions
    WHERE action_type = 'dividend'
      AND cash_amount IS NOT NULL
      AND cash_amount > 0
    GROUP BY symbol, ex_date
),
event_dates AS (
    SELECT symbol, ex_date FROM split_by_date
    UNION
    SELECT symbol, ex_date FROM div_by_date
),
event_factors AS (
    SELECT
        e.symbol,
        e.ex_date,
        CASE
            WHEN s.split_ratio IS NOT NULL AND s.split_ratio > 0
            THEN 1.0 / s.split_ratio
            ELSE 1.0
        END AS step_split_factor,
        CASE
            WHEN d.cash_amount IS NOT NULL
             AND prev_bar.close IS NOT NULL
             AND prev_bar.close > 0
             AND d.cash_amount < (prev_bar.close / COALESCE(s.split_ratio, 1.0))
            THEN ((prev_bar.close / COALESCE(s.split_ratio, 1.0)) - d.cash_amount)
                 / (prev_bar.close / COALESCE(s.split_ratio, 1.0))
            ELSE 1.0
        END AS step_div_factor
    FROM event_dates e
    LEFT JOIN split_by_date s
        ON s.symbol = e.symbol AND s.ex_date = e.ex_date
    LEFT JOIN div_by_date d
        ON d.symbol = e.symbol AND d.ex_date = e.ex_date
    LEFT JOIN LATERAL (
        SELECT b.close
        FROM bars_daily b
        WHERE b.symbol = e.symbol
          AND b.ts < (e.ex_date::timestamp AT TIME ZONE 'America/New_York')
        ORDER BY b.ts DESC
        LIMIT 1
    ) prev_bar ON d.cash_amount IS NOT NULL
),
factor_intervals AS (
    SELECT
        symbol,
        COALESCE(
            LAG(ex_date) OVER (PARTITION BY symbol ORDER BY ex_date ASC),
            DATE '1900-01-01'
        ) AS valid_from,
        ex_date AS valid_before,
        exp(
            sum(ln(step_split_factor))
            OVER (PARTITION BY symbol ORDER BY ex_date DESC)
        ) AS split_factor,
        exp(
            sum(ln(step_div_factor))
            OVER (PARTITION BY symbol ORDER BY ex_date DESC)
        ) AS div_factor
    FROM event_factors
),
bars_with_date AS (
    SELECT
        b.*,
        (b.ts AT TIME ZONE 'America/New_York')::date AS bar_date
    FROM bars_daily b
)
SELECT
    b.symbol,
    b.ts,
    b.open * COALESCE(f.split_factor, 1.0) * COALESCE(f.div_factor, 1.0) AS open,
    b.high * COALESCE(f.split_factor, 1.0) * COALESCE(f.div_factor, 1.0) AS high,
    b.low * COALESCE(f.split_factor, 1.0) * COALESCE(f.div_factor, 1.0) AS low,
    b.close * COALESCE(f.split_factor, 1.0) * COALESCE(f.div_factor, 1.0) AS close,
    round(b.volume / COALESCE(f.split_factor, 1.0))::bigint AS volume,
    CASE
        WHEN b.vwap IS NOT NULL
        THEN b.vwap * COALESCE(f.split_factor, 1.0) * COALESCE(f.div_factor, 1.0)
        ELSE NULL
    END AS vwap,
    b.trade_count,
    b.source,
    b.ingested_at,
    COALESCE(f.split_factor, 1.0) AS split_factor,
    COALESCE(f.div_factor, 1.0) AS div_factor,
    COALESCE(f.split_factor, 1.0) * COALESCE(f.div_factor, 1.0) AS adj_factor
FROM bars_with_date b
LEFT JOIN factor_intervals f
    ON f.symbol = b.symbol
   AND b.bar_date >= f.valid_from
   AND b.bar_date < f.valid_before;
"""

_ORIGINAL_VIEW_SQL = """
CREATE OR REPLACE VIEW bars_daily_adj AS
WITH split_events AS (
    SELECT symbol, ex_date, ratio
    FROM corporate_actions
    WHERE action_type = 'split' AND ratio IS NOT NULL AND ratio > 0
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
        ON same_day_split.symbol = ca.symbol AND same_day_split.ex_date = ca.ex_date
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
        b.*,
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
    symbol, ts,
    open * split_factor * div_factor AS open,
    high * split_factor * div_factor AS high,
    low * split_factor * div_factor AS low,
    close * split_factor * div_factor AS close,
    round(volume / split_factor)::bigint AS volume,
    CASE WHEN vwap IS NOT NULL THEN vwap * split_factor * div_factor ELSE NULL END AS vwap,
    trade_count, source, ingested_at,
    split_factor, div_factor, split_factor * div_factor AS adj_factor
FROM bar_factors;
"""


def upgrade() -> None:
    """Replace bars_daily_adj with the O(N log N) suffix-product interval-join view."""
    op.execute(_OPTIMIZED_VIEW_SQL)
    op.execute("GRANT SELECT ON bars_daily_adj TO readonly, ingest_writer, engine_rw, llm_rw;")


def downgrade() -> None:
    """Restore original bars_daily_adj view definition."""
    op.execute(_ORIGINAL_VIEW_SQL)
    op.execute("GRANT SELECT ON bars_daily_adj TO readonly, ingest_writer, engine_rw, llm_rw;")
