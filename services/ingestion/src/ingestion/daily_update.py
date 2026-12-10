"""Daily 17:00 New York SIP update job."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal

from sqlalchemy.orm import Session, sessionmaker

from common.calendar import is_trading_day
from common.db import session_scope
from common.logging import get_logger
from common.repositories import upsert_bars, upsert_corporate_actions
from common.time_utils import to_ny, utc_now
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.backfill import resolve_universe_symbols
from ingestion.data_quality import run_data_quality_checks_from_db

logger = get_logger("ingestion.daily_update")


@dataclass(frozen=True, slots=True)
class DailyUpdateResult:
    """Outcome of a single daily ingestion run."""

    target_date: date
    skipped_holiday: bool
    bars_upserted: int
    corporate_actions_upserted: int
    dq_findings_count: int
    dq_errors_count: int


def run_daily_update(
    session_factory: sessionmaker[Session],
    client: AlpacaMarketDataClient,
    *,
    target_date: date | None = None,
    symbols: Sequence[str] | None = None,
    feed: Literal["sip", "iex"] = "sip",
    symbol_batch_size: int = 50,
    run_dq: bool = True,
    alert_webhook_url: str = "",
) -> DailyUpdateResult:
    """Fetch only the latest session's daily bars + corporate actions via Alpaca API.

    Is a strict no-op on XNYS holidays and weekends (zero API calls, zero writes).
    """
    resolved_date = target_date or to_ny(utc_now()).date()

    if not is_trading_day(resolved_date):
        logger.info("daily_update_skipped_non_trading_day", target_date=resolved_date.isoformat())
        return DailyUpdateResult(
            target_date=resolved_date,
            skipped_holiday=True,
            bars_upserted=0,
            corporate_actions_upserted=0,
            dq_findings_count=0,
            dq_errors_count=0,
        )

    resolved_symbols = (
        [s.strip().upper() for s in symbols if s.strip()]
        if symbols
        else resolve_universe_symbols(session_factory)
    )

    start_dt = datetime.combine(resolved_date, time(0, 0), tzinfo=UTC)
    end_dt = datetime.combine(resolved_date + timedelta(days=1), time(0, 0), tzinfo=UTC)

    bars_upserted = 0
    ca_upserted = 0

    for i in range(0, len(resolved_symbols), symbol_batch_size):
        batch = resolved_symbols[i : i + symbol_batch_size]
        bars = client.fetch_bars(
            batch,
            timeframe="1Day",
            start=start_dt,
            end=end_dt,
            feed=feed,
            adjustment="raw",
        )
        if bars:
            with session_scope(session_factory) as session:
                bars_upserted += upsert_bars(session, bars, timeframe="1Day")

        # Alpaca /v1/corporate-actions filters by process_date (payable date), which can be
        # up to ~35 days after ex_date for cash dividends; idempotent upsert safely covers it.
        actions = client.fetch_corporate_actions(
            batch,
            start=resolved_date - timedelta(days=5),
            end=resolved_date + timedelta(days=35),
        )
        if actions:
            with session_scope(session_factory) as session:
                ca_upserted += upsert_corporate_actions(session, actions)

    dq_findings_count = 0
    dq_errors_count = 0
    if run_dq:
        findings = run_data_quality_checks_from_db(
            session_factory,
            as_of_date=resolved_date,
            expected_symbols=resolved_symbols,
            alert_webhook_url=alert_webhook_url,
        )
        dq_findings_count = len(findings)
        dq_errors_count = sum(1 for f in findings if f.severity == "error")

    result = DailyUpdateResult(
        target_date=resolved_date,
        skipped_holiday=False,
        bars_upserted=bars_upserted,
        corporate_actions_upserted=ca_upserted,
        dq_findings_count=dq_findings_count,
        dq_errors_count=dq_errors_count,
    )
    logger.info(
        "daily_update_complete",
        target_date=resolved_date.isoformat(),
        bars_upserted=bars_upserted,
        corporate_actions_upserted=ca_upserted,
        dq_findings=dq_findings_count,
        dq_errors=dq_errors_count,
    )
    return result
