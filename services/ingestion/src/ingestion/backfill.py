"""Historical backfill job: Parquet seed first, then month-chunked resumable API gap-fill."""

from __future__ import annotations

import calendar
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from common.config import load_yaml_config
from common.db import session_scope
from common.logging import get_logger
from common.models import Security
from common.repositories import get_max_bar_ts, upsert_bars, upsert_corporate_actions
from common.time_utils import ensure_utc, to_ny, utc_now
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.parquet_loader import (
    ManifestCheckResult,
    ParquetLoadSummary,
    load_parquet_seed,
    verify_against_manifest,
)

MINUTE_BACKFILL_MAX_DAYS = 730  # 2 years of minute bars

logger = get_logger("ingestion.backfill")


@dataclass(frozen=True, slots=True)
class BackfillSummary:
    """Summary of a full Parquet + API gap-fill backfill run."""

    parquet: ParquetLoadSummary | None
    manifest_check: ManifestCheckResult | None
    api_bars_upserted: int
    api_corporate_actions_upserted: int
    chunks_processed: int
    symbols_processed: int


def iter_month_ranges(start: date, end: date) -> list[tuple[date, date]]:
    """Split an inclusive date range ``[start, end]`` into calendar-month chunks."""
    if end < start:
        return []

    ranges: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        last_day = calendar.monthrange(cur.year, cur.month)[1]
        chunk_end = min(date(cur.year, cur.month, last_day), end)
        ranges.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return ranges


def resolve_universe_symbols(session_factory: sessionmaker[Session]) -> list[str]:
    """Return active symbols from ``securities``, falling back to ``config/universe.yaml``."""
    with session_scope(session_factory) as session:
        db_syms = list(
            session.execute(
                select(Security.symbol).where(Security.active.is_(True)).order_by(Security.symbol)
            ).scalars()
        )
    if db_syms:
        return db_syms

    cfg = load_yaml_config("universe.yaml")
    stocks = [sym.upper() for syms in cfg.get("sectors", {}).values() for sym in syms]
    etfs = [sym.upper() for sym in cfg.get("etfs", [])]
    return sorted(set(stocks + etfs))


def backfill_bars_from_api(
    session_factory: sessionmaker[Session],
    client: AlpacaMarketDataClient,
    symbols: Sequence[str],
    *,
    timeframe: Literal["1Day", "1Min"],
    start: date,
    end: date,
    feed: Literal["sip", "iex"] | None = None,
) -> tuple[int, int]:
    """Fill missing bars per symbol and calendar month resuming from each symbol's max ``ts``.

    Returns:
        ``(total_bars_upserted, chunks_processed)``.
    """
    resolved_feed: Literal["sip", "iex"] = feed or ("sip" if timeframe == "1Day" else "iex")
    if timeframe == "1Min" and resolved_feed != "iex":
        raise ValueError("Minute bar backfill must use the free-plan 'iex' feed.")

    effective_start = start
    if timeframe == "1Min":
        min_allowed = end - timedelta(days=MINUTE_BACKFILL_MAX_DAYS)
        if effective_start < min_allowed:
            effective_start = min_allowed

    total_bars = 0
    chunks_processed = 0

    for raw_sym in symbols:
        sym = raw_sym.strip().upper()
        with session_scope(session_factory) as session:
            max_ts = get_max_bar_ts(session, sym, timeframe=timeframe)

        sym_start = effective_start
        if max_ts is not None:
            stored_date = to_ny(ensure_utc(max_ts)).date()
            if timeframe == "1Day":
                # Resume strictly after the latest stored session date
                sym_start = max(effective_start, stored_date + timedelta(days=1))
            else:
                sym_start = max(effective_start, stored_date)

        if sym_start > end:
            logger.info("backfill_symbol_up_to_date", symbol=sym, max_ts=str(max_ts))
            continue

        for chunk_start, chunk_end in iter_month_ranges(sym_start, end):
            start_dt = datetime.combine(chunk_start, time(0, 0), tzinfo=UTC)
            if timeframe == "1Min" and max_ts is not None:
                resume_dt = ensure_utc(max_ts) + timedelta(minutes=1)
                if resume_dt > start_dt:
                    start_dt = resume_dt
            end_dt = datetime.combine(chunk_end + timedelta(days=1), time(0, 0), tzinfo=UTC)
            if start_dt >= end_dt:
                continue

            bars = client.fetch_bars(
                [sym],
                timeframe=timeframe,
                start=start_dt,
                end=end_dt,
                feed=resolved_feed,
                adjustment="raw",
            )
            if bars:
                with session_scope(session_factory) as session:
                    total_bars += upsert_bars(session, bars, timeframe=timeframe)
            chunks_processed += 1
            logger.info(
                "backfill_chunk_complete",
                symbol=sym,
                timeframe=timeframe,
                chunk_start=chunk_start.isoformat(),
                chunk_end=chunk_end.isoformat(),
                rows=len(bars),
            )

    return total_bars, chunks_processed


def backfill_corporate_actions_from_api(
    session_factory: sessionmaker[Session],
    client: AlpacaMarketDataClient,
    symbols: Sequence[str],
    *,
    start: date,
    end: date,
    batch_size: int = 25,
) -> int:
    """Fetch splits and cash dividends from Alpaca and upsert into ``corporate_actions``."""
    norm_syms = [s.strip().upper() for s in symbols if s.strip()]
    if not norm_syms or end < start:
        return 0

    total = 0
    for i in range(0, len(norm_syms), batch_size):
        batch = norm_syms[i : i + batch_size]
        actions = client.fetch_corporate_actions(batch, start=start, end=end)
        if actions:
            with session_scope(session_factory) as session:
                total += upsert_corporate_actions(session, actions)
        logger.info(
            "backfill_corporate_actions_batch",
            batch_symbols=len(batch),
            rows=len(actions),
        )
    return total


def run_backfill(
    session_factory: sessionmaker[Session],
    *,
    timeframe: Literal["1Day", "1Min"] = "1Day",
    symbols: Sequence[str] | None = None,
    start: date = date(2016, 1, 1),
    end: date | None = None,
    data_dir: Path = Path("data/alpaca"),
    client: AlpacaMarketDataClient | None = None,
    skip_parquet: bool = False,
    skip_api: bool = False,
    load_news: bool = True,
    load_corporate_actions: bool = True,
    feed: Literal["sip", "iex"] | None = None,
) -> BackfillSummary:
    """Execute full backfill: Parquet seed load first, then API gap-fill."""
    resolved_symbols = (
        [s.strip().upper() for s in symbols if s.strip()]
        if symbols
        else resolve_universe_symbols(session_factory)
    )
    resolved_end = end or to_ny(utc_now()).date()

    parquet_summary: ParquetLoadSummary | None = None
    manifest_check: ManifestCheckResult | None = None

    if not skip_parquet and data_dir.is_dir():
        parquet_summary = load_parquet_seed(
            session_factory,
            data_dir,
            symbols=resolved_symbols if symbols else None,
            load_daily=(timeframe == "1Day"),
            load_minute=(timeframe == "1Min"),
            load_corporate_actions=load_corporate_actions,
            load_news=load_news,
        )
        manifest_path = data_dir / "manifest.json"
        if manifest_path.is_file():
            with session_scope(session_factory) as session:
                manifest_check = verify_against_manifest(
                    session, manifest_path, symbols=resolved_symbols if symbols else None
                )
            if not manifest_check.matched:
                logger.warning(
                    "manifest_verification_mismatch",
                    mismatches=list(manifest_check.mismatches),
                )

    api_bars = 0
    chunks = 0
    api_ca = 0
    if not skip_api and client is not None:
        api_bars, chunks = backfill_bars_from_api(
            session_factory,
            client,
            resolved_symbols,
            timeframe=timeframe,
            start=start,
            end=resolved_end,
            feed=feed,
        )
        if load_corporate_actions and timeframe == "1Day":
            api_ca = backfill_corporate_actions_from_api(
                session_factory,
                client,
                resolved_symbols,
                start=start,
                end=resolved_end,
            )

    return BackfillSummary(
        parquet=parquet_summary,
        manifest_check=manifest_check,
        api_bars_upserted=api_bars,
        api_corporate_actions_upserted=api_ca,
        chunks_processed=chunks,
        symbols_processed=len(resolved_symbols),
    )
