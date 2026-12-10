"""Full point-in-time S&P 500 universe ingestion through the normal raw DB path.

Ingests ALL historical and current S&P 500 constituents (2016-01-01 to latest completed XNYS
session) into:
- ``securities`` (with SEC EDGAR CIKs + 4-digit SIC-derived sectors; ``active=True`` for current
  S&P 500 members, core-53 stocks, and ETFs so 17:00 NY ``daily-update`` automatically covers
  every current member)
- ``universe_membership`` (``universe='sp500'``, exact contiguous PIT intervals)
- ``bars_daily`` (unadjusted RAW Alpaca SIP daily bars, stitching verified 1:1 renames and
  filtering reused-ticker date windows per ``config/sp500_aliases.yaml``)
- ``corporate_actions`` (splits + cash dividends, including pre-cutover stitched-rename actions)
- ``data_quality_checks`` (active-universe DQ + full OHLC/duplicate verification)
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from common.calendar import previous_trading_day
from common.config import load_yaml_config
from common.db import session_scope
from common.logging import get_logger
from common.models import BarDaily, CorporateAction, UniverseMembership
from common.repositories import (
    BarRecord,
    CorporateActionRecord,
    SecurityRecord,
    UniverseMembershipRecord,
    upsert_bars,
    upsert_corporate_actions,
    upsert_securities,
    upsert_universe_membership,
)
from common.sp500 import (
    SicSectorMapper,
    SP500AliasConfig,
    SP500Membership,
    refresh_sp500_membership_csv,
    resolve_sp500_ciks_and_sectors,
)
from common.time_utils import ensure_utc, to_ny, utc_now
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.data_quality import (
    check_duplicate_keys,
    check_invalid_ohlc,
    persist_dq_findings,
    run_data_quality_checks_from_db,
)

logger = get_logger("ingestion.sp500_ingest")


@dataclass(frozen=True, slots=True)
class SP500IngestionSummary:
    """Summary returned by ``ingest_sp500_universe``."""

    csv_path: str
    audit_path: str
    latest_snapshot_date: date
    start_date: date
    end_date: date
    total_canonical_tickers: int
    research_window_tickers: int
    current_active_sp500: int
    securities_upserted: int
    membership_rows_upserted: int
    raw_bars_upserted: int
    stitched_bars_upserted: int
    corporate_actions_upserted: int
    cik_mapped_count: int
    sector_mapped_count: int
    unknown_sector_count: int
    research_missing_tickers: int
    research_partial_tickers: int
    dq_errors_count: int


def _load_core_and_etf_symbols() -> tuple[dict[str, str], set[str]]:
    cfg = load_yaml_config("universe.yaml")
    core_sectors: dict[str, str] = {}
    for sector, syms in (cfg.get("sectors") or {}).items():
        for raw in syms:
            core_sectors[str(raw).strip().upper()] = str(sector).strip()
    etfs = {str(e).strip().upper() for e in (cfg.get("etfs") or []) if str(e).strip()}
    return core_sectors, etfs


def _latest_completed_session(today_ny: date) -> date:
    return previous_trading_day(today_ny)


def _fetch_raw_bars_batched(
    session_factory: sessionmaker[Session],
    client: AlpacaMarketDataClient,
    symbols: list[str],
    *,
    alias_config: SP500AliasConfig,
    start_d: date,
    end_d: date,
    batch_size: int = 20,
    force_full: bool = False,
) -> tuple[int, int]:
    """Fetch RAW SIP daily bars for ``symbols`` into ``bars_daily`` (idempotent & resumable).

    Returns ``(canonical_bars_upserted, stitched_bars_upserted)``.
    """
    # Check existing max bar dates per symbol so incremental reruns skip already-covered history
    existing_max: dict[str, date] = {}
    if not force_full:
        with session_scope(session_factory) as session:
            rows = session.execute(
                select(BarDaily.symbol, func.max(BarDaily.ts))
                .where(BarDaily.symbol.in_(symbols))
                .group_by(BarDaily.symbol)
            ).all()
        for sym, max_ts in rows:
            if max_ts is not None:
                existing_max[str(sym)] = to_ny(ensure_utc(max_ts)).date()

    # Group symbols into "full history needed" vs "incremental tail needed"
    full_needed: list[str] = []
    tail_by_start: dict[date, list[str]] = {}

    for sym in sorted(symbols):
        # Skip synthetic pre-entity IDs (e.g. SNDK_2016) or wholly excluded reused tickers (PARA)
        if "_" in sym:
            continue
        rule = alias_config.reused_tickers.get(sym)
        if rule is not None and rule.drop_bars_before is not None and rule.drop_bars_before > end_d:
            continue
        sym_end = end_d
        if rule is not None and rule.drop_bars_after is not None:
            sym_end = min(sym_end, rule.drop_bars_after)
        if sym_end < start_d:
            continue

        cur_max = existing_max.get(sym)
        if cur_max is None:
            full_needed.append(sym)
        elif cur_max < sym_end:
            # Skip already-delisted symbols whose last bar is more than 45 days before sym_end
            # unless force_full=True? No - on first run cur_max is None; on rerun for active symbols
            # cur_max is recent; fetch from cur_max + 1d -> end_d.
            resume_d = cur_max + timedelta(days=1)
            if resume_d <= sym_end:
                tail_by_start.setdefault(resume_d, []).append(sym)

    canonical_upserted = 0
    end_dt = datetime.combine(end_d + timedelta(days=1), time(0, 0), tzinfo=UTC)

    # Batch-fetch full history for newly added S&P 500 symbols
    start_dt_full = datetime.combine(start_d, time(0, 0), tzinfo=UTC)
    for i in range(0, len(full_needed), batch_size):
        batch = full_needed[i : i + batch_size]
        bars = client.fetch_bars(
            batch,
            timeframe="1Day",
            start=start_dt_full,
            end=end_dt,
            feed="sip",
            adjustment="raw",
        )
        filtered = [b for b in bars if alias_config.filter_bar_date(b.symbol, to_ny(b.ts).date())]
        if filtered:
            with session_scope(session_factory) as session:
                canonical_upserted += upsert_bars(session, filtered, timeframe="1Day")
        logger.info(
            "sp500_raw_bars_batch",
            mode="full",
            batch_idx=i // batch_size + 1,
            batch_symbols=len(batch),
            fetched=len(bars),
            kept=len(filtered),
        )

    # Batch-fetch incremental tails grouped by start date (extends core-53 to latest)
    for resume_d, tail_syms in sorted(tail_by_start.items()):
        tail_start_dt = datetime.combine(resume_d, time(0, 0), tzinfo=UTC)
        for i in range(0, len(tail_syms), batch_size):
            batch = tail_syms[i : i + batch_size]
            bars = client.fetch_bars(
                batch,
                timeframe="1Day",
                start=tail_start_dt,
                end=end_dt,
                feed="sip",
                adjustment="raw",
            )
            filtered = [
                b for b in bars if alias_config.filter_bar_date(b.symbol, to_ny(b.ts).date())
            ]
            if filtered:
                with session_scope(session_factory) as session:
                    canonical_upserted += upsert_bars(session, filtered, timeframe="1Day")

    # Clean up any previously stored out-of-window bars for reused tickers (idempotent guard)
    with session_scope(session_factory) as session:
        for sym, rule in alias_config.reused_tickers.items():
            if rule.drop_bars_after is not None:
                cutoff_after = datetime.combine(
                    rule.drop_bars_after + timedelta(days=1), time(0, 0), tzinfo=UTC
                )
                session.execute(
                    delete(BarDaily).where(BarDaily.symbol == sym, BarDaily.ts >= cutoff_after)
                )
            if rule.drop_bars_before is not None:
                cutoff_before = datetime.combine(rule.drop_bars_before, time(0, 0), tzinfo=UTC)
                session.execute(
                    delete(BarDaily).where(BarDaily.symbol == sym, BarDaily.ts < cutoff_before)
                )

    # Fetch pre-cutover raw bars for verified 1:1 stitched renames -> canonical_symbol
    stitched_upserted = 0
    for st in alias_config.stitched_renames:
        if st.cutover_date <= start_d:
            continue
        st_end = min(st.cutover_date - timedelta(days=1), end_d)
        if st_end < start_d:
            continue
        raw_old = client.fetch_bars(
            [st.old_symbol],
            timeframe="1Day",
            start=datetime.combine(start_d, time(0, 0), tzinfo=UTC),
            end=datetime.combine(st_end + timedelta(days=1), time(0, 0), tzinfo=UTC),
            feed="sip",
            adjustment="raw",
        )
        remapped = [
            BarRecord(
                symbol=st.canonical_symbol,
                ts=b.ts,
                open=b.open,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
                vwap=b.vwap,
                trade_count=b.trade_count,
                source=b.source,
                ingested_at=b.ingested_at,
            )
            for b in raw_old
            if to_ny(b.ts).date() < st.cutover_date
        ]
        if remapped:
            with session_scope(session_factory) as session:
                stitched_upserted += upsert_bars(session, remapped, timeframe="1Day")
        logger.info(
            "sp500_stitched_rename_bars",
            old_symbol=st.old_symbol,
            canonical_symbol=st.canonical_symbol,
            cutover_date=st.cutover_date.isoformat(),
            rows=len(remapped),
        )

    return canonical_upserted, stitched_upserted


def _fetch_corporate_actions_batched(
    session_factory: sessionmaker[Session],
    client: AlpacaMarketDataClient,
    symbols: list[str],
    *,
    alias_config: SP500AliasConfig,
    start_d: date,
    end_d: date,
    batch_size: int = 25,
) -> int:
    ca_end = end_d + timedelta(days=35)
    query_syms = sorted(
        sym
        for sym in symbols
        if "_" not in sym
        and not (
            sym in alias_config.reused_tickers
            and alias_config.reused_tickers[sym].drop_bars_before is not None
            and alias_config.reused_tickers[sym].drop_bars_before > end_d  # type: ignore[operator]
        )
    )

    total_ca = 0
    for i in range(0, len(query_syms), batch_size):
        batch = query_syms[i : i + batch_size]
        actions = client.fetch_corporate_actions(batch, start=start_d, end=ca_end)
        filtered = [a for a in actions if alias_config.filter_bar_date(a.symbol, a.ex_date)]
        if filtered:
            with session_scope(session_factory) as session:
                total_ca += upsert_corporate_actions(session, filtered)

    # Clean out-of-window corporate actions for reused tickers
    with session_scope(session_factory) as session:
        for sym, rule in alias_config.reused_tickers.items():
            if rule.drop_bars_after is not None:
                session.execute(
                    delete(CorporateAction).where(
                        CorporateAction.symbol == sym,
                        CorporateAction.ex_date > rule.drop_bars_after,
                    )
                )
            if rule.drop_bars_before is not None:
                session.execute(
                    delete(CorporateAction).where(
                        CorporateAction.symbol == sym,
                        CorporateAction.ex_date < rule.drop_bars_before,
                    )
                )

    # Pre-cutover corporate actions for stitched renames -> remap to canonical_symbol
    for st in alias_config.stitched_renames:
        if st.cutover_date <= start_d:
            continue
        old_actions = client.fetch_corporate_actions(
            [st.old_symbol],
            start=start_d,
            end=st.cutover_date + timedelta(days=35),
        )
        remapped = [
            CorporateActionRecord(
                symbol=st.canonical_symbol,
                ex_date=a.ex_date,
                action_type=a.action_type,
                ratio=a.ratio,
                cash_amount=a.cash_amount,
            )
            for a in old_actions
            if a.ex_date < st.cutover_date
        ]
        if remapped:
            with session_scope(session_factory) as session:
                total_ca += upsert_corporate_actions(session, remapped)

    return total_ca


def ingest_sp500_universe(
    session_factory: sessionmaker[Session],
    client: AlpacaMarketDataClient,
    *,
    sec_user_agent: str,
    data_dir: Path = Path("data/sp500"),
    sec_cache_dir: Path = Path(".cache/sec"),
    start_date: date = date(2016, 1, 1),
    end_date: date | None = None,
    holdout_start: date = date(2025, 1, 1),
    force_refresh_csv: bool = False,
    force_full_bars: bool = False,
    run_dq: bool = True,
    alert_webhook_url: str = "",
) -> SP500IngestionSummary:
    """Run the complete idempotent S&P 500 PIT ingestion pipeline."""
    today_ny = to_ny(utc_now()).date()
    resolved_end = end_date or _latest_completed_session(today_ny)
    research_end = date(holdout_start.year - 1, 12, 31)

    # Refresh historical membership CSV (incl. 2025-2026 changes)
    csv_path, wiki_rows = refresh_sp500_membership_csv(
        data_dir,
        sec_user_agent=sec_user_agent,
        force=force_refresh_csv,
        as_of=today_ny,
    )
    alias_cfg = SP500AliasConfig.from_yaml()
    sic_mapper = SicSectorMapper.from_yaml()
    membership = SP500Membership.from_csv(csv_path, alias_config=alias_cfg)
    latest_snap = membership.latest_snapshot_date()

    all_sp500_tickers = membership.all_tickers_between(start_date, latest_snap)
    research_tickers = membership.all_tickers_between(start_date, research_end)
    current_sp500 = membership.current_members()
    core_sectors, etf_symbols = _load_core_and_etf_symbols()
    active_set = set(current_sp500) | set(core_sectors.keys()) | etf_symbols

    # Resolve SEC EDGAR CIKs & 4-digit SIC sectors (<= 8 req/s, disk-cached)
    all_stocks_for_sec = sorted(set(all_sp500_tickers) | set(core_sectors.keys()))
    sec_meta = resolve_sp500_ciks_and_sectors(
        all_stocks_for_sec,
        alias_config=alias_cfg,
        sic_mapper=sic_mapper,
        sec_user_agent=sec_user_agent,
        cache_dir=sec_cache_dir,
        wiki_constituents=wiki_rows,
        max_rps=8.0,
    )

    # Upsert securities (active=True for current S&P 500 + core + ETFs; False for removed)
    sec_records: list[SecurityRecord] = []
    for sym in all_stocks_for_sec:
        meta = sec_meta[sym]
        sec_records.append(
            SecurityRecord(
                symbol=sym,
                asset_type="stock",
                name=meta.name or sym,
                sector=meta.sector,
                industry=meta.sic_description,
                exchange=meta.exchange,
                cik=meta.cik,
                active=(sym in active_set),
            )
        )
    for etf in sorted(etf_symbols):
        sec_records.append(
            SecurityRecord(
                symbol=etf,
                asset_type="etf",
                name=etf,
                sector="ETF",
                industry="ETF",
                exchange=None,
                cik=None,
                active=True,
            )
        )

    with session_scope(session_factory) as session:
        sec_upserted = upsert_securities(session, sec_records)

    # Upsert exact PIT intervals into universe_membership (universe='sp500')
    intervals = membership.membership_intervals(start_date, latest_snap)
    mem_records = [
        UniverseMembershipRecord(
            symbol=sym,
            start_date=s_d,
            end_date=e_d,
            universe="sp500",
        )
        for sym, s_d, e_d in intervals
    ]
    with session_scope(session_factory) as session:
        session.execute(delete(UniverseMembership).where(UniverseMembership.universe == "sp500"))
        mem_upserted = upsert_universe_membership(session, mem_records)

    # Fetch RAW daily bars + corporate actions through normal Alpaca ingestion client
    ingest_symbols = sorted(set(all_sp500_tickers) | set(core_sectors.keys()) | etf_symbols)
    raw_upserted, stitched_upserted = _fetch_raw_bars_batched(
        session_factory,
        client,
        ingest_symbols,
        alias_config=alias_cfg,
        start_d=start_date,
        end_d=resolved_end,
        force_full=force_full_bars,
    )
    ca_upserted = _fetch_corporate_actions_batched(
        session_factory,
        client,
        ingest_symbols,
        alias_config=alias_cfg,
        start_d=start_date,
        end_d=resolved_end,
    )

    # Data-quality checks (active daily-update universe + full sp500 OHLC/duplicate integrity)
    dq_errors = 0
    if run_dq:
        active_findings = run_data_quality_checks_from_db(
            session_factory,
            as_of_date=resolved_end,
            expected_symbols=sorted(active_set),
            alert_webhook_url=alert_webhook_url,
        )
        dq_errors += sum(1 for f in active_findings if f.severity == "error")

        # Verify OHLC envelope + zero duplicate keys across ALL ingested sp500 historical bars
        with session_scope(session_factory) as session:
            bad_ohlc_rows = session.execute(
                text(
                    """
                    SELECT symbol, ts, open, high, low, close, volume
                    FROM bars_daily
                    WHERE symbol = ANY(:syms)
                      AND (
                        open <= 0 OR high <= 0 OR low <= 0 OR close <= 0
                        OR high < low OR high < open OR high < close
                        OR low > open OR low > close OR volume < 0
                      )
                    """
                ),
                {"syms": all_sp500_tickers},
            ).all()
        if bad_ohlc_rows:
            bad_df = pd.DataFrame(
                bad_ohlc_rows, columns=["symbol", "ts", "open", "high", "low", "close", "volume"]
            )
            hist_findings = check_invalid_ohlc(bad_df) + check_duplicate_keys(bad_df)
            with session_scope(session_factory) as session:
                persist_dq_findings(session, hist_findings, alert_webhook_url=alert_webhook_url)
            dq_errors += sum(1 for f in hist_findings if f.severity == "error")

    # Coverage, sector, and missing/partial ticker audit over research window & full window
    with session_scope(session_factory) as session:
        bar_stats_rows = session.execute(
            text(
                """
                SELECT symbol, count(*) AS cnt, min(ts) AS min_ts, max(ts) AS max_ts
                FROM bars_daily
                WHERE symbol = ANY(:syms)
                GROUP BY symbol
                """
            ),
            {"syms": all_sp500_tickers},
        ).all()
        total_bars_daily = int(
            session.execute(text("SELECT count(*) FROM bars_daily")).scalar_one()
        )
        total_bars_adj = int(
            session.execute(
                text("SELECT count(*) FROM bars_daily_adj WHERE symbol = ANY(:syms)"),
                {"syms": all_sp500_tickers},
            ).scalar_one()
        )
        total_ca_db = int(
            session.execute(text("SELECT count(*) FROM corporate_actions")).scalar_one()
        )

    bar_stats: dict[str, dict[str, Any]] = {}
    for sym, cnt, min_ts, max_ts in bar_stats_rows:
        bar_stats[str(sym)] = {
            "rows": int(cnt),
            "min_date": to_ny(ensure_utc(min_ts)).date().isoformat(),
            "max_date": to_ny(ensure_utc(max_ts)).date().isoformat(),
        }

    research_spans = membership.ticker_membership_spans(start_date, research_end)
    missing_research: list[str] = []
    partial_research: list[dict[str, Any]] = []
    for sym in research_tickers:
        if sym not in bar_stats:
            missing_research.append(sym)
            continue
        m_start, m_end = research_spans[sym]
        b_min = date.fromisoformat(bar_stats[sym]["min_date"])
        b_max = date.fromisoformat(bar_stats[sym]["max_date"])
        if b_max < m_start or b_min > m_end:
            missing_research.append(sym)
        elif (b_min - m_start).days > 15 or (m_end - b_max).days > 15:
            partial_research.append(
                {
                    "symbol": sym,
                    "member_start": m_start.isoformat(),
                    "member_end": m_end.isoformat(),
                    "bar_min": b_min.isoformat(),
                    "bar_max": b_max.isoformat(),
                    "rows": bar_stats[sym]["rows"],
                }
            )

    sector_counts = Counter(sec_meta[s].sector for s in all_sp500_tickers)
    cik_mapped = sum(1 for s in all_sp500_tickers if sec_meta[s].cik)
    sector_mapped = sum(
        1 for s in all_sp500_tickers if sec_meta[s].sector != sic_mapper.default_sector
    )
    unknown_tickers = sorted(
        s for s in all_sp500_tickers if sec_meta[s].sector == sic_mapper.default_sector
    )
    research_sector_mapped = sum(
        1 for s in research_tickers if sec_meta[s].sector != sic_mapper.default_sector
    )

    audit = {
        "generated_at": utc_now().isoformat(),
        "start_date": start_date.isoformat(),
        "end_date": resolved_end.isoformat(),
        "research_end": research_end.isoformat(),
        "latest_snapshot_date": latest_snap.isoformat(),
        "total_canonical_sp500_tickers": len(all_sp500_tickers),
        "research_window_tickers": len(research_tickers),
        "current_active_sp500_members": len(current_sp500),
        "total_active_securities_for_daily_update": len(active_set),
        "db_bars_daily_total": total_bars_daily,
        "db_bars_daily_adj_sp500": total_bars_adj,
        "db_corporate_actions_total": total_ca_db,
        "canonical_renames_count": len(alias_cfg.canonical_renames),
        "stitched_renames": [
            {
                "old_symbol": st.old_symbol,
                "canonical_symbol": st.canonical_symbol,
                "cutover_date": st.cutover_date.isoformat(),
            }
            for st in alias_cfg.stitched_renames
        ],
        "reused_tickers_rules_count": len(alias_cfg.reused_tickers),
        "cik_mapped_count": cik_mapped,
        "cik_coverage_pct": round(cik_mapped / len(all_sp500_tickers) * 100.0, 2)
        if all_sp500_tickers
        else 0.0,
        "sector_mapped_count": sector_mapped,
        "sector_coverage_pct": round(sector_mapped / len(all_sp500_tickers) * 100.0, 2)
        if all_sp500_tickers
        else 0.0,
        "research_sector_coverage_pct": round(
            research_sector_mapped / len(research_tickers) * 100.0, 2
        )
        if research_tickers
        else 0.0,
        "sector_distribution": dict(sorted(sector_counts.items())),
        "unknown_sector_tickers": unknown_tickers,
        "research_usable_tickers": len(research_tickers) - len(missing_research),
        "research_missing_tickers_count": len(missing_research),
        "research_missing_tickers": sorted(missing_research),
        "research_partial_tickers_count": len(partial_research),
        "research_partial_tickers": partial_research,
        "dq_errors_count": dq_errors,
    }
    audit_path = data_dir / "ingestion_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    summary = SP500IngestionSummary(
        csv_path=str(csv_path),
        audit_path=str(audit_path),
        latest_snapshot_date=latest_snap,
        start_date=start_date,
        end_date=resolved_end,
        total_canonical_tickers=len(all_sp500_tickers),
        research_window_tickers=len(research_tickers),
        current_active_sp500=len(current_sp500),
        securities_upserted=sec_upserted,
        membership_rows_upserted=mem_upserted,
        raw_bars_upserted=raw_upserted,
        stitched_bars_upserted=stitched_upserted,
        corporate_actions_upserted=ca_upserted,
        cik_mapped_count=cik_mapped,
        sector_mapped_count=sector_mapped,
        unknown_sector_count=len(unknown_tickers),
        research_missing_tickers=len(missing_research),
        research_partial_tickers=len(partial_research),
        dq_errors_count=dq_errors,
    )
    logger.info(
        "sp500_universe_ingestion_complete",
        total_tickers=summary.total_canonical_tickers,
        research_tickers=summary.research_window_tickers,
        active_sp500=summary.current_active_sp500,
        raw_bars_upserted=summary.raw_bars_upserted,
        stitched_bars_upserted=summary.stitched_bars_upserted,
        ca_upserted=summary.corporate_actions_upserted,
        cik_mapped=summary.cik_mapped_count,
        sector_mapped=summary.sector_mapped_count,
        missing_research=summary.research_missing_tickers,
        partial_research=summary.research_partial_tickers,
        dq_errors=summary.dq_errors_count,
    )
    return summary
