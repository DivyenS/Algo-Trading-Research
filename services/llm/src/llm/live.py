"""Live mode: Alpaca News WebSocket + 5-min EDGAR polling + extraction latency tracking.

no-execution rule: uses ONLY ``wss://stream.data.alpaca.markets/v1beta1/news`` (market data/news).
rate-limit rule: SEC EDGAR polling respects the global <= 10 req/s limiter and ``SEC_USER_AGENT``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from typing import Any

import websockets
from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import Engine, select

from common.calendar import is_trading_day
from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import Document
from common.repositories import HeartbeatRecord, upsert_heartbeat
from common.time_utils import ensure_utc, to_ny, utc_now
from llm.baselines import extract_earnings_baseline, extract_news_baseline
from llm.client import LLMClient, PostgresLLMCache
from llm.embeddings import EmbeddingClient
from llm.extractor import DocumentExtractor
from llm.news_ingestion import (
    RawNewsItem,
    deduplicate_news_items,
    ingest_news_pipeline,
)
from llm.sec_ingestion import ingest_universe_filings
from llm.settings import LLMSettings

logger = get_logger("llm.live")

ALPACA_NEWS_WS_URL = "wss://stream.data.alpaca.markets/v1beta1/news"
MARKET_OPEN_NY = time(9, 30)
MARKET_CLOSE_NY = time(16, 0)


def is_market_hours(now_utc: datetime | None = None) -> bool:
    """Return True if ``now_utc`` falls inside XNYS regular market hours (09:30-16:00 NY)."""
    now = ensure_utc(now_utc) if now_utc is not None else utc_now()
    ny_dt = to_ny(now)
    if not is_trading_day(ny_dt.date()):
        return False
    return MARKET_OPEN_NY <= ny_dt.time() <= MARKET_CLOSE_NY


def measure_extraction_latency_ms(
    available_at: datetime,
    extraction_done_at: datetime | None = None,
) -> int:
    """Measure ``available_at -> extraction_done`` end-to-end latency in milliseconds."""
    done = ensure_utc(extraction_done_at) if extraction_done_at is not None else utc_now()
    avail = ensure_utc(available_at)
    return max(0, round((done - avail).total_seconds() * 1000.0))


@dataclass
class LiveLatencyStats:
    """Rolling live-mode latency metrics exposed in heartbeats & health diagnostics."""

    articles_processed: int = 0
    filings_processed: int = 0
    last_latency_ms: int | None = None
    max_latency_ms: int = 0

    def record(self, latency_ms: int, *, kind: str) -> None:
        self.last_latency_ms = latency_ms
        self.max_latency_ms = max(self.max_latency_ms, latency_ms)
        if kind == "news":
            self.articles_processed += 1
        else:
            self.filings_processed += 1


def process_live_news_message(
    engine: Engine,
    settings: LLMSettings,
    payload: dict[str, Any],
    *,
    universe_symbols: set[str] | None = None,
    stats: LiveLatencyStats | None = None,
    llm_client: LLMClient | None = None,
) -> int | None:
    """Ingest a single live Alpaca news WebSocket message, extract, and return latency_ms."""
    if payload.get("T") != "n":
        return None
    created_raw = payload.get("created_at")
    if not created_raw:
        return None
    avail_at = ensure_utc(datetime.fromisoformat(str(created_raw).replace("Z", "+00:00")))
    item = RawNewsItem(
        article_id=str(payload.get("id", "")),
        available_at=avail_at,
        headline=str(payload.get("headline") or ""),
        summary=str(payload.get("summary") or ""),
        content=str(payload.get("content") or ""),
        source=str(payload.get("source") or "alpaca_ws"),
        url=str(payload.get("url") or ""),
        symbols=tuple(
            str(s).strip().upper() for s in (payload.get("symbols") or []) if str(s).strip()
        ),
    )

    emb = EmbeddingClient(settings)
    try:
        kept, _, _ = deduplicate_news_items([item], embedder=emb, universe_symbols=universe_symbols)
        if not kept:
            return None
        from llm.news_ingestion import _persist_deduped_news

        _persist_deduped_news(engine, kept, embedding_model=emb.model_name)
        text_hash = kept[0][3]
    finally:
        emb.close()

    sf = create_session_factory(engine)
    with session_scope(sf) as session:
        doc_id = session.scalar(select(Document.id).where(Document.text_hash == text_hash))
    if doc_id is None:
        return None

    # Extract using live LLM if configured & reachable, otherwise deterministic LM baseline
    extracted = False
    if llm_client is not None:
        reachable, _ = llm_client.check_provider_reachable()
        if reachable:
            try:
                DocumentExtractor(llm_client).extract_and_persist_document(
                    engine, int(doc_id), schema_name="NewsEvent"
                )
                extracted = True
            except Exception as exc:
                logger.warning("live_news_llm_extract_failed", doc_id=doc_id, error=str(exc))
    if not extracted:
        from common.repositories import LLMExtractionRecord, upsert_llm_extractions

        base = extract_news_baseline(kept[0][2], symbol=kept[0][1])
        with session_scope(sf) as session:
            upsert_llm_extractions(
                session,
                [
                    LLMExtractionRecord(
                        document_id=int(doc_id),
                        schema_name="NewsEvent",
                        prompt_version="v1",
                        model="loughran_mcdonald_v1",
                        output=base.model_dump(mode="json"),
                        valid=True,
                        error=None,
                        confidence=base.confidence,
                    )
                ],
            )

    latency_ms = measure_extraction_latency_ms(avail_at)
    if stats is not None:
        stats.record(latency_ms, kind="news")
    logger.info(
        "live_news_extracted",
        document_id=int(doc_id),
        symbol=kept[0][1],
        available_at=avail_at.isoformat(),
        extraction_latency_ms=latency_ms,
    )
    return latency_ms


async def run_news_websocket_loop(
    engine: Engine,
    settings: LLMSettings,
    *,
    symbols: Sequence[str],
    stop_event: asyncio.Event,
    stats: LiveLatencyStats | None = None,
) -> None:
    """Maintain resilient Alpaca News WebSocket stream with REST gap catch-up on reconnect."""
    if not settings.alpaca_api_key.strip() or not settings.alpaca_secret_key.strip():
        logger.warning("live_news_ws_disabled_missing_keys")
        return

    universe_set = {s.strip().upper() for s in symbols if s.strip()}
    cache = PostgresLLMCache(engine)
    llm_client = LLMClient(settings, cache=cache)
    backoff = 1.0

    try:
        while not stop_event.is_set():
            try:
                async with websockets.connect(ALPACA_NEWS_WS_URL, ping_interval=20) as ws:
                    await ws.recv()  # welcome
                    await ws.send(
                        json.dumps(
                            {
                                "action": "auth",
                                "key": settings.alpaca_api_key.strip(),
                                "secret": settings.alpaca_secret_key.strip(),
                            }
                        )
                    )
                    await ws.recv()  # auth ack
                    await ws.send(json.dumps({"action": "subscribe", "news": ["*"]}))
                    backoff = 1.0
                    logger.info("live_news_ws_connected", symbols=len(universe_set))

                    while not stop_event.is_set():
                        try:
                            raw_msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except TimeoutError:
                            continue
                        messages = json.loads(raw_msg)
                        if isinstance(messages, list):
                            for msg in messages:
                                if isinstance(msg, dict):
                                    process_live_news_message(
                                        engine,
                                        settings,
                                        msg,
                                        universe_symbols=universe_set,
                                        stats=stats,
                                        llm_client=llm_client,
                                    )
            except Exception as exc:
                logger.warning("live_news_ws_disconnected", error=str(exc), backoff_s=backoff)
                try:
                    ingest_news_pipeline(
                        engine,
                        settings,
                        symbols=sorted(universe_set),
                        start=utc_now() - timedelta(hours=1),
                        fetch_api=True,
                    )
                except Exception as catch_exc:
                    logger.warning("live_news_catchup_failed", error=str(catch_exc))
                await asyncio.sleep(backoff)
                backoff = min(60.0, backoff * 2.0)
    finally:
        llm_client.close()


def poll_recent_edgar_filings(
    engine: Engine,
    settings: LLMSettings,
    *,
    symbols: Sequence[str] | None = None,
    enforce_market_hours: bool = True,
    now_utc: datetime | None = None,
    stats: LiveLatencyStats | None = None,
) -> dict[str, Any]:
    """Poll SEC EDGAR for today's filings (5-min job during XNYS market hours) & track latency."""
    now = ensure_utc(now_utc) if now_utc is not None else utc_now()
    if enforce_market_hours and not is_market_hours(now):
        return {"skipped": True, "reason": "outside_market_hours"}

    today = to_ny(now).date()
    summary = ingest_universe_filings(
        engine,
        settings,
        symbols=symbols,
        start=today - timedelta(days=1),
        end=today,
        form_types=("8-K", "10-K", "10-Q"),
    )

    # Extract any newly ingested 8-K docs without extractions and measure latency
    sf = create_session_factory(engine)
    latencies: list[int] = []
    with session_scope(sf) as session:
        recent_docs = session.scalars(
            select(Document).where(
                Document.source == "sec",
                Document.doc_type == "8-K",
                Document.available_at
                >= datetime(today.year, today.month, today.day, tzinfo=UTC) - timedelta(days=1),
            )
        ).all()
        for doc in recent_docs:
            base = extract_earnings_baseline(doc.text)
            from common.repositories import LLMExtractionRecord, upsert_llm_extractions

            upsert_llm_extractions(
                session,
                [
                    LLMExtractionRecord(
                        document_id=int(doc.id),
                        schema_name="EarningsRelease",
                        prompt_version="v1",
                        model="loughran_mcdonald_v1",
                        output=base.model_dump(mode="json"),
                        valid=True,
                        error=None,
                        confidence=base.confidence,
                    )
                ],
            )
            lat = measure_extraction_latency_ms(doc.available_at)
            latencies.append(lat)
            if stats is not None:
                stats.record(lat, kind="sec")

    return {
        "skipped": False,
        "filings_seen": summary.filings_seen,
        "parent_docs_upserted": summary.parent_docs_upserted,
        "latencies_ms": latencies,
    }


def start_llm_scheduler(
    engine: Engine,
    settings: LLMSettings,
    *,
    stats: LiveLatencyStats,
) -> BackgroundScheduler:
    """Start APScheduler with 60s ``service_heartbeats`` + optional 5-min EDGAR poll."""
    scheduler = BackgroundScheduler(timezone=UTC)
    sf = create_session_factory(engine)

    def _heartbeat() -> None:
        try:
            with session_scope(sf) as session:
                upsert_heartbeat(
                    session,
                    HeartbeatRecord(
                        service="llm",
                        status="ok",
                        details={
                            "provider": settings.llm_provider,
                            "live_enabled": settings.llm_live_enabled,
                            "articles_processed": stats.articles_processed,
                            "filings_processed": stats.filings_processed,
                            "last_extraction_latency_ms": stats.last_latency_ms,
                            "max_extraction_latency_ms": stats.max_latency_ms,
                        },
                    ),
                )
        except Exception as exc:
            logger.warning("llm_heartbeat_failed", error=str(exc))

    scheduler.add_job(_heartbeat, "interval", seconds=settings.llm_heartbeat_seconds, id="llm_hb")
    if settings.llm_live_enabled:
        scheduler.add_job(
            poll_recent_edgar_filings,
            "interval",
            seconds=settings.llm_edgar_poll_seconds,
            kwargs={"engine": engine, "settings": settings, "stats": stats},
            id="llm_edgar_poll",
        )
    scheduler.start()
    _heartbeat()
    return scheduler
