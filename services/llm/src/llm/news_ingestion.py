"""News ingestion from historical Parquet files + incremental Alpaca News API.

Loads ``data/alpaca/news/news_*.parquet`` first with idempotent ``text_hash`` upserts,
then optionally pulls newer articles via ``data.alpaca.markets/v1beta1/news``.
Deduplicates both exact matches (``text_hash``) and near-duplicates (embedding cosine > 0.95
within 24 hours for the same symbol).

no-execution rule: uses ONLY ``data.alpaca.markets`` (market data/news) - never trading endpoints.
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from sqlalchemy import Engine, func, select

from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import Document, Security
from common.repositories import (
    DocumentRecord,
    EmbeddingRecord,
    upsert_documents,
    upsert_embeddings,
)
from common.time_utils import ensure_utc
from llm.embeddings import EmbeddingClient
from llm.sec_ingestion import strip_html_to_text
from llm.settings import LLMSettings

logger = get_logger("llm.news_ingestion")

ALPACA_DATA_BASE_URL = "https://data.alpaca.markets"


@dataclass(frozen=True)
class RawNewsItem:
    """Normalized incoming news item from Parquet or Alpaca REST/WebSocket."""

    article_id: str
    available_at: datetime
    headline: str
    summary: str
    content: str
    source: str
    url: str
    symbols: tuple[str, ...]

    def combined_text(self) -> str:
        """Assemble clean normalized article text for hashing, embedding, and extraction."""
        parts = [self.headline.strip()]
        clean_summary = strip_html_to_text(self.summary)
        clean_content = strip_html_to_text(self.content)
        if clean_content:
            parts.append(clean_content)
        elif clean_summary:
            parts.append(clean_summary)
        return "\n\n".join(p for p in parts if p)


@dataclass(frozen=True)
class NewsIngestSummary:
    """Counters returned by news ingestion jobs."""

    files_read: int
    raw_articles_seen: int
    exact_duplicates_skipped: int
    near_duplicates_skipped: int
    documents_upserted: int
    embeddings_upserted: int


def compute_news_text_hash(symbol: str | None, text: str) -> str:
    """Deterministic SHA-256 hash for a news document keyed on symbol + normalized text."""
    norm = " ".join(text.lower().split())
    raw = f"news|{(symbol or '').upper()}|{norm}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def pick_primary_symbol(
    article_symbols: Sequence[str],
    universe_symbols: set[str] | None = None,
) -> str | None:
    """Choose the primary uppercase ticker (preferring symbols in the tracked universe)."""
    cleaned = [str(s).strip().upper() for s in article_symbols if str(s).strip()]
    if not cleaned:
        return None
    if universe_symbols:
        for sym in cleaned:
            if sym in universe_symbols:
                return sym
    return cleaned[0]


def deduplicate_news_items(
    items: Sequence[RawNewsItem],
    *,
    embedder: EmbeddingClient,
    universe_symbols: set[str] | None = None,
    near_dup_cosine: float = 0.95,
    near_dup_hours: float = 24.0,
    existing_recent: dict[str, list[tuple[datetime, np.ndarray]]] | None = None,
) -> tuple[list[tuple[RawNewsItem, str | None, str, str, list[float]]], int, int]:
    """Filter exact duplicates (``text_hash``) and near-duplicates (cosine > 0.95 within 24h).

    Returns ``(kept, exact_dup_count, near_dup_count)`` where each kept tuple is
    ``(item, primary_symbol, combined_text, text_hash, embedding_vector)``.
    """
    ordered = sorted(items, key=lambda x: ensure_utc(x.available_at))
    window = timedelta(hours=near_dup_hours)
    seen_hashes: set[str] = set()
    recent_by_sym: dict[str, list[tuple[datetime, np.ndarray]]] = {
        k: list(v) for k, v in (existing_recent or {}).items()
    }

    exact_skips = 0
    near_skips = 0
    candidates: list[tuple[RawNewsItem, str | None, str, str]] = []

    for item in ordered:
        text = item.combined_text()
        if not text:
            continue
        sym = pick_primary_symbol(item.symbols, universe_symbols)
        if universe_symbols and sym not in universe_symbols:
            continue
        th = compute_news_text_hash(sym, text)
        if th in seen_hashes:
            exact_skips += 1
            continue
        seen_hashes.add(th)
        candidates.append((item, sym, text, th))

    if not candidates:
        return [], exact_skips, near_skips

    # Batch-compute normalized embeddings for all hash-unique candidates
    all_vecs = embedder.embed_texts([c[2] for c in candidates])

    kept: list[tuple[RawNewsItem, str | None, str, str, list[float]]] = []
    for (item, sym, text, th), vec in zip(candidates, all_vecs, strict=True):
        ts = ensure_utc(item.available_at)
        vec_arr = np.asarray(vec, dtype=np.float64)
        key = sym or "__NONE__"
        bucket = recent_by_sym.setdefault(key, [])

        # Evict entries older than 24h from the rolling symbol window
        cutoff = ts - window
        if bucket and bucket[0][0] < cutoff:
            bucket[:] = [(bts, bvec) for bts, bvec in bucket if bts >= cutoff]

        is_near_dup = False
        if bucket and np.linalg.norm(vec_arr) > 1e-12:
            mat = np.vstack([bvec for _, bvec in bucket])
            sims = mat @ vec_arr
            if float(np.max(sims)) > near_dup_cosine:
                is_near_dup = True

        if is_near_dup:
            near_skips += 1
            continue

        bucket.append((ts, vec_arr))
        kept.append((item, sym, text, th, vec))

    return kept, exact_skips, near_skips


def _persist_deduped_news(
    engine: Engine,
    kept: Sequence[tuple[RawNewsItem, str | None, str, str, list[float]]],
    *,
    embedding_model: str,
    persist_embeddings: bool = True,
    chunk_size: int = 250,
) -> tuple[int, int]:
    if not kept:
        return 0, 0
    session_factory = create_session_factory(engine)
    docs_written = 0
    embs_written = 0

    for i in range(0, len(kept), chunk_size):
        chunk = kept[i : i + chunk_size]
        doc_records = [
            DocumentRecord(
                source="news",
                doc_type="news",
                symbol=sym,
                cik=None,
                accession_no=item.article_id or None,
                url=item.url or None,
                title=item.headline[:500] if item.headline else None,
                available_at=ensure_utc(item.available_at),
                text=text,
                text_hash=th,
                section=None,
                parent_id=None,
            )
            for item, sym, text, th, _ in chunk
        ]
        with session_scope(session_factory) as session:
            docs_written += upsert_documents(session, doc_records)
            if persist_embeddings:
                hashes = [r.text_hash for r in doc_records]
                id_rows = session.execute(
                    select(Document.text_hash, Document.id).where(Document.text_hash.in_(hashes))
                ).all()
                hash_to_id = {str(h): int(did) for h, did in id_rows}
                emb_records = [
                    EmbeddingRecord(
                        document_id=hash_to_id[th],
                        model=embedding_model,
                        embedding=vec,
                    )
                    for _, _, _, th, vec in chunk
                    if th in hash_to_id
                ]
                embs_written += upsert_embeddings(session, emb_records)

    return docs_written, embs_written


def _load_universe_symbols(engine: Engine, symbols: Sequence[str] | None) -> set[str] | None:
    if symbols:
        return {s.strip().upper() for s in symbols if s.strip()}
    session_factory = create_session_factory(engine)
    with session_scope(session_factory) as session:
        rows = session.scalars(select(Security.symbol)).all()
        return {str(s).strip().upper() for s in rows} if rows else None


def load_news_items_from_parquet(
    news_dir: Path,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> tuple[list[RawNewsItem], int]:
    """Read ``news_*.parquet`` files produced by ``scripts/download_alpaca.py``."""
    if not news_dir.is_dir():
        return [], 0
    files = sorted(news_dir.glob("news_*.parquet"))
    items: list[RawNewsItem] = []
    for path in files:
        df = pd.read_parquet(path)
        if df.empty:
            continue
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
        df = df.dropna(subset=["created_at"])
        if start is not None:
            df = df.loc[df["created_at"] >= ensure_utc(start)]
        if end is not None:
            df = df.loc[df["created_at"] <= ensure_utc(end)]
        for row in df.itertuples(index=False):
            raw_syms = getattr(row, "symbols", None)
            if isinstance(raw_syms, (list, tuple, np.ndarray)):
                syms = tuple(str(s).strip().upper() for s in raw_syms if str(s).strip())
            elif isinstance(raw_syms, str) and raw_syms.strip():
                syms = tuple(s.strip().upper() for s in raw_syms.split(",") if s.strip())
            else:
                syms = ()
            raw_created = getattr(row, "created_at", None)
            avail_dt = (
                raw_created.to_pydatetime().astimezone(UTC)
                if isinstance(raw_created, pd.Timestamp)
                else ensure_utc(datetime.fromisoformat(str(raw_created)))
            )
            items.append(
                RawNewsItem(
                    article_id=str(getattr(row, "id", "")),
                    available_at=avail_dt,
                    headline=str(getattr(row, "headline", "") or ""),
                    summary=str(getattr(row, "summary", "") or ""),
                    content=str(getattr(row, "content", "") or ""),
                    source=str(getattr(row, "source", "") or "alpaca"),
                    url=str(getattr(row, "url", "") or ""),
                    symbols=syms,
                )
            )
    return items, len(files)


def ingest_news_from_parquet(
    engine: Engine,
    settings: LLMSettings,
    *,
    news_dir: Path | None = None,
    symbols: Sequence[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    embedder: EmbeddingClient | None = None,
    near_dup_cosine: float = 0.95,
    near_dup_hours: float = 24.0,
    persist_embeddings: bool = True,
) -> NewsIngestSummary:
    """Ingest historical Alpaca news Parquet files with exact + 24h near-duplicate filtering."""
    target_dir = news_dir or (Path(settings.llm_data_dir) / "news")
    raw_items, files_read = load_news_items_from_parquet(target_dir, start=start, end=end)
    if not raw_items:
        return NewsIngestSummary(
            files_read=files_read,
            raw_articles_seen=0,
            exact_duplicates_skipped=0,
            near_duplicates_skipped=0,
            documents_upserted=0,
            embeddings_upserted=0,
        )

    universe = _load_universe_symbols(engine, symbols)
    emb = embedder or EmbeddingClient(settings)
    owns = embedder is None
    try:
        kept, exact_skips, near_skips = deduplicate_news_items(
            raw_items,
            embedder=emb,
            universe_symbols=universe,
            near_dup_cosine=near_dup_cosine,
            near_dup_hours=near_dup_hours,
        )
        docs_written, embs_written = _persist_deduped_news(
            engine,
            kept,
            embedding_model=emb.model_name,
            persist_embeddings=persist_embeddings,
        )
    finally:
        if owns:
            emb.close()

    logger.info(
        "news_parquet_ingested",
        files_read=files_read,
        raw_seen=len(raw_items),
        exact_skips=exact_skips,
        near_skips=near_skips,
        docs_upserted=docs_written,
        embs_upserted=embs_written,
    )
    return NewsIngestSummary(
        files_read=files_read,
        raw_articles_seen=len(raw_items),
        exact_duplicates_skipped=exact_skips,
        near_duplicates_skipped=near_skips,
        documents_upserted=docs_written,
        embeddings_upserted=embs_written,
    )


def get_latest_news_timestamp(engine: Engine) -> datetime | None:
    """Return the latest ``available_at`` stored for ``source='news'`` in ``documents``."""
    session_factory = create_session_factory(engine)
    with session_scope(session_factory) as session:
        val = session.scalar(
            select(func.max(Document.available_at)).where(Document.source == "news")
        )
        return ensure_utc(val) if val is not None else None


def fetch_alpaca_news_api(
    settings: LLMSettings,
    *,
    symbols: Sequence[str],
    start: datetime,
    end: datetime,
    http_client: httpx.Client | None = None,
) -> list[RawNewsItem]:
    """Fetch incremental news articles via ``data.alpaca.markets/v1beta1/news`` (rate-limited)."""
    if not settings.alpaca_api_key.strip() or not settings.alpaca_secret_key.strip():
        return []
    owns = http_client is None
    client = http_client or httpx.Client(timeout=30.0)
    call_times: deque[float] = deque()
    max_per_min = int(settings.llm_alpaca_rate_limit_per_min)
    headers = {
        "APCA-API-KEY-ID": settings.alpaca_api_key.strip(),
        "APCA-API-SECRET-KEY": settings.alpaca_secret_key.strip(),
    }
    by_id: dict[str, RawNewsItem] = {}
    try:
        norm_syms = sorted({s.strip().upper() for s in symbols if s.strip()})
        for i in range(0, len(norm_syms), 25):
            batch = norm_syms[i : i + 25]
            page_token: str | None = None
            while True:
                now_m = time.monotonic()
                while call_times and now_m - call_times[0] >= 60.0:
                    call_times.popleft()
                if len(call_times) >= max_per_min:
                    time.sleep(max(0.05, 60.0 - (now_m - call_times[0])))
                call_times.append(time.monotonic())

                params: dict[str, Any] = {
                    "symbols": ",".join(batch),
                    "start": ensure_utc(start).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "end": ensure_utc(end).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "include_content": "true",
                    "limit": 50,
                }
                if page_token:
                    params["page_token"] = page_token
                resp = client.get(
                    f"{ALPACA_DATA_BASE_URL}/v1beta1/news", params=params, headers=headers
                )
                resp.raise_for_status()
                payload = resp.json()
                for art in payload.get("news") or []:
                    art_id = str(art.get("id", ""))
                    if not art_id or art_id in by_id:
                        continue
                    created = pd.to_datetime(art.get("created_at"), utc=True, errors="coerce")
                    if pd.isna(created):
                        continue
                    by_id[art_id] = RawNewsItem(
                        article_id=art_id,
                        available_at=pd.Timestamp(created).to_pydatetime().astimezone(UTC),
                        headline=str(art.get("headline") or ""),
                        summary=str(art.get("summary") or ""),
                        content=str(art.get("content") or ""),
                        source=str(art.get("source") or "alpaca"),
                        url=str(art.get("url") or ""),
                        symbols=tuple(
                            str(s).strip().upper()
                            for s in (art.get("symbols") or [])
                            if str(s).strip()
                        ),
                    )
                page_token = payload.get("next_page_token")
                if not page_token:
                    break
    finally:
        if owns:
            client.close()
    return sorted(by_id.values(), key=lambda x: x.available_at)


def ingest_news_pipeline(
    engine: Engine,
    settings: LLMSettings,
    *,
    symbols: Sequence[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    fetch_api: bool = True,
    embedder: EmbeddingClient | None = None,
    http_client: httpx.Client | None = None,
    persist_embeddings: bool = True,
) -> NewsIngestSummary:
    """Full news pipeline: load Parquet files first, then incremental Alpaca REST."""
    pq_res = ingest_news_from_parquet(
        engine,
        settings,
        symbols=symbols,
        start=start,
        end=end,
        embedder=embedder,
        persist_embeddings=persist_embeddings,
    )
    if not fetch_api:
        return pq_res

    universe = _load_universe_symbols(engine, symbols)
    target_syms = sorted(universe) if universe else []
    if not target_syms:
        return pq_res

    latest_ts = get_latest_news_timestamp(engine)
    api_start = max(start, latest_ts) if (start and latest_ts) else (latest_ts or start)
    if api_start is None:
        api_start = datetime.now(UTC) - timedelta(days=7)
    api_end = ensure_utc(end) if end is not None else datetime.now(UTC)
    if api_start >= api_end:
        return pq_res

    api_items = fetch_alpaca_news_api(
        settings,
        symbols=target_syms,
        start=api_start,
        end=api_end,
        http_client=http_client,
    )
    if not api_items:
        return pq_res

    emb = embedder or EmbeddingClient(settings)
    owns = embedder is None
    try:
        kept, exact_skips, near_skips = deduplicate_news_items(
            api_items,
            embedder=emb,
            universe_symbols=universe,
        )
        docs_written, embs_written = _persist_deduped_news(
            engine,
            kept,
            embedding_model=emb.model_name,
            persist_embeddings=persist_embeddings,
        )
    finally:
        if owns:
            emb.close()

    return NewsIngestSummary(
        files_read=pq_res.files_read,
        raw_articles_seen=pq_res.raw_articles_seen + len(api_items),
        exact_duplicates_skipped=pq_res.exact_duplicates_skipped + exact_skips,
        near_duplicates_skipped=pq_res.near_duplicates_skipped + near_skips,
        documents_upserted=pq_res.documents_upserted + docs_written,
        embeddings_upserted=pq_res.embeddings_upserted + embs_written,
    )
