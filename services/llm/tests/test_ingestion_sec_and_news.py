"""Unit and integration tests for SEC EDGAR ingestion and news deduplication."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pytest
from sqlalchemy import func, select

from common.db import create_db_engine, create_session_factory, session_scope
from common.models import Document, Embedding
from llm.embeddings import EmbeddingClient, cosine_similarity, local_hashing_embedding
from llm.news_ingestion import (
    RawNewsItem,
    deduplicate_news_items,
    ingest_news_from_parquet,
)
from llm.sec_ingestion import (
    SecEdgarClient,
    SecRateLimiter,
    ingest_company_filings,
    parse_acceptance_datetime,
    split_filing_sections,
    strip_html_to_text,
)
from llm.settings import LLMSettings

FIXTURES_DIR = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "sec_edgar"


def _build_fixture_sec_transport() -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    files = {
        "CIK0000320193.json": (FIXTURES_DIR / "CIK0000320193.json").read_text(encoding="utf-8"),
        "index.json": (FIXTURES_DIR / "0000320193-24-000069_index.json").read_text(
            encoding="utf-8"
        ),
        "ex99-1_q2fy24.htm": (FIXTURES_DIR / "ex99-1_q2fy24.htm").read_text(encoding="utf-8"),
        "aapl-20240928.htm": (FIXTURES_DIR / "aapl-20240928.htm").read_text(encoding="utf-8"),
        "aapl-20240629.htm": (FIXTURES_DIR / "aapl-20240629.htm").read_text(encoding="utf-8"),
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        for name, body in files.items():
            if path.endswith(name):
                ct = "application/json" if name.endswith(".json") else "text/html"
                return httpx.Response(200, text=body, headers={"Content-Type": ct})
        return httpx.Response(404, text="not found")

    return httpx.Client(transport=httpx.MockTransport(_handler)), seen


@pytest.mark.unit
def test_sec_rate_limiter_enforces_max_10_rps() -> None:
    """rate-limit rule: SEC rate limiter validates <= 10 req/s and sleeps when called too fast."""
    with pytest.raises(ValueError):
        SecRateLimiter(max_requests_per_sec=12.0)

    slept: list[float] = []
    now_t = [100.0]

    def _mono() -> float:
        return now_t[0]

    def _sleep(sec: float) -> None:
        slept.append(sec)
        now_t[0] += sec

    limiter = SecRateLimiter(max_requests_per_sec=10.0, sleep_fn=_sleep, monotonic_fn=_mono)
    limiter.acquire()
    limiter.acquire()
    assert len(slept) == 1
    assert slept[0] == pytest.approx(0.1, abs=1e-6)


@pytest.mark.unit
def test_sec_section_splitting_and_acceptance_datetime() -> None:
    """Verify UTC acceptanceDateTime parsing and 10-K/10-Q section splitting."""
    dt_iso = parse_acceptance_datetime("2024-05-02T20:31:04.000Z")
    assert dt_iso == datetime(2024, 5, 2, 20, 31, 4, tzinfo=UTC)

    dt_compact = parse_acceptance_datetime("20240502163104")
    assert dt_compact == datetime(2024, 5, 2, 20, 31, 4, tzinfo=UTC)  # EDT -> UTC

    text_10k = strip_html_to_text((FIXTURES_DIR / "aapl-20240928.htm").read_text(encoding="utf-8"))
    secs_10k = split_filing_sections("10-K", text_10k)
    assert set(secs_10k.keys()) == {"item_1a", "item_7"}
    assert "supply chain concentration" in secs_10k["item_1a"].lower()
    assert "operating income rose" in secs_10k["item_7"].lower()

    text_10q = strip_html_to_text((FIXTURES_DIR / "aapl-20240629.htm").read_text(encoding="utf-8"))
    secs_10q = split_filing_sections("10-Q", text_10q)
    assert set(secs_10q.keys()) == {"item_2", "item_1a"}
    assert "quarterly net sales grew 5 percent" in secs_10q["item_2"].lower()
    assert "digital markets act" in secs_10q["item_1a"].lower()


@pytest.mark.unit
def test_news_deduplication_exact_and_near_duplicate_24h_window() -> None:
    """Exact hash and >0.95 cosine within 24h are dropped; >24h apart is kept."""
    base_ts = datetime(2026, 6, 1, 14, 0, tzinfo=UTC)
    text_a = (
        "Nvidia reports record quarterly data center revenue of twenty six billion dollars "
        "driven by accelerating enterprise cloud demand for Hopper and Blackwell GPU clusters "
        "across hyperscale artificial intelligence infrastructure deployments worldwide while "
        "gross margin expanded to seventy five percent and operating cash flow reached a new high"
    )
    text_near = (
        "Nvidia reports record quarterly data center revenue of twenty six billion dollars "
        "driven by accelerating enterprise cloud demand for Hopper and Blackwell GPU clusters "
        "across hyperscale artificial intelligence infrastructure deployments worldwide while "
        "gross margin expanded to seventy five percent and operating cash flow hit a new high"
    )
    assert (
        cosine_similarity(local_hashing_embedding(text_a), local_hashing_embedding(text_near))
        > 0.95
    )

    items = [
        RawNewsItem(
            article_id="1",
            available_at=base_ts,
            headline="Nvidia record quarter",
            summary="",
            content=text_a,
            source="fiscal.ai",
            url="https://example.com/1",
            symbols=("NVDA",),
        ),
        # Exact duplicate 1h later
        RawNewsItem(
            article_id="2",
            available_at=base_ts + timedelta(hours=1),
            headline="Nvidia record quarter",
            summary="",
            content=text_a,
            source="fiscal.ai",
            url="https://example.com/2",
            symbols=("NVDA",),
        ),
        # Near-duplicate 2h later (slightly tweaked wording, cosine > 0.95)
        RawNewsItem(
            article_id="3",
            available_at=base_ts + timedelta(hours=2),
            headline="Nvidia record quarter update",
            summary="",
            content=text_near,
            source="fiscal.ai",
            url="https://example.com/3",
            symbols=("NVDA",),
        ),
        # Same near-duplicate wording 30h later (> 24h window -> must be kept!)
        RawNewsItem(
            article_id="4",
            available_at=base_ts + timedelta(hours=30),
            headline="Nvidia record quarter followup",
            summary="",
            content=text_near + " next day recap",
            source="fiscal.ai",
            url="https://example.com/4",
            symbols=("NVDA",),
        ),
    ]

    emb = EmbeddingClient(LLMSettings(llm_embedding_backend="local_hashing"))
    kept, exact_skips, near_skips = deduplicate_news_items(
        items,
        embedder=emb,
        universe_symbols={"NVDA"},
        near_dup_cosine=0.95,
        near_dup_hours=24.0,
    )
    assert exact_skips == 1
    assert near_skips == 1
    assert [k[0].article_id for k in kept] == ["1", "4"]


@pytest.mark.integration
def test_sec_edgar_fixture_ingestion_and_idempotency() -> None:
    """Recorded HTTP fixtures for AAPL; parent+child sections; re-run adds 0 dupes."""
    settings = LLMSettings()
    engine = create_db_engine(settings)
    http_client, seen = _build_fixture_sec_transport()
    sec_client = SecEdgarClient(
        "Test User test@example.com",
        max_requests_per_sec=10.0,
        http_client=http_client,
        rate_limiter=SecRateLimiter(10.0, sleep_fn=lambda _: None),
    )

    test_accs = [
        "0000320193-99-000069",
        "0000320193-99-000123",
        "0000320193-99-000081",
    ]
    sf = create_session_factory(engine)
    try:
        r1 = ingest_company_filings(
            engine,
            sec_client,
            symbol="AAPL",
            cik="0000320193",
            start=date(2024, 1, 1),
            end=date(2024, 12, 31),
        )
        # 8-K Item 5.07 is excluded; 3 filings ingested (8-K 2.02, 10-K, 10-Q)
        assert r1.filings_seen == 3
        assert r1.parent_docs_upserted == 3
        assert r1.child_sections_upserted == 4  # 10-K (item_1a, item_7) + 10-Q (item_2, item_1a)
        assert all(req.headers.get("user-agent") == "Test User test@example.com" for req in seen)

        with session_scope(sf) as session:
            count_after_1 = session.scalar(
                select(func.count())
                .select_from(Document)
                .where(Document.accession_no.in_(test_accs))
            )
            docs = session.scalars(
                select(Document).where(Document.accession_no.in_(test_accs))
            ).all()
            doc_8k = next(d for d in docs if d.doc_type == "8-K")
            assert doc_8k.available_at == datetime(2024, 5, 2, 20, 31, 4, tzinfo=UTC)
            assert "110 billion share repurchase" in doc_8k.text.lower()

        # Re-run: must not create duplicate rows
        ingest_company_filings(
            engine,
            sec_client,
            symbol="AAPL",
            cik="0000320193",
            start=date(2024, 1, 1),
            end=date(2024, 12, 31),
        )
        with session_scope(sf) as session:
            count_after_2 = session.scalar(
                select(func.count())
                .select_from(Document)
                .where(Document.accession_no.in_(test_accs))
            )
            assert count_after_1 == 7
            assert count_after_2 == 7
    finally:
        # Clean up fixture rows from live DB so we never pollute production tables
        with session_scope(sf) as session:
            for d in session.scalars(
                select(Document).where(
                    Document.accession_no.in_(test_accs),
                    Document.parent_id.is_(None),
                )
            ).all():
                session.delete(d)
        engine.dispose()


@pytest.mark.integration
def test_news_parquet_ingestion_idempotent_with_embeddings(tmp_path: Path) -> None:
    """Integration: loading Parquet twice gives identical document & embedding counts."""
    settings = LLMSettings(llm_embedding_backend="local_hashing")
    engine = create_db_engine(settings)
    sf = create_session_factory(engine)
    news_dir = tmp_path / "news"
    news_dir.mkdir()
    df = pd.DataFrame(
        [
            {
                "id": "synth_test_news_1",
                "created_at": pd.Timestamp("2026-07-01T15:00:00Z"),
                "updated_at": pd.Timestamp("2026-07-01T15:00:00Z"),
                "headline": "Synthetic integration news item one",
                "summary": "Cloud bookings accelerated strongly.",
                "content": "Synthetic integration test full body for Microsoft Azure growth.",
                "author": "Test",
                "source": "fiscal.ai",
                "url": "https://example.com/synth1",
                "symbols": ["MSFT"],
            },
            {
                "id": "synth_test_news_2",
                "created_at": pd.Timestamp("2026-07-01T15:30:00Z"),
                "updated_at": pd.Timestamp("2026-07-01T15:30:00Z"),
                "headline": "Synthetic integration news item two",
                "summary": "New semiconductor fab investment.",
                "content": ("Synthetic integration test distinct semiconductor fab announcement."),
                "author": "Test",
                "source": "fiscal.ai",
                "url": "https://example.com/synth2",
                "symbols": ["NVDA"],
            },
        ]
    )
    df.to_parquet(news_dir / "news_2026.parquet", index=False)

    test_ids = ["synth_test_news_1", "synth_test_news_2"]
    try:
        s1 = ingest_news_from_parquet(engine, settings, news_dir=news_dir, symbols=["MSFT", "NVDA"])
        s2 = ingest_news_from_parquet(engine, settings, news_dir=news_dir, symbols=["MSFT", "NVDA"])
        assert s1.documents_upserted == 2
        assert s2.documents_upserted == 2
        with session_scope(sf) as session:
            doc_ids = list(
                session.scalars(
                    select(Document.id).where(Document.accession_no.in_(test_ids))
                ).all()
            )
            assert len(doc_ids) == 2
            emb_cnt = session.scalar(
                select(func.count())
                .select_from(Embedding)
                .where(Embedding.document_id.in_(doc_ids))
            )
            assert emb_cnt == 2
    finally:
        with session_scope(sf) as session:
            for d in session.scalars(
                select(Document).where(Document.accession_no.in_(test_ids))
            ).all():
                session.delete(d)
        engine.dispose()
