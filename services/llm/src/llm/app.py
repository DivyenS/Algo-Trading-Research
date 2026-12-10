"""FastAPI application for the LLM signal, ingestion & cited explanation service."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import Engine, select

from common.db import check_db_connection, create_db_engine, create_session_factory, session_scope
from common.logging import configure_logging, get_logger
from common.models import Document, LLMExtraction
from common.time_utils import ensure_utc, parse_date, parse_utc, utc_now
from llm.client import BudgetExceededError, LLMClient, PostgresLLMCache
from llm.explainer import (
    DecisionExplanationResponse,
    create_readonly_db_engine,
    explain_decision,
)
from llm.extractor import DocumentExtractor
from llm.live import LiveLatencyStats, start_llm_scheduler
from llm.news_features import NewsFeaturesResponse, query_news_features_from_db
from llm.news_ingestion import ingest_news_pipeline
from llm.sec_ingestion import ingest_universe_filings
from llm.settings import LLMSettings

_GUIDANCE_MAP: dict[str, float] = {
    "raised": 1.0,
    "maintained": 0.0,
    "none": 0.0,
    "lowered": -1.0,
    "withdrawn": -1.0,
}
_VS_GUIDANCE_MAP: dict[str, float] = {"above": 1.0, "in_line": 0.0, "n/a": 0.0, "below": -1.0}


class HealthResponse(BaseModel):
    """Health check response payload for the LLM service."""

    status: Literal["ok", "degraded"]
    service: Literal["llm"] = "llm"
    provider: str
    provider_reachable: bool
    provider_status: str
    daily_budget_usd: float
    spent_today_usd: float
    remaining_usd: float
    db_ok: bool


def _default_form_types() -> list[Literal["8-K", "10-K", "10-Q"]]:
    return ["8-K", "10-K", "10-Q"]


class IngestFilingsRequest(BaseModel):
    """Request body for ``POST /ingest/filings``."""

    symbols: list[str] | None = None
    start: date = Field(default=date(2016, 1, 1))
    end: date | None = None
    form_types: list[Literal["8-K", "10-K", "10-Q"]] = Field(default_factory=_default_form_types)
    max_filings_per_type: int | None = Field(default=None, ge=1)


class IngestFilingsResponse(BaseModel):
    """Response payload for ``POST /ingest/filings``."""

    symbols_processed: int
    filings_seen: int
    parent_docs_upserted: int
    child_sections_upserted: int
    errors: int


class IngestNewsRequest(BaseModel):
    """Request body for ``POST /ingest/news``."""

    symbols: list[str] | None = None
    start: datetime | None = None
    end: datetime | None = None
    fetch_api: bool = True


class IngestNewsResponse(BaseModel):
    """Response payload for ``POST /ingest/news``."""

    files_read: int
    raw_articles_seen: int
    exact_duplicates_skipped: int
    near_duplicates_skipped: int
    documents_upserted: int
    embeddings_upserted: int


class ExtractDocumentResponse(BaseModel):
    """Response payload for ``POST /extract/{document_id}``."""

    document_id: int
    schema_name: str
    prompt_version: str
    model: str
    valid: bool
    output: dict[str, Any]
    error: str | None
    confidence: float | None
    attempts: int
    cache_hit: bool
    cost_usd: float
    latency_ms: int


class PeadSignalItem(BaseModel):
    """Single point-in-time ``llm_pead`` signal item."""

    symbol: str
    document_id: int
    available_at: datetime
    score: float
    side: int
    guidance_direction: str
    tone: float
    model: str


class PeadSignalsResponse(BaseModel):
    """Response payload for ``GET /signals/llm_pead?date=``."""

    as_of_date: date
    signals: list[PeadSignalItem]


def _score_earnings_dict(out: dict[str, Any]) -> float:
    g = _GUIDANCE_MAP.get(str(out.get("guidance_direction", "none")).lower(), 0.0)
    r = _VS_GUIDANCE_MAP.get(str(out.get("revenue_vs_prior_guidance", "n/a")).lower(), 0.0)
    e = _VS_GUIDANCE_MAP.get(str(out.get("eps_vs_prior_guidance", "n/a")).lower(), 0.0)
    t = max(-1.0, min(1.0, float(out.get("tone", 0.0) or 0.0)))
    return round(max(-1.0, min(1.0, 0.40 * g + 0.30 * t + 0.15 * r + 0.15 * e)), 6)


def _query_pead_signals_for_date(engine: Engine, as_of: date) -> list[PeadSignalItem]:
    cutoff_utc = datetime.combine(as_of, time(23, 59, 59), tzinfo=UTC)
    window_start = cutoff_utc - timedelta(days=60)
    sf = create_session_factory(engine)
    with session_scope(sf) as session:
        rows = session.execute(
            select(
                Document.id,
                Document.symbol,
                Document.available_at,
                LLMExtraction.output,
                LLMExtraction.model,
            )
            .join(LLMExtraction, LLMExtraction.document_id == Document.id)
            .where(
                LLMExtraction.schema_name == "EarningsRelease",
                LLMExtraction.valid.is_(True),
                Document.symbol.is_not(None),
                Document.available_at >= window_start,
                Document.available_at <= cutoff_utc,
            )
            .order_by(Document.available_at.desc())
        ).all()

    latest_by_sym: dict[str, PeadSignalItem] = {}
    for doc_id, sym, avail, out, model in rows:
        sym_u = str(sym).strip().upper()
        if sym_u in latest_by_sym:
            continue
        out_dict = dict(out or {})
        sc = _score_earnings_dict(out_dict)
        side = 1 if sc >= 0.25 else (-1 if sc <= -0.25 else 0)
        latest_by_sym[sym_u] = PeadSignalItem(
            symbol=sym_u,
            document_id=int(doc_id),
            available_at=ensure_utc(avail),
            score=sc,
            side=side,
            guidance_direction=str(out_dict.get("guidance_direction", "none")),
            tone=float(out_dict.get("tone", 0.0) or 0.0),
            model=str(model),
        )
    return sorted(latest_by_sym.values(), key=lambda x: (-x.score, x.symbol))


def create_app(
    settings: LLMSettings | None = None,
    *,
    db_health_check: Callable[[], bool] | None = None,
    db_engine: Engine | None = None,
    readonly_engine: Engine | None = None,
    llm_client: LLMClient | None = None,
    enable_scheduler: bool = False,
) -> FastAPI:
    """Create and configure the LLM FastAPI application."""
    cfg = settings or LLMSettings()
    configure_logging("llm", cfg.log_level)
    logger = get_logger("llm.app")

    engine = (
        db_engine
        if db_engine is not None
        else (None if db_health_check is not None else create_db_engine(cfg))
    )
    ro_engine = (
        readonly_engine
        if readonly_engine is not None
        else (None if db_health_check is not None else create_readonly_db_engine(cfg))
    )
    stats = LiveLatencyStats()

    def _get_engine() -> Engine:
        if engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database engine not initialized.",
            )
        return engine

    def _get_ro_engine() -> Engine:
        if ro_engine is not None:
            return ro_engine
        return _get_engine()

    def _get_llm_client() -> LLMClient:
        if llm_client is not None:
            return llm_client
        cache = PostgresLLMCache(_get_engine()) if engine is not None else None
        return LLMClient(cfg, cache=cache)

    def _check_db() -> bool:
        if db_health_check is not None:
            return db_health_check()
        assert engine is not None
        return check_db_connection(engine)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        scheduler = None
        if enable_scheduler and engine is not None:
            try:
                scheduler = start_llm_scheduler(engine, cfg, stats=stats)
            except Exception as exc:
                logger.warning("llm_scheduler_start_failed", error=str(exc))
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.shutdown(wait=False)

    app = FastAPI(
        title="Trading Platform - LLM Service",
        version="0.2.0",
        lifespan=_lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> JSONResponse:
        """Report service liveness, provider reachability, budget status, and DB connectivity."""
        db_ok = _check_db()
        client_tmp = llm_client or LLMClient(
            cfg, cache=PostgresLLMCache(engine) if (engine is not None and db_ok) else None
        )
        reachable, p_status = client_tmp.check_provider_reachable()
        budget = (
            client_tmp.daily_budget_status()
            if (llm_client is not None or db_ok)
            else {
                "spent_today_usd": 0.0,
                "daily_budget_usd": float(cfg.llm_daily_budget_usd),
                "remaining_usd": float(cfg.llm_daily_budget_usd),
            }
        )
        if llm_client is None:
            client_tmp.close()

        payload = HealthResponse(
            status="ok" if db_ok else "degraded",
            provider=cfg.llm_provider,
            provider_reachable=reachable,
            provider_status=p_status,
            daily_budget_usd=float(budget["daily_budget_usd"]),
            spent_today_usd=float(budget["spent_today_usd"]),
            remaining_usd=float(budget["remaining_usd"]),
            db_ok=db_ok,
        )
        code = status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        logger.debug("health_checked", db_ok=db_ok, status_code=code)
        return JSONResponse(status_code=code, content=payload.model_dump())

    @app.post("/ingest/filings", response_model=IngestFilingsResponse)
    def ingest_filings_endpoint(req: IngestFilingsRequest) -> IngestFilingsResponse:
        """Ingest SEC EDGAR 8-K (Item 2.02 EX-99.1) + 10-K/10-Q filings."""
        res = ingest_universe_filings(
            _get_engine(),
            cfg,
            symbols=req.symbols,
            start=req.start,
            end=req.end,
            form_types=req.form_types,
            max_filings_per_type=req.max_filings_per_type,
        )
        return IngestFilingsResponse(
            symbols_processed=res.symbols_processed,
            filings_seen=res.filings_seen,
            parent_docs_upserted=res.parent_docs_upserted,
            child_sections_upserted=res.child_sections_upserted,
            errors=res.errors,
        )

    @app.post("/ingest/news", response_model=IngestNewsResponse)
    def ingest_news_endpoint(req: IngestNewsRequest) -> IngestNewsResponse:
        """Ingest historical Parquet news + incremental Alpaca News API with dedup."""
        res = ingest_news_pipeline(
            _get_engine(),
            cfg,
            symbols=req.symbols,
            start=req.start,
            end=req.end,
            fetch_api=req.fetch_api,
        )
        return IngestNewsResponse(
            files_read=res.files_read,
            raw_articles_seen=res.raw_articles_seen,
            exact_duplicates_skipped=res.exact_duplicates_skipped,
            near_duplicates_skipped=res.near_duplicates_skipped,
            documents_upserted=res.documents_upserted,
            embeddings_upserted=res.embeddings_upserted,
        )

    @app.post("/extract/{document_id}", response_model=ExtractDocumentResponse)
    def extract_document_endpoint(
        document_id: int,
        schema_name: str | None = Query(default=None),
        prompt_version: str = Query(default="v1"),
    ) -> ExtractDocumentResponse:
        """Run cached & budgeted structured extraction on a stored document."""
        eng = _get_engine()
        client_inst = _get_llm_client()
        owns = llm_client is None
        try:
            extractor = DocumentExtractor(client_inst, prompts_dir=cfg.llm_prompts_dir)
            outcome = extractor.extract_and_persist_document(
                eng,
                document_id,
                schema_name=schema_name,
                prompt_version=prompt_version,
            )
            return ExtractDocumentResponse(
                document_id=document_id,
                schema_name=outcome.schema_name,
                prompt_version=outcome.prompt_version,
                model=outcome.model,
                valid=outcome.valid,
                output=outcome.output,
                error=outcome.error,
                confidence=outcome.confidence,
                attempts=outcome.attempts,
                cache_hit=outcome.cache_hit,
                cost_usd=outcome.cost_usd,
                latency_ms=outcome.latency_ms,
            )
        except LookupError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except BudgetExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        finally:
            if owns:
                client_inst.close()

    @app.get("/signals/llm_pead", response_model=PeadSignalsResponse)
    def signals_llm_pead(
        date_str: str | None = Query(default=None, alias="date"),
    ) -> PeadSignalsResponse:
        """Return point-in-time LLM-PEAD signals as of ``date``."""
        as_of = parse_date(date_str) if date_str else utc_now().date()
        sigs = _query_pead_signals_for_date(_get_engine(), as_of)
        return PeadSignalsResponse(as_of_date=as_of, signals=sigs)

    @app.get("/features/news", response_model=NewsFeaturesResponse)
    def features_news(
        symbol: str = Query(..., min_length=1),
        ts: str | None = Query(default=None),
    ) -> NewsFeaturesResponse:
        """Return point-in-time news features using ``available_at <= ts``."""
        as_of = parse_utc(ts) if ts else utc_now()
        return query_news_features_from_db(_get_engine(), symbol=symbol, ts=as_of)

    @app.get("/explain/{decision_id}", response_model=DecisionExplanationResponse)
    def explain_decision_endpoint(decision_id: int) -> DecisionExplanationResponse:
        """Explain a decision reading via ``readonly`` DB role with verified citations."""
        client_inst = _get_llm_client() if llm_client is not None else None
        try:
            return explain_decision(
                _get_ro_engine(),
                decision_id,
                llm_client=client_inst,
            )
        except LookupError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return app


app = create_app(enable_scheduler=True)
