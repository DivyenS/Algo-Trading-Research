"""FastAPI application for the ingestion service (health, manual trigger, scheduler lifespan)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from common.db import check_db_connection, create_db_engine, create_session_factory
from common.logging import configure_logging, get_logger
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.daily_update import run_daily_update
from ingestion.scheduler import create_ingestion_scheduler, record_heartbeat
from ingestion.settings import IngestionSettings


class HealthResponse(BaseModel):
    """Health check response payload for the ingestion service."""

    status: Literal["ok", "degraded"]
    service: Literal["ingestion"] = "ingestion"
    db_ok: bool


class DailyUpdateRequest(BaseModel):
    """Request body for manually triggering a daily update job."""

    target_date: date | None = None
    symbols: list[str] | None = None
    run_dq: bool = True


class DailyUpdateResponse(BaseModel):
    """Response payload from the daily update job."""

    target_date: date
    skipped_holiday: bool
    bars_upserted: int
    corporate_actions_upserted: int
    dq_findings_count: int
    dq_errors_count: int


def create_app(
    settings: IngestionSettings | None = None,
    *,
    db_health_check: Callable[[], bool] | None = None,
) -> FastAPI:
    """Create and configure the ingestion FastAPI application."""
    cfg = settings or IngestionSettings()
    configure_logging("ingestion", cfg.log_level)
    logger = get_logger("ingestion.app")

    engine = None if db_health_check is not None else create_db_engine(cfg)
    session_factory = create_session_factory(engine) if engine is not None else None

    def _check_db() -> bool:
        if db_health_check is not None:
            return db_health_check()
        assert engine is not None
        return check_db_connection(engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        scheduler = None
        if cfg.ingestion_scheduler_enabled and session_factory is not None:
            try:
                record_heartbeat(session_factory, service="ingestion", status="ok")
            except Exception as exc:
                logger.warning("startup_heartbeat_failed", error=str(exc))
            scheduler = create_ingestion_scheduler(cfg, session_factory)
            scheduler.start()
            logger.info("ingestion_scheduler_started")
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.shutdown(wait=False)
                logger.info("ingestion_scheduler_stopped")

    app = FastAPI(
        title="Trading Platform - Ingestion Service",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> JSONResponse:
        """Report service liveness and database connectivity."""
        db_ok = _check_db()
        payload = HealthResponse(status="ok" if db_ok else "degraded", db_ok=db_ok)
        code = status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        logger.debug("health_checked", db_ok=db_ok, status_code=code)
        return JSONResponse(status_code=code, content=payload.model_dump())

    @app.post("/jobs/daily-update", response_model=DailyUpdateResponse)
    def trigger_daily_update(req: DailyUpdateRequest) -> DailyUpdateResponse:
        """Manually trigger the 17:00 NY daily SIP update job."""
        if session_factory is None:
            raise HTTPException(status_code=503, detail="Database session factory unavailable.")
        if not cfg.alpaca_api_key or not cfg.alpaca_secret_key:
            raise HTTPException(status_code=400, detail="Alpaca API credentials not configured.")

        with AlpacaMarketDataClient(
            cfg.alpaca_api_key,
            cfg.alpaca_secret_key,
            max_calls_per_min=cfg.alpaca_rate_limit_per_min,
        ) as client:
            result = run_daily_update(
                session_factory,
                client,
                target_date=req.target_date,
                symbols=req.symbols,
                feed=cfg.alpaca_hist_feed,
                run_dq=req.run_dq,
                alert_webhook_url=cfg.alert_webhook_url,
            )

        return DailyUpdateResponse(
            target_date=result.target_date,
            skipped_holiday=result.skipped_holiday,
            bars_upserted=result.bars_upserted,
            corporate_actions_upserted=result.corporate_actions_upserted,
            dq_findings_count=result.dq_findings_count,
            dq_errors_count=result.dq_errors_count,
        )

    return app


app = create_app()
