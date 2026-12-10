"""APScheduler wiring for 17:00 NY daily SIP updates and 60s heartbeats."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from sqlalchemy.orm import Session, sessionmaker

from common.db import session_scope
from common.logging import get_logger
from common.repositories import HeartbeatRecord, upsert_heartbeat
from common.time_utils import NY_TZ, utc_now
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.daily_update import run_daily_update
from ingestion.settings import IngestionSettings

logger = get_logger("ingestion.scheduler")


def record_heartbeat(
    session_factory: sessionmaker[Session],
    *,
    service: str = "ingestion",
    status: str = "ok",
    details: dict[str, Any] | None = None,
) -> None:
    """Write a service heartbeat to ``service_heartbeats``."""
    with session_scope(session_factory) as session:
        upsert_heartbeat(
            session,
            HeartbeatRecord(
                service=service,
                status=status,
                ts=utc_now(),
                details=details or {},
            ),
        )
    logger.debug("service_heartbeat_recorded", service=service, status=status)


def create_ingestion_scheduler(
    settings: IngestionSettings,
    session_factory: sessionmaker[Session],
    *,
    client_factory: Callable[[], AlpacaMarketDataClient] | None = None,
) -> BackgroundScheduler:
    """Build an APScheduler running 17:00 NY daily updates and 60s DB heartbeats."""
    scheduler = BackgroundScheduler(timezone=NY_TZ)

    def _heartbeat_job() -> None:
        try:
            record_heartbeat(
                session_factory,
                service="ingestion",
                status="ok",
                details={"hist_feed": settings.alpaca_hist_feed},
            )
        except Exception as exc:
            logger.error("heartbeat_job_failed", error=str(exc))

    def _daily_update_job() -> None:
        if not settings.alpaca_api_key or not settings.alpaca_secret_key:
            logger.warning("daily_update_skipped_missing_alpaca_keys")
            return
        factory = client_factory or (
            lambda: AlpacaMarketDataClient(
                settings.alpaca_api_key,
                settings.alpaca_secret_key,
                max_calls_per_min=settings.alpaca_rate_limit_per_min,
            )
        )
        with factory() as client:
            run_daily_update(
                session_factory,
                client,
                feed=settings.alpaca_hist_feed,
                alert_webhook_url=settings.alert_webhook_url,
            )

    scheduler.add_job(
        _daily_update_job,
        trigger=CronTrigger(day_of_week="mon-fri", hour=17, minute=0, timezone=NY_TZ),
        id="daily_sip_update_1700_ny",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _heartbeat_job,
        trigger=IntervalTrigger(seconds=settings.ingestion_heartbeat_seconds),
        id="ingestion_heartbeat",
        replace_existing=True,
        max_instances=1,
    )
    return scheduler
