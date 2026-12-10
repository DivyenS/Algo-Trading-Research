"""Ingestion service settings."""

from pydantic import field_validator

from common.settings import BaseAppSettings

ALPACA_FREE_PLAN_MAX_CALLS_PER_MIN = 200
ALPACA_FREE_PLAN_MAX_WS_SYMBOLS = 30


class IngestionSettings(BaseAppSettings):
    """Settings for the market data ingestion service."""

    ingestion_host: str = "0.0.0.0"
    ingestion_port: int = 8001
    ingestion_data_dir: str = "data/alpaca"
    alpaca_rate_limit_per_min: int = 180
    ingestion_scheduler_enabled: bool = False
    ingestion_live_stream_enabled: bool = False
    ingestion_heartbeat_seconds: int = 60

    @field_validator("alpaca_rate_limit_per_min")
    @classmethod
    def _validate_rate_limit(cls, value: int) -> int:
        if value <= 0 or value > ALPACA_FREE_PLAN_MAX_CALLS_PER_MIN:
            raise ValueError(
                f"ALPACA_RATE_LIMIT_PER_MIN must be in 1..{ALPACA_FREE_PLAN_MAX_CALLS_PER_MIN}, "
                f"got {value}"
            )
        return value
