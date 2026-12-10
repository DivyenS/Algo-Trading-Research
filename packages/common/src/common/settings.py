"""Application settings loaded from environment variables via pydantic-settings."""

from datetime import date
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BaseAppSettings(BaseSettings):
    """Base configuration shared across all services.

    Each service should subclass this with any service-specific fields.
    no-execution rule: Recommendations only - no broker trading URL or execution settings exist.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Database
    postgres_host: str = "db"
    postgres_port: int = 5432
    postgres_db: str = "trading"
    postgres_user: str = "postgres"
    postgres_password: str = "change-me"
    mlflow_db: str = "mlflow"
    db_ingest_password: str = ""
    db_engine_password: str = ""
    db_llm_password: str = ""
    db_readonly_password: str = ""

    # Alpaca Market Data & News ONLY (free plan; never trading)
    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_hist_feed: Literal["sip", "iex"] = "sip"
    alpaca_live_feed: Literal["iex"] = "iex"

    # Account sizing & daily recommendation schedule
    account_equity: float = 10000.0
    account_currency: str = "GBP"
    signal_run_time_ny: str = "17:30"

    # Notifications (Discord / Telegram / Email)
    notify_channel: Literal["discord", "telegram", "email", "none"] = "discord"
    discord_webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    notify_email_to: str = ""

    # SEC EDGAR
    sec_user_agent: str = "Firstname Lastname email@example.com"

    # LLM
    llm_provider: Literal["anthropic", "openai", "azure_openai", "ollama"] = "anthropic"
    llm_model: str = ""
    llm_api_key: str = ""
    llm_small_model_endpoint: str = "http://ollama:11434"
    embedding_model: str = ""
    embedding_dim: int = 1536
    llm_daily_budget_usd: float = 5.0

    # MLflow
    mlflow_tracking_uri: str = "http://mlflow:5000"

    # Research boundaries (Alpaca free plan history starts 2016-01-01)
    history_start: date = date(2016, 1, 1)
    holdout_start: date = date(2025, 1, 1)
    feature_set_version: int = 1

    # Alerts
    alert_webhook_url: str = ""

    # Runtime mode & pause switch
    engine_mode: Literal["backtest", "recommend"] = "backtest"
    pause_resume_token: str = ""
    log_level: str = "INFO"

    @field_validator("account_equity")
    @classmethod
    def _validate_account_equity(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("ACCOUNT_EQUITY must be > 0.")
        return value

    @field_validator("account_currency")
    @classmethod
    def _normalize_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError(f"ACCOUNT_CURRENCY must be a 3-letter ISO code, got '{value}'.")
        return cleaned

    @field_validator("llm_daily_budget_usd")
    @classmethod
    def _validate_budget(cls, value: float) -> float:
        if value < 0:
            raise ValueError("LLM_DAILY_BUDGET_USD must be >= 0.")
        return value

    @field_validator("feature_set_version")
    @classmethod
    def _validate_feature_set_version(cls, value: int) -> int:
        if value < 1:
            raise ValueError("FEATURE_SET_VERSION must be >= 1.")
        return value
