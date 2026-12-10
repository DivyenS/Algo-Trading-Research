"""LLM service settings."""

from __future__ import annotations

from typing import Literal

from pydantic import field_validator

from common.settings import BaseAppSettings


class LLMSettings(BaseAppSettings):
    """Settings for the SEC/news ingestion, LLM extraction, and explanation service."""

    llm_host: str = "0.0.0.0"
    llm_port: int = 8002
    llm_azure_endpoint: str = ""
    llm_azure_api_version: str = "2024-10-21"
    llm_openai_base_url: str = "https://api.openai.com/v1"
    llm_anthropic_base_url: str = "https://api.anthropic.com/v1"
    llm_data_dir: str = "data/alpaca"
    llm_prompts_dir: str = "services/llm/prompts"
    llm_embedding_backend: Literal["local_hashing", "openai", "azure_openai", "ollama"] = (
        "local_hashing"
    )
    llm_sec_rate_limit_per_sec: float = 8.0
    llm_alpaca_rate_limit_per_min: int = 180
    llm_live_enabled: bool = False
    llm_edgar_poll_seconds: int = 300
    llm_heartbeat_seconds: int = 60

    @field_validator("llm_sec_rate_limit_per_sec")
    @classmethod
    def _validate_sec_rate_limit(cls, value: float) -> float:
        if value <= 0 or value > 10.0:
            raise ValueError("LLM_SEC_RATE_LIMIT_PER_SEC must be in (0, 10].")
        return value

    @field_validator("llm_alpaca_rate_limit_per_min")
    @classmethod
    def _validate_alpaca_rate_limit(cls, value: int) -> int:
        if value <= 0 or value > 200:
            raise ValueError("LLM_ALPACA_RATE_LIMIT_PER_MIN must be in [1, 200].")
        return value
