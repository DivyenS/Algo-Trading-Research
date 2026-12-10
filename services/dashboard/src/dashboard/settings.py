"""Dashboard service settings (connects via the ``readonly`` Postgres role)."""

from __future__ import annotations

from common.settings import BaseAppSettings


class DashboardSettings(BaseAppSettings):
    """Settings for the Streamlit monitoring and research dashboard."""

    engine_url: str = "http://engine:8000"
    ingestion_url: str = "http://ingestion:8001"
    llm_url: str = "http://llm:8002"
    mlflow_url: str = "http://mlflow:5000"
    reports_dir: str = "reports"

    @property
    def readonly_username(self) -> str:
        """Least-privilege Postgres role used by the dashboard."""
        return "readonly"

    @property
    def readonly_password(self) -> str:
        """Password for the ``readonly`` role, falling back to the migration default."""
        return self.db_readonly_password or "change-me-readonly"
