"""Engine service settings."""

from common.settings import BaseAppSettings


class EngineSettings(BaseAppSettings):
    """Settings for the backtest, strategy, risk, and daily recommendation engine."""

    engine_host: str = "0.0.0.0"
    engine_port: int = 8000
