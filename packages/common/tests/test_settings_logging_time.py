"""Unit tests for settings, structured logging, DB URLs, time utils, and YAML configs."""

import json
from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from common.config import load_yaml_config
from common.db import build_database_url
from common.logging import bind_context, bind_run_id, clear_context, configure_logging, get_logger
from common.settings import BaseAppSettings
from common.time_utils import NY_TZ, daily_bar_ts, ensure_utc, parse_utc, to_ny


@pytest.mark.unit
def test_settings_recommendations_only_defaults() -> None:
    """Default settings match Alpaca free-plan data feeds and recommendations-only mode."""
    settings = BaseAppSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.alpaca_hist_feed == "sip"
    assert settings.alpaca_live_feed == "iex"
    assert settings.history_start == date(2016, 1, 1)
    assert settings.holdout_start == date(2025, 1, 1)
    assert settings.account_currency == "GBP"
    assert settings.signal_run_time_ny == "17:30"
    assert settings.engine_mode == "backtest"
    assert not hasattr(settings, "alpaca_trading_base_url")


@pytest.mark.unit
def test_settings_validates_equity_currency_budget_and_feature_version() -> None:
    """Reject invalid equity, currency, live feed, budget, or feature set version."""
    with pytest.raises(ValidationError, match="ACCOUNT_EQUITY"):
        BaseAppSettings(_env_file=None, account_equity=0.0)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="ACCOUNT_CURRENCY"):
        BaseAppSettings(_env_file=None, account_currency="US")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        BaseAppSettings(_env_file=None, alpaca_live_feed="sip")  # type: ignore[call-arg, arg-type]

    with pytest.raises(ValidationError, match="LLM_DAILY_BUDGET_USD"):
        BaseAppSettings(_env_file=None, llm_daily_budget_usd=-1.0)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="FEATURE_SET_VERSION"):
        BaseAppSettings(_env_file=None, feature_set_version=0)  # type: ignore[call-arg]


@pytest.mark.unit
def test_structured_json_logging(capsys: pytest.CaptureFixture[str]) -> None:
    """Logs emit valid JSON containing service, run_id, and bound context fields."""
    configure_logging("engine", log_level="INFO")
    run_id = bind_run_id("run-123")
    bind_context(symbol="AAPL", strategy="trend_ma_adx")
    logger = get_logger("test")
    logger.info("signal_generated", side=1)
    clear_context()

    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) >= 1
    payload = json.loads(captured[-1])
    assert run_id == "run-123"
    assert payload["service"] == "engine"
    assert payload["run_id"] == "run-123"
    assert payload["symbol"] == "AAPL"
    assert payload["strategy"] == "trend_ma_adx"
    assert payload["event"] == "signal_generated"
    assert payload["side"] == 1
    assert "logged_at" in payload


@pytest.mark.unit
def test_time_utils_utc_and_daily_bar_ts() -> None:
    """Time helpers enforce awareness and compute canonical 16:00 NY daily bar timestamps."""
    with pytest.raises(ValueError, match="timezone-aware"):
        ensure_utc(datetime(2024, 6, 10, 16, 0))

    plus_two = timezone(timedelta(hours=2))
    aware = datetime(2024, 6, 10, 18, 0, tzinfo=plus_two)
    assert ensure_utc(aware) == datetime(2024, 6, 10, 16, 0, tzinfo=UTC)

    # EST (winter) 16:00 NY = 21:00 UTC
    winter_ts = daily_bar_ts(date(2024, 1, 16))
    assert winter_ts == datetime(2024, 1, 16, 21, 0, tzinfo=UTC)
    assert to_ny(winter_ts) == datetime(2024, 1, 16, 16, 0, tzinfo=NY_TZ)

    # EDT (summer) 16:00 NY = 20:00 UTC
    summer_ts = daily_bar_ts("2024-06-10")
    assert summer_ts == datetime(2024, 6, 10, 20, 0, tzinfo=UTC)

    # ISO string parsing
    assert parse_utc("2024-06-10T20:00:00Z") == summer_ts
    with pytest.raises(ValueError, match="timezone-aware"):
        parse_utc("2024-06-10T20:00:00")


@pytest.mark.unit
def test_build_database_url() -> None:
    """SQLAlchemy URL builder formats psycopg3 driver and allows role overrides."""
    settings = BaseAppSettings(
        _env_file=None,  # type: ignore[call-arg]
        postgres_host="localhost",
        postgres_port=5432,
        postgres_db="trading",
        postgres_user="postgres",
        postgres_password="p@ss:word",
    )
    url = build_database_url(settings, user="readonly", password="secret")
    assert url.drivername == "postgresql+psycopg"
    assert url.username == "readonly"
    assert url.password == "secret"
    assert url.host == "localhost"
    assert url.database == "trading"


@pytest.mark.unit
def test_yaml_configs_load_cleanly() -> None:
    """All config/*.yaml files load and match expected universe counts."""
    universe = load_yaml_config("universe.yaml")
    costs = load_yaml_config("costs.yaml")
    risk = load_yaml_config("risk.yaml")
    strategies = load_yaml_config("strategies.yaml")

    stocks = [sym for syms in universe["sectors"].values() for sym in syms]
    assert len(stocks) == 53
    assert len(universe["etfs"]) == 14
    assert len(universe["pair_candidates"]) == 9
    assert costs["short_borrow_annual_rate"] == 0.005
    assert risk["exposure"]["max_gross_exposure"] == 1.5
    assert "drawdown_pause_switch" in risk
    assert "trend_ma_adx" in strategies
