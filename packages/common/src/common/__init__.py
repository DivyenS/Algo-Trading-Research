"""Shared utilities for the trading platform."""

from common.calendar import (
    get_xnys_calendar,
    is_early_close,
    is_trading_day,
    next_open,
    next_trading_day,
    previous_trading_day,
    session_open_close,
    trading_days,
)
from common.config import find_config_dir, load_yaml_config
from common.db import (
    build_database_url,
    check_db_connection,
    create_db_engine,
    create_session_factory,
    session_scope,
)
from common.logging import bind_context, bind_run_id, clear_context, configure_logging, get_logger
from common.settings import BaseAppSettings
from common.time_utils import (
    NY_TZ,
    UTC,
    daily_bar_ts,
    ensure_utc,
    parse_date,
    parse_utc,
    to_ny,
    utc_now,
)

__version__ = "0.1.0"

__all__ = [
    "NY_TZ",
    "UTC",
    "BaseAppSettings",
    "__version__",
    "bind_context",
    "bind_run_id",
    "build_database_url",
    "check_db_connection",
    "clear_context",
    "configure_logging",
    "create_db_engine",
    "create_session_factory",
    "daily_bar_ts",
    "ensure_utc",
    "find_config_dir",
    "get_logger",
    "get_xnys_calendar",
    "is_early_close",
    "is_trading_day",
    "load_yaml_config",
    "next_open",
    "next_trading_day",
    "parse_date",
    "parse_utc",
    "previous_trading_day",
    "session_open_close",
    "session_scope",
    "to_ny",
    "trading_days",
    "utc_now",
]
