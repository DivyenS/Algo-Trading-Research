"""Backtest engine: daily vectorized, intraday event-driven, metrics, and runner."""

from engine.backtest.daily import run_daily_backtest
from engine.backtest.intraday import IntradayCallback, run_intraday_backtest
from engine.backtest.metrics import (
    PerformanceMetrics,
    compute_annualised_volatility,
    compute_backtest_metrics,
    compute_beta_to_spy,
    compute_cagr,
    compute_max_drawdown_and_duration,
    compute_metrics,
    compute_sharpe,
    compute_sortino,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
)
from engine.backtest.runner import (
    PersistedBacktestRun,
    enforce_holdout_guard,
    get_git_hash,
    reproduce_backtest_run,
    run_and_persist_backtest,
    save_equity_plot,
    signals_to_target_weights,
)
from engine.backtest.types import (
    ROUND_TRIP_COLUMNS,
    TRADE_COLUMNS,
    BacktestOutput,
    extract_round_trip_trades,
)

__all__ = [
    "ROUND_TRIP_COLUMNS",
    "TRADE_COLUMNS",
    "BacktestOutput",
    "IntradayCallback",
    "PerformanceMetrics",
    "PersistedBacktestRun",
    "compute_annualised_volatility",
    "compute_backtest_metrics",
    "compute_beta_to_spy",
    "compute_cagr",
    "compute_max_drawdown_and_duration",
    "compute_metrics",
    "compute_sharpe",
    "compute_sortino",
    "deflated_sharpe_ratio",
    "enforce_holdout_guard",
    "expected_max_sharpe",
    "extract_round_trip_trades",
    "get_git_hash",
    "probabilistic_sharpe_ratio",
    "reproduce_backtest_run",
    "run_and_persist_backtest",
    "run_daily_backtest",
    "run_intraday_backtest",
    "save_equity_plot",
    "signals_to_target_weights",
]
