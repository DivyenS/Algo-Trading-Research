"""Unit tests for backtest runner helpers, hold-out guard, plots, and CLI parser."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.__main__ import build_parser
from engine.backtest.daily import run_daily_backtest
from engine.backtest.metrics import compute_backtest_metrics
from engine.backtest.runner import (
    enforce_holdout_guard,
    get_git_hash,
    save_equity_plot,
    signals_to_target_weights,
)


@pytest.mark.unit
def test_holdout_guard_blocks_holdout_period_by_default() -> None:
    holdout = date(2025, 1, 1)
    # Pre-holdout passes
    enforce_holdout_guard(datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC), holdout_start=holdout)

    # On or after HOLDOUT_START raises without explicit allow_holdout=True
    with pytest.raises(ValueError, match="hold-out rule"):
        enforce_holdout_guard(datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC), holdout_start=holdout)
    with pytest.raises(ValueError, match="hold-out rule"):
        enforce_holdout_guard(datetime(2025, 6, 1, 0, 0, 0, tzinfo=UTC), holdout_start=holdout)

    # Explicit opt-in for succeeds
    enforce_holdout_guard(
        datetime(2025, 6, 1, 0, 0, 0, tzinfo=UTC), holdout_start=holdout, allow_holdout=True
    )


@pytest.mark.unit
def test_signals_to_target_weights_normalizes_gross_exposure() -> None:
    ts1 = pd.Timestamp("2024-01-02T21:00:00Z")
    ts2 = pd.Timestamp("2024-01-03T21:00:00Z")
    signals = pd.DataFrame(
        {
            "symbol": ["AAPL", "MSFT", "AAPL", "MSFT"],
            "ts": [ts1, ts1, ts2, ts2],
            "side": [1, 1, 1, -1],
            "strength": [1.0, 1.0, 0.3, 0.2],
        }
    )
    w = signals_to_target_weights(signals, max_gross=1.0, normalize_gross=True)
    # ts1: raw [1.0, 1.0] -> gross 2.0 -> scaled to [0.5, 0.5]
    np.testing.assert_allclose(w.loc[ts1, ["AAPL", "MSFT"]].to_numpy(), [0.5, 0.5], atol=1e-12)
    # ts2: raw [0.3, -0.2] -> gross 0.5 <= 1.0 -> preserved untouched
    np.testing.assert_allclose(w.loc[ts2, ["AAPL", "MSFT"]].to_numpy(), [0.3, -0.2], atol=1e-12)


@pytest.mark.unit
def test_save_equity_plot_writes_valid_png(tmp_path: Path) -> None:
    dates = pd.date_range("2024-01-02 21:00", periods=10, freq="B", tz="UTC")
    closes = np.linspace(100.0, 110.0, 10)
    bars = pd.DataFrame(
        {
            "symbol": "SPY",
            "ts": dates,
            "open": closes,
            "high": closes + 1.0,
            "low": closes - 1.0,
            "close": closes,
            "volume": 100_000,
        }
    ).set_index(["symbol", "ts"])
    weights = pd.DataFrame({"SPY": 1.0}, index=dates)
    out = run_daily_backtest(bars, weights)
    metrics = compute_backtest_metrics(out)

    png_path = save_equity_plot(
        out, metrics, tmp_path / "equity.png", strategy_name="test_strat", git_hash="abc1234"
    )
    assert png_path.is_file()
    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 5_000


@pytest.mark.unit
def test_cli_parser_and_git_hash() -> None:
    sha = get_git_hash()
    assert isinstance(sha, str) and len(sha) >= 4

    parser = build_parser()
    args = parser.parse_args(
        ["backtest", "--strategy", "buy_and_hold", "--start", "2022-01-01", "--seed", "7"]
    )
    assert args.command == "backtest"
    assert args.strategy == "buy_and_hold"
    assert args.start == "2022-01-01"
    assert args.seed == 7
    assert args.allow_holdout is False
