"""Buy-and-hold SPY benchmark over the pre-holdout research window.

Reads the split/dividend-adjusted SPY bars written by ``scripts/download_alpaca.py``
and prints CAGR, volatility, Sharpe and max drawdown using the same conventions as
``engine.backtest.metrics`` (252 trading days, ddof=1, zero risk-free rate).
A one-off 15 bps FX fee is charged on entry to match the broker cost assumptions in
``config/costs.yaml``.

Usage:
    uv run python scripts/spy_benchmark.py
    uv run python scripts/spy_benchmark.py --start 2017-02-08
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

TRADING_DAYS = 252


def spy_stats(path: Path, start: str, end: str, entry_fee_bps: float) -> dict[str, float | str]:
    """Return buy-and-hold metrics for SPY between ``start`` (inclusive) and ``end`` (exclusive)."""
    bars = pd.read_parquet(path).set_index("ts").sort_index()
    bars = bars[
        (bars.index >= pd.Timestamp(start, tz="UTC")) & (bars.index < pd.Timestamp(end, tz="UTC"))
    ]
    equity = bars["close"] / bars["close"].iloc[0] * (1.0 - entry_fee_bps / 1e4)
    rets = equity.pct_change().dropna()
    years = (len(equity) - 1) / TRADING_DAYS
    return {
        "first_day": str(bars.index[0].date()),
        "last_day": str(bars.index[-1].date()),
        "cagr": float(equity.iloc[-1] ** (1.0 / years) - 1.0),
        "ann_vol": float(rets.std(ddof=1) * math.sqrt(TRADING_DAYS)),
        "sharpe": float(rets.mean() / rets.std(ddof=1) * math.sqrt(TRADING_DAYS)),
        "max_drawdown": float((equity / equity.cummax() - 1.0).min()),
    }


def main() -> None:
    """Parse CLI args and print the benchmark table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", type=Path, default=Path("data/alpaca/bars_daily_adj/SPY.parquet"))
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2025-01-01", help="exclusive; defaults to HOLDOUT_START")
    parser.add_argument("--entry-fee-bps", type=float, default=15.0)
    args = parser.parse_args()

    s = spy_stats(args.path, args.start, args.end, args.entry_fee_bps)
    print(f"SPY buy & hold {s['first_day']} -> {s['last_day']}")
    print(f"  CAGR      {s['cagr']:.2%}")
    print(f"  Ann. vol  {s['ann_vol']:.2%}")
    print(f"  Sharpe    {s['sharpe']:.2f}")
    print(f"  Max DD    {s['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
