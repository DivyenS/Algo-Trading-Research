# Strategy Report: `xs_momentum`

## Run Metadata (Pre-Holdout Only)
- Run ID: `6f1f4d35-62a5-450e-aa3f-0dc735a265c7`
- Period: 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START`)
- Git Commit: `cd90b68`
- Feature Set Version: `v1`
- Seed: 42
- Artefacts: `reports/runs/6f1f4d35-62a5-450e-aa3f-0dc735a265c7/` (`equity.png`, `trades.parquet`, `config.json`)

## Performance Summary (Before & After Costs)

| Metric | Before Costs (Gross) | After Costs (Net) |
|---|---:|---:|
| Total Return | 488.73% | 472.65% |
| CAGR | 21.82% | 21.45% |
| Annualised Volatility | 22.80% | 22.81% |
| Sharpe Ratio | 0.98 | 0.97 |
| Sortino Ratio | 1.39 | 1.37 |
| Max Drawdown | -32.78% | -32.82% |
| Max DD Duration (trading days) | 399 | 400 |
| Calmar Ratio | 0.67 | 0.65 |
| Closed Round-Trip Trades | 567 | 567 |
| Hit Rate | 79.19% | 79.01% |
| Average Win | $1,349.67 | $1,321.36 |
| Average Loss | $-1,864.15 | $-1,840.79 |
| Profit Factor | 2.75 | 2.70 |
| Annualised Turnover (one-way) | 2.62x | 2.62x |
| Avg Gross Exposure | 88.01% | 88.01% |
| Avg Net Exposure | 88.01% | 88.01% |
| Beta to SPY | 1.05 | 1.05 |
| Deflated Sharpe Ratio (N=1) | 0.998 | 0.998 |

Cost Summary: Execution costs `$7,739.77`, short borrow `$0.00`, total costs `$7,739.77` (CAGR drag: 0.38%, Sharpe drag: 0.01).

## Survivorship-Bias Caveat (Read Before Interpreting)

> WARNING - Survivorship Bias: The 53-stock core universe used in this run was
> selected in **2026 using hindsight** (today's surviving US large-cap leaders).
> Consequently, historical cross-sectional momentum results on this universe are
> **inflated by survivorship bias and must not be compared with other strategies at
> face value**.

Completed follow-up: See [xs_momentum_sp500.md](xs_momentum_sp500.md) for
the point-in-time S&P 500 rerun (`hanshof/sp500_constituents`), complete Alpaca coverage
audit (`676/680` usable; `FI`, `SNDK` missing; `STI`, `TE` ticker-reused), and the quantified
survivorship-bias gap (+11.06%/yr Net CAGR and +0.35 Sharpe inflation on the 53-stock core
universe at the same top-20% quantile).

## Configuration & Universe
- Universe: 53 core stocks from `config/universe.yaml` (all 14 ETFs excluded).
- Selection: Top 20% (~10 stocks) ranked by 12-1 momentum (`mom_12_1`) on the
  last XNYS trading day of each month, equal-weighted, held until the next rebalance.

## Configured Parameters (`config/strategies.yaml`)
- `version`: 1.0
- `timeframe`: `1Day`
- `lookback_days`: 252
- `skip_recent_days`: 21
- `top_quantile`: 0.2
- `allow_short`: `False`
- `rebalance`: `month_end`
- `trade_etfs`: `False`
