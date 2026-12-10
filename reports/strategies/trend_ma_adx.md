# Strategy Report: `trend_ma_adx`

## Run Metadata (Pre-Holdout Only)
- Run ID: `14442e54-783c-42a2-8636-d7fc97eb2112`
- Period: 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START`)
- Git Commit: `cd90b68`
- Feature Set Version: `v1`
- Seed: 42
- Artefacts: `reports/runs/14442e54-783c-42a2-8636-d7fc97eb2112/` (`equity.png`, `trades.parquet`, `config.json`)

## Performance Summary (Before & After Costs)

| Metric | Before Costs (Gross) | After Costs (Net) |
|---|---:|---:|
| Total Return | 48.64% | 47.31% |
| CAGR | 4.51% | 4.41% |
| Annualised Volatility | 5.07% | 5.07% |
| Sharpe Ratio | 0.90 | 0.88 |
| Sortino Ratio | 1.20 | 1.17 |
| Max Drawdown | -12.54% | -12.55% |
| Max DD Duration (trading days) | 391 | 391 |
| Calmar Ratio | 0.36 | 0.35 |
| Closed Round-Trip Trades | 2596 | 2597 |
| Hit Rate | 73.54% | 73.24% |
| Average Win | $36.82 | $36.43 |
| Average Loss | $-37.34 | $-37.30 |
| Profit Factor | 2.74 | 2.67 |
| Annualised Turnover (one-way) | 0.96x | 0.96x |
| Avg Gross Exposure | 35.05% | 35.05% |
| Avg Net Exposure | 35.05% | 35.05% |
| Beta to SPY | 0.23 | 0.23 |
| Deflated Sharpe Ratio (N=1) | 0.995 | 0.994 |

Cost Summary: Execution costs `$1,107.01`, short borrow `$0.00`, total costs `$1,107.01` (CAGR drag: 0.10%, Sharpe drag: 0.02).

## Notes
- Universe: Full 67-symbol core universe (53 stocks + 14 ETFs).
- Rules: Long when `SMA50 > SMA200` and `ADX14 > 25`; exit to flat when
  `SMA50 < SMA200` (`allow_short: false`). Volatility-targeted via `vol_target(0.10)`
  with monthly XNYS vol-weight rebalances (`rebalance_mode='entry_exit'`).
- Note on trade hit rate: Monthly vol-weight trims of appreciated open positions
  are booked as partial realized legs in the round-trip ledger, elevating apparent
  per-leg hit rate above full entry-to-exit hit rate.
- Caveat: The 53-stock core universe was chosen in 2026, introducing positive
  selection/survivorship bias relative to a point-in-time historical universe.

## Configured Parameters (`config/strategies.yaml`)
- `version`: 1.0
- `timeframe`: `1Day`
- `fast_sma`: 50
- `slow_sma`: 200
- `adx_period`: 14
- `adx_threshold`: 25.0
- `allow_short`: `False`
- `sizing`: {'method': 'vol_target', 'target_ann_vol': 0.1}
