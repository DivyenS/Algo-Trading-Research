# Strategy Report: `donchian_turtle`

## Run Metadata (Pre-Holdout Only)
- Run ID: `cb891543-3d78-44c7-bac4-603018085a4a`
- Period: 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START`)
- Git Commit: `cd90b68`
- Feature Set Version: `v1`
- Seed: 42
- Artefacts: `reports/runs/cb891543-3d78-44c7-bac4-603018085a4a/` (`equity.png`, `trades.parquet`, `config.json`)

## Performance Summary (Before & After Costs)

| Metric | Before Costs (Gross) | After Costs (Net) |
|---|---:|---:|
| Total Return | 365.37% | 318.00% |
| CAGR | 18.68% | 17.27% |
| Annualised Volatility | 17.45% | 17.47% |
| Sharpe Ratio | 1.07 | 1.00 |
| Sortino Ratio | 1.49 | 1.39 |
| Max Drawdown | -29.43% | -30.12% |
| Max DD Duration (trading days) | 284 | 292 |
| Calmar Ratio | 0.63 | 0.57 |
| Closed Round-Trip Trades | 2637 | 2637 |
| Hit Rate | 45.73% | 45.20% |
| Average Win | $748.25 | $699.64 |
| Average Loss | $-380.27 | $-361.47 |
| Profit Factor | 1.66 | 1.60 |
| Annualised Turnover (one-way) | 11.27x | 11.27x |
| Avg Gross Exposure | 123.50% | 123.50% |
| Avg Net Exposure | 123.50% | 123.50% |
| Beta to SPY | 0.64 | 0.64 |
| Deflated Sharpe Ratio (N=1) | 0.999 | 0.998 |

Cost Summary: Execution costs `$25,297.51`, short borrow `$0.00`, total costs `$25,297.51` (CAGR drag: 1.41%, Sharpe drag: 0.07).

## Notes
- Universe: Full 67-symbol core universe (53 stocks + 14 ETFs).
- Rules: Long on `close > previous 20-day high`; exit on `close < previous 10-day low`
  or a `2N` stop (`N = ATR20`) below entry open (`allow_short: false`).
- Sizing: `atr_risk(risk_per_trade=0.01, n_atr=2.0)` captured at entry and
  capped at portfolio gross leverage 1.0 at signal generation. Holding existing
  winners untouched until exit (`rebalance_mode='entry_exit'`) allows gross exposure
  to drift modestly above 1.0 (avg 123.5%, within the risk layer's 1.5 gross cap).

## Configured Parameters (`config/strategies.yaml`)
- `version`: 1.0
- `timeframe`: `1Day`
- `entry_window`: 20
- `exit_window`: 10
- `atr_period`: 20
- `stop_atr_mult`: 2.0
- `allow_short`: `False`
- `sizing`: {'method': 'atr_risk', 'risk_per_trade': 0.01, 'n_atr': 2.0}
