# Strategy Report: `pairs_kalman`

## Run Metadata (Pre-Holdout Only)
- Run ID: `0c313ef2-6592-4dac-85d6-e90426cbc641`
- Period: 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START`)
- Git Commit: `cd90b68`
- Feature Set Version: `v1`
- Seed: 42
- Artefacts: `reports/runs/0c313ef2-6592-4dac-85d6-e90426cbc641/` (`equity.png`, `trades.parquet`, `config.json`)

## Performance Summary (Before & After Costs)

| Metric | Before Costs (Gross) | After Costs (Net) |
|---|---:|---:|
| Total Return | 1.07% | 0.27% |
| CAGR | 0.12% | 0.03% |
| Annualised Volatility | 0.50% | 0.50% |
| Sharpe Ratio | 0.24 | 0.06 |
| Sortino Ratio | 0.34 | 0.09 |
| Max Drawdown | -0.98% | -1.30% |
| Max DD Duration (trading days) | 1014 | 1272 |
| Calmar Ratio | 0.12 | 0.02 |
| Closed Round-Trip Trades | 52 | 52 |
| Hit Rate | 48.08% | 44.23% |
| Average Win | $243.11 | $247.40 |
| Average Loss | $-185.45 | $-186.95 |
| Profit Factor | 1.21 | 1.05 |
| Annualised Turnover (one-way) | 0.72x | 0.72x |
| Avg Gross Exposure | 0.73% | 0.73% |
| Avg Net Exposure | 0.00% | 0.00% |
| Beta to SPY | -0.00 | -0.00 |
| Deflated Sharpe Ratio (N=9) | 0.214 | 0.092 |

Cost Summary: Execution costs `$778.62`, short borrow `$16.35`, total costs `$794.97` (CAGR drag: 0.09%, Sharpe drag: 0.18).

## Pair Testing Audit (Deflated Sharpe Ratio Inputs)

- Pairs tested (`n_trials` for DSR): 9 (monthly Engle-Granger re-tests evaluated over 108 month-ends, `p < 0.05`, OU half-life `5–60` days).

| Pair | Passing Month-Ends | Active Trading Days |
|---|---:|---:|
| `DUK/SO` | 8 | 12 |
| `GS/MS` | 3 | 7 |
| `HD/LOW` | 3 | 2 |
| `JPM/BAC` | 6 | 4 |
| `KO/PEP` | 2 | 0 |
| `MRK/PFE` | 3 | 10 |
| `UPS/FDX` | 3 | 9 |
| `V/MA` | 7 | 14 |
| `XOM/CVX` | 4 | 8 |

## Notes
- Uses a causal 2-state `[beta, alpha]` Kalman filter on log prices and
  dollar-neutral legs (`net_exposure` targets 0.00%; observed avg net exposure
  0.00%).
- Short legs incur the 0.5%/yr daily short-borrow fee.

## Configured Parameters (`config/strategies.yaml`)
- `version`: 1.0
- `timeframe`: `1Day`
- `coint_lookback_days`: 252
- `coint_pvalue_max`: 0.05
- `half_life_min_days`: 5.0
- `half_life_max_days`: 60.0
- `z_entry`: 2.0
- `z_exit`: 0.5
- `z_stop`: 3.5
- `pair_discovery`: `False`
- `rebalance`: `month_end`
