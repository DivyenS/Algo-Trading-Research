# Strategy Report: `bb_rsi2_meanrev`

## Run Metadata (Pre-Holdout Only)
- Run ID: `869e87ba-78a2-4428-8572-652941060cd1`
- Period: 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START`)
- Git Commit: `cd90b68`
- Feature Set Version: `v1`
- Seed: 42
- Artefacts: `reports/runs/869e87ba-78a2-4428-8572-652941060cd1/` (`equity.png`, `trades.parquet`, `config.json`)

## Performance Summary (Before & After Costs)

| Metric | Before Costs (Gross) | After Costs (Net) |
|---|---:|---:|
| Total Return | 73.37% | 53.49% |
| CAGR | 6.32% | 4.89% |
| Annualised Volatility | 9.34% | 9.33% |
| Sharpe Ratio | 0.70 | 0.56 |
| Sortino Ratio | 0.97 | 0.77 |
| Max Drawdown | -15.96% | -16.20% |
| Max DD Duration (trading days) | 435 | 484 |
| Calmar Ratio | 0.40 | 0.30 |
| Closed Round-Trip Trades | 1311 | 1311 |
| Hit Rate | 64.38% | 62.78% |
| Average Win | $268.91 | $247.07 |
| Average Loss | $-329.59 | $-306.43 |
| Profit Factor | 1.48 | 1.36 |
| Annualised Turnover (one-way) | 12.81x | 12.81x |
| Avg Gross Exposure | 19.87% | 19.87% |
| Avg Net Exposure | 19.87% | 19.87% |
| Beta to SPY | 0.28 | 0.28 |
| Deflated Sharpe Ratio (N=1) | 0.976 | 0.944 |

Cost Summary: Execution costs `$14,984.50`, short borrow `$0.00`, total costs `$14,984.50` (CAGR drag: 1.43%, Sharpe drag: 0.14).

## Notes
- Universe: Full 67-symbol core universe (53 stocks + 14 ETFs).
- Rules: Long when `close < lower BB(20, 2)`, `RSI(2) < 10`, and `close > SMA200`.
  Exits on `close > middle BB(20)`, `RSI(2) > 70`, 5 trading days held, or a
  `3 x ATR14` stop below entry open.
- Higher trade frequency makes net performance sensitive to spread and slippage
  assumptions (compare Gross vs Net above).

## Configured Parameters (`config/strategies.yaml`)
- `version`: 1.0
- `timeframe`: `1Day`
- `bb_window`: 20
- `bb_std`: 2.0
- `rsi_period`: 2
- `rsi_entry_max`: 10.0
- `rsi_exit_min`: 70.0
- `trend_sma`: 200
- `max_holding_days`: 5
- `stop_atr_mult`: 3.0
- `atr_period`: 14
