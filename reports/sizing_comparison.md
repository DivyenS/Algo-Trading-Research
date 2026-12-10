# Position Sizing Comparison Report (`bb_rsi2_meanrev`)

## Experiment Setup (Pre-Holdout Only)
- Strategy: `bb_rsi2_meanrev` (identical entry/exit signals across all sizers)
- Period: 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START`)
- Universe: 67 core symbols (53 stocks + 14 ETFs)
- Empirical Closed Net Trades: 1311 (mean net return 0.48%, hit rate 62.78%, std 3.57%)
- Bootstrap: 3,000 i.i.d. resampled paths of 500 trades each (`seed=42`)
- Git Commit: `cd90b68`

## 1. Historical Pre-Holdout Backtest Comparison (After Costs)

| Sizing Method | Gross CAGR | Net CAGR | Net Sharpe | Net Max DD | Calmar | Avg Exposure | Total Costs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vol_target(target_ann_vol=0.10)` | 5.27% | 3.79% | 0.51 | -11.93% | 0.32 | 21.21% | $14,857.74 |
| `fractional_kelly(f=0.25)` (causal expanding) | 4.36% | 3.33% | 0.51 | -12.14% | 0.27 | 14.55% | $10,275.41 |
| `anti_martingale(base=0.05, step=0.5, max_steps=3)` | 4.32% | 3.10% | 0.38 | -23.28% | 0.13 | 17.15% | $11,641.90 |
| `martingale(base=0.05, max_doublings=3)` (capped) | 10.00% | 8.49% | 0.81 | -16.02% | 0.53 | 20.22% | $19,230.19 |
| `martingale(base=0.05, max_doublings=6)` (stress test) | 10.45% | 8.91% | 0.83 | -16.20% | 0.55 | 20.48% | $19,967.47 |

## 2. Bootstrap Max-Drawdown Distribution

| Sizing Method | p50 DD | p75 DD | p90 DD | p95 DD | p99 DD | Worst DD | Median Terminal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vol_target(target_ann_vol=0.10)` | -3.79% | -4.71% | -5.87% | -6.75% | -8.46% | -11.27% | 1.23x |
| `fractional_kelly(f=0.25)` (causal expanding) | -2.10% | -2.64% | -3.29% | -3.76% | -4.72% | -6.98% | 1.13x |
| `anti_martingale(base=0.05, step=0.5, max_steps=3)` | -3.57% | -4.58% | -5.71% | -6.48% | -8.03% | -11.69% | 1.21x |
| `martingale(base=0.05, max_doublings=3)` (capped) | -6.01% | -8.25% | -11.11% | -13.54% | -18.19% | -28.12% | 1.25x |
| `martingale(base=0.05, max_doublings=6)` (stress test) | -7.67% | -12.03% | -16.79% | -20.40% | -30.39% | -52.54% | 1.28x |

## 3. Bootstrap Probability of Ruin (Drawdown Threshold Breach)

| Sizing Method | P(DD <= -20%) | P(DD <= -30%) | P(DD <= -50%) | P(DD <= -80%) |
|---|---:|---:|---:|---:|
| `vol_target(target_ann_vol=0.10)` | 0.00% | 0.00% | 0.00% | 0.00% |
| `fractional_kelly(f=0.25)` (causal expanding) | 0.00% | 0.00% | 0.00% | 0.00% |
| `anti_martingale(base=0.05, step=0.5, max_steps=3)` | 0.00% | 0.00% | 0.00% | 0.00% |
| `martingale(base=0.05, max_doublings=3)` (capped) | 0.57% | 0.00% | 0.00% | 0.00% |
| `martingale(base=0.05, max_doublings=6)` (stress test) | 5.27% | 1.07% | 0.03% | 0.00% |

## Key Takeaways
- Historical backtest illusion vs bootstrap tail risk: On this single 2016–2024
  bull-market path, martingale achieved higher headline CAGR (8.49%) because dips
  in surviving large-caps repeatedly mean-reverted after 1–2 losses. The 3,000-path
  bootstrap exposes the trap: on the exact same trade distribution, martingale
  doubles-to-triples p95/p99 drawdowns (-13.5% / -18.2% capped, -20.4% / -30.4%
  at 6 doublings) and introduces non-zero deep-ruin probability (-52.5% worst path).
- **Volatility targeting (`vol_target`) and `anti_martingale` bound tail risk:** scaling
  down when realised volatility rises or resetting to base size after losses keeps
  deep-tail drawdown probabilities materially lower.
- Causal `fractional_kelly(f=0.25)` adapts to realised edge: because win-rate and
  payoff estimates are estimated from prior closed trades (no look-ahead),
  position size scales with observed edge while quarter-Kelly damping avoids full-Kelly
  over-betting under estimation error.
- Conclusion: Martingale sizing is **not recommended** for live capital allocation;
  use volatility targeting, ATR risk sizing, or damped fractional Kelly with hard risk
  caps (`config/risk.yaml`).
