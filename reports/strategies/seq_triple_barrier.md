# Strategy Report: `seq_triple_barrier`

- Train Fold: 2016-01-01 to 2022-12-31 (purged `t1 < 2023-01-01`, 89,186 60-day windows)
- Validation Fold: 2023-01-01 to 2024-12-31 (26,553 windows, strictly `< HOLDOUT_START`)
- Selected Architecture: `LSTM` (ONNX `opset=17`, CPU parity max diff `2.38e-07`)
- Selected Threshold: `P(up) - P(down) > 0.25`
- Git Commit: `a9583af`

> Validation Caveat: Early stopping, architecture choice, and edge threshold were chosen on `2023–2024`; true untouched out-of-sample evaluation happens on `>= 2025-01-01` in the final hold-out evaluation.

## 1. Architecture Comparison (Validation Fold `2023–2024`)

| Metric | 2-Layer LSTM (hidden=64) | Dilated Causal TCN (ch=64) |
|---|---:|---:|
| Best Validation Loss (Class-Weighted CE) | 1.0427 | 1.0428 |
| Best Validation Macro F1 | 0.3695 | 0.3891 |
| Best Epoch | 2 | 3 |
| Train Time (CPU/GPU) | 112.3s | 452.2s |

## 2. Validation-Fold Strategy Performance (`2023–2024`, After Costs)

| Metric | Value |
|---|---:|
| Gross CAGR | 2.55% |
| **Net CAGR** | **2.31%** |
| Annualised Volatility | 1.84% |
| **Net Sharpe** | **1.25** |
| Net Sortino | 1.90 |
| Max Drawdown | -1.44% |
| Annualised Turnover | 1.99x |
| Avg Gross Exposure | 2.19% |
| Deflated Sharpe Ratio (n_trials=2) | 0.870 |
| Total Costs (USD on $100k) | $489.37 |

## 3. Validation Edge Threshold Sweep & Learning Curve

| Threshold `P(up)-P(down)` | Signals | Mean Barrier Return | Signal IR |
|---:|---:|---:|---:|
| 0.02 | 11,916 | +0.320% | +0.093 |
| 0.05 | 8,235 | +0.312% | +0.092 |
| 0.08 | 5,453 | +0.266% | +0.080 |
| 0.10 | 4,019 | +0.198% | +0.062 |
| 0.15 | 1,612 | +0.233% | +0.072 |
| 0.20 | 507 | +0.182% | +0.055 |
| 0.25 | 110 | +0.920% | +0.258 |

![Validation Loss](../img/seq_triple_barrier_val.png)
