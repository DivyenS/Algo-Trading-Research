# Model Card: `seq_triple_barrier`

- Date: 2026-12-09
- Status: Trained on `2016–2022` / validated on `2023–2024` (pre-holdout only), winning 2-layer LSTM exported to ONNX (`opset=17`), registered in MLflow as `seq_triple_barrier` v1 (`@production`, `run_id=ae0af0e1a0824986bbfe79aecafb1761`)
- Feature Set Version: `FEATURE_SET_VERSION = 1` (30 selected point-in-time features)

## 1. Purpose
Predict 3-class triple-barrier outcomes (`down`, `timeout`, `up`) for individual stocks using 60-day causal feature sequences and a learned symbol embedding, generating long entry recommendations whenever `P(up) - P(down) > threshold` (`services/engine/src/engine/ml/seq_triple_barrier.py`). Exported to ONNX for deterministic CPU-only inference inside the engine container.

## 2. Data
- Source: Alpaca Market Data API (free plan, SIP adjusted daily bars, `bars_daily_adj`).
- Universe: 53 core stocks in `config/universe.yaml` (ETFs excluded from trade signals; index 0 reserved for unseen `<UNK>` symbols).
- Training / Validation Split (Pre-Holdout Only):
  - Training: 2016-01-01 to 2022-12-31 (purged so no training barrier touch `t1 >= 2023-01-01`).
  - Validation: 2023-01-01 to 2024-12-31 (early stopping, architecture selection, and `threshold` tuning on validation only).
  - Hold-out (`>= 2025-01-01`): untouched until the final hold-out evaluation.

## 3. Features & Preprocessing
- 60-day causal rolling windows (`seq_len = 60`) over **30 selected `FEATURE_SET_VERSION=1` features** (`SEQ_FEATURE_COLUMNS`: 7 return/momentum, 7 volatility/range, 11 trend/oscillator, 5 liquidity/price-action/cross-sectional).
- Standardised per feature using **training-only** mean and std, clipped to `[-5, +5]`, NaNs filled with 0.0.
- Learned symbol embedding (`dim = 8`, `padding_idx = 0` for `<UNK>`).

## 4. Labels & Model Architectures
- Labels: `features.labels.triple_barrier(..., side=+1, pt_mult=2.0, sl_mult=1.0, max_holding=10)` mapped to 3 classes: `0 = down (SL)`, `1 = timeout (vertical)`, `2 = up (PT)`.
- Candidate Models (compared on validation fold):
  1. 2-layer **LSTM** (`hidden = 64`, dropout 0.2, LayerNorm + linear 3-class head).
  2. Dilated causal **TCN** (4 residual blocks, `channels = 64`, `kernel_size = 3`, dilations `1, 2, 4, 8`).
- Training: Class-weighted `CrossEntropyLoss`, `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), gradient clipping 1.0, early stopping (`patience=5`).
- Export & Inference: Winning model exported to ONNX (`opset=17`), verified against PyTorch (`max_abs_diff < 1e-4`), served on CPU via `onnxruntime`.

## 5. Cross-Validation / Validation Method
- Strict chronological split with label purging (`t1 < VAL_START`) and train-only feature standardisation; no random shuffling across time.

## 6. Metrics (Pre-Holdout Validation Fold `2023–2024`, 26,553 Windows)

Full report with threshold sweep and validation learning curves: `reports/strategies/seq_triple_barrier.md`.

| Metric (`2023–2024` Validation Fold) | 2-Layer LSTM (Selected) | Dilated Causal TCN |
|---|---:|---:|
| Best Class-Weighted Cross-Entropy Loss | **1.0427** | 1.0428 |
| Best Validation Macro F1 (3-class) | 0.3695 | **0.3891** |
| Best Epoch (Early Stop, patience=4) | 2 | 3 |
| Selected `P(up) - P(down)` Threshold | `> 0.25` (110 signals, IR +0.258) | - |
| ONNX vs PyTorch Max Abs Diff (CPU) | **`2.38e-07`** | - |

**Validation-Fold Strategy Backtest (`2023–2024`, after costs, ONNX CPU inference):**
- Gross CAGR 2.55%, **Net CAGR 2.31%**, Annualised Vol 1.84%, **Net Sharpe 1.25**, Net Sortino 1.90, Max DD -1.44%, Avg Gross Exposure 2.19% (highly selective threshold `> 0.25`), Annualised Turnover 1.99x, DSR (`n_trials = 2`) 0.870, Total Costs `\$489.37`.

## 7. Limitations & Risks
- Limited Daily Sample Size: 53 stocks × ~7 training years (~80k overlapping sequences) can overfit deep sequence models quickly; strong regularization and early stopping are essential.
- Overlapping Windows: Adjacent 60-day windows are highly autocorrelated, so validation metrics have fewer effective independent degrees of freedom than raw row counts suggest.
- Unseen Tickers: New symbols not in the training vocabulary fall back to the zero `<UNK>` embedding vector.
- Version Guard: Engine refuses to load any registered version whose `feature_set_version` tag differs from the running `FEATURE_SET_VERSION`.
