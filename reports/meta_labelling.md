# Meta-Labelling Ablation Report

- Period (Pre-Holdout Only): 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START`)
- Triple-Barrier Config: `pt_mult=2.0`, `sl_mult=1.0`, `max_holding=10` trading days (`ewm_vol(span=20)`)
- Pooled Primary Events: 13,740 across 6 strategies (`base positive rate = 41.1%`)
- CV & Weighting: 5-fold `PurgedKFold` (`embargo_days=5`), AFML ch. 4 sample uniqueness weights, nested chronological isotonic calibration
- Bet Sizing: skip if `p < 0.55`, else `m = 2*Phi(z) - 1`, averaged over concurrent bets per symbol and discretised in 0.1 steps
- Git Commit: `36db2f3`

## 1. Pooled Out-of-Sample Classifier & Calibration Summary

| Metric (`PurgedKFold` OOF) | Raw LightGBM | Isotonic Calibrated |
|---|---:|---:|
| Brier Score (lower is better) | 0.2474 | **0.2443** |
| ROC-AUC | 0.5308 | 0.5256 |
| Precision (`p >= 0.55`) | - | 0.389 |
| Recall (`p >= 0.55`) | - | 0.004 |
| F1 Score (`p >= 0.55`) | - | 0.007 |

![Meta Calibration Reliability Curve](img/meta_calibration.png)

## 2. Per-Strategy Ablation: (a) Primary Only vs (b) Primary + Meta Filter & Sizing

| Strategy | Events | Pass % | Meta P / R / F1 | (a) Net CAGR | (b) Net CAGR | (a) Sharpe | (b) Sharpe | (a) Sortino | (b) Sortino | (a) MaxDD | (b) MaxDD | (a) Trades | (b) Trades |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bb_rsi2_meanrev` | 1,313 | 0.5% | 0.29 / 0.00 / 0.01 | 4.89% | 0.01% | 0.56 | 0.08 | 0.77 | 0.10 | -16.20% | -0.19% | 1,311 | 7 |
| `donchian_turtle` | 2,645 | 0.0% | 0.00 / 0.00 / 0.00 | 17.27% | 0.00% | 1.00 | 0.00 | 1.39 | 0.00 | -30.12% | 0.00% | 2,637 | 0 |
| `lgbm_ranker` | 4,110 | 0.3% | 0.36 / 0.00 / 0.00 | 16.42% | 0.10% | 0.97 | 0.39 | 1.35 | 0.68 | -30.23% | -0.60% | 2,920 | 10 |
| `pairs_kalman` | 52 | 0.0% | 0.00 / 0.00 / 0.00 | 0.03% | 0.00% | 0.06 | 0.00 | 0.09 | 0.00 | -1.30% | 0.00% | 52 | 0 |
| `trend_ma_adx` | 4,670 | 0.6% | 0.40 / 0.01 / 0.01 | 4.41% | -0.01% | 0.88 | -0.03 | 1.17 | -0.04 | -12.55% | -1.05% | 2,597 | 30 |
| `xs_momentum` | 950 | 0.6% | 0.50 / 0.01 / 0.01 | 21.45% | -0.04% | 0.97 | -0.05 | 1.37 | -0.07 | -32.82% | -1.74% | 567 | 6 |

## 2b. Variant (c): Primary + Meta + Causal LLM Document/News Features

- Pooled OOF Brier (Variant c): raw 0.2475 -> calibrated **0.2433** (vs Variant b 0.2443)
- Pooled OOF ROC-AUC (Variant c): raw 0.5306 / calibrated 0.5189 (vs Variant b 0.5256)
- Precision / Recall / F1 (`p >= 0.55`): `0.333 / 0.001 / 0.001`

| Strategy | (c) Net CAGR | (c) Sharpe | (c) Sortino | (c) MaxDD | (c) Trades |
|---|---:|---:|---:|---:|---:|
| `bb_rsi2_meanrev` | -0.05% | -0.21 | -0.25 | -0.90% | 1 |
| `donchian_turtle` | 0.00% | 0.00 | 0.00 | 0.00% | 0 |
| `lgbm_ranker` | -0.05% | -0.23 | -0.28 | -0.69% | 3 |
| `pairs_kalman` | 0.00% | 0.00 | 0.00 | 0.00% | 0 |
| `trend_ma_adx` | 0.03% | 0.68 | 1.22 | -0.06% | 4 |
| `xs_momentum` | -0.01% | -0.05 | -0.06 | -0.48% | 1 |

## 3. Diagnostic Note on 2:1 Asymmetric Barrier Base Rate vs `p_min = 0.55`

With `pt_mult = 2.0` and `sl_mult = 1.0`, the random-walk break-even probability of touching the profit-take barrier first is `sl / (pt + sl) = 33.3%`, and the empirical pre-holdout positive rate across all 13,740 events is 41.1%. Because isotonic calibration accurately pulls predicted probabilities toward the true `~41%` base rate (improving Brier score from 0.2474 to 0.2443), the default threshold `p_min = 0.55` (designed for a symmetric 50% barrier) is ~+14% above the base rate and filters out `>99%` of trades. This diagnostic is kept without altering cost or threshold specs (no-weakening rule); variant (c) will test whether SEC/news LLM features lift high-confidence probability separation.

## 4. Per-Fold PurgedKFold Summary

| Fold | Test Window | Train / Test | Brier Raw -> Cal | ROC-AUC | P / R / F1 |
|---:|---|---:|---:|---:|---|
| 1 | 2016-02-02..2018-01-09 | 11,489 / 2,219 | 0.2617 -> 0.2549 | 0.506 | 0.00 / 0.00 / 0.00 |
| 2 | 2018-01-10..2019-10-21 | 10,741 / 2,875 | 0.2369 -> 0.2353 | 0.537 | 0.00 / 0.00 / 0.00 |
| 3 | 2019-10-22..2021-07-22 | 10,545 / 3,066 | 0.2578 -> 0.2520 | 0.536 | 0.62 / 0.00 / 0.01 |
| 4 | 2021-07-23..2023-05-23 | 10,826 / 2,827 | 0.2338 -> 0.2344 | 0.550 | 0.55 / 0.01 / 0.01 |
| 5 | 2023-05-24..2024-12-30 | 10,975 / 2,753 | 0.2492 -> 0.2470 | 0.528 | 0.29 / 0.01 / 0.02 |
