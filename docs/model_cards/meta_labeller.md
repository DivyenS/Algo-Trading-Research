# Model Card: `meta_labeller`

- Date: 2026-12-09
- Status: Trained on pre-holdout `2016–2024`, registered in MLflow as `meta_labeller` v2 (`@production`, `run_id=7e80cb75a4ec4af390cb939aac31e40f`)
- Feature Set Version: `FEATURE_SET_VERSION = 1`

## 1. Purpose
Score candidate entry signals emitted by all primary strategies (`trend_ma_adx`, `xs_momentum`, `bb_rsi2_meanrev`, `donchian_turtle`, `pairs_kalman`, `lgbm_ranker`, `seq_triple_barrier`) with a calibrated probability `p = P(profit-take barrier touched first)` and convert `p` into a discretised bet-size multiplier `m` (0.0 to 1.0 in 0.1 steps) for risk-managed daily recommendations.

## 2. Data & Labels
- Source: Alpaca Market Data API (free plan, SIP adjusted daily bars, `bars_daily_adj`) across the 67-symbol core universe (2016-01-01 to 2024-12-31, strictly `< HOLDOUT_START`).
- Labels: `features.labels.triple_barrier(..., pt_mult=2.0, sl_mult=1.0, max_holding=10, vol=ewm_vol(span=20))` -> binary label 1 if profit-take touched first, else 0.
- Sample Weighting: AFML ch. 4 average uniqueness weights across overlapping `[t0, t1]` event intervals.

## 3. Features (Causal at Event Timestamp `ts`)
- 16 event-time symbol indicators from `FEATURE_SET_VERSION = 1` + primary `signal_side` and `signal_strength`.
- Forward-only HMM regime probabilities (`prob_state_0..3` from `hmm_regime_v1`), SPY trailing 252-day volatility percentile, `spy_above_sma200`, and universe breadth (`breadth_above_sma50`).
- Cross-strategy agreement/opposition counts at `(symbol, ts)`, causal `days_since_last_signal`, completed (`t1 < ts`) rolling 20-trade strategy hit rate, and one-hot strategy ID.
- *(Extensible hook ready for LLM news features in variant (c).)*

## 4. Model, Calibration & Cross-Validation
- Classifier: Pooled uniqueness-weighted LightGBM (`LGBMClassifier`, `objective="binary"`, `max_depth=5`, `num_leaves=15`, `min_child_samples=40`).
- Calibration: Chronological `IsotonicRegression(out_of_bounds="clip")` fit on the trailing 20% of the training window (purged so `t1 < cal_start`).
- CV: 5-fold `PurgedKFold` with 5-day post-test embargo (`features.cv.PurgedKFold`).

## 5. Metrics (Pre-Holdout `PurgedKFold` OOF, `2016–2024`, 13,740 Pooled Events)

Full per-strategy ablation table and calibration reliability curve: `reports/meta_labelling.md` & `reports/img/meta_calibration.png`.

| Metric (`PurgedKFold` OOF, 5 folds, 5d embargo) | Raw LightGBM | Isotonic Calibrated |
|---|---:|---:|
| Base Positive Rate (`pt=2.0, sl=1.0, max_hold=10d`) | 41.1% | 41.1% |
| Brier Score (lower is better) | 0.2474 | **0.2443** |
| ROC-AUC (5/5 folds > 0.50) | 0.5308 | 0.5256 |
| Precision / Recall / F1 at `p_min = 0.55` | - | 0.389 / 0.004 / 0.007 |

DB Persistence: 13,740 primary signals stored in `signals` and 13,740 scored rows stored in `meta_scores` (`meta_labeller_v2`). Live inference verified via `POST /meta/score`.

## 6. Limitations & Risks
- Asymmetric Barrier Base Rate: With `pt_mult = 2.0` vs `sl_mult = 1.0`, the unconditional profit-take hit rate is typically below 50%, so calibrated probabilities above `p_min = 0.55` can be highly selective and skip many trades.
- Core-Universe Survivorship Bias: Training events come from the 2026 core equity universe; hold-out performance (`>= 2025-01-01`) will be checked in the final hold-out evaluation.
- Version Guard: Engine refuses to load any version whose `feature_set_version` tag differs from the running `FEATURE_SET_VERSION`.
