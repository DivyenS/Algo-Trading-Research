# Model Card: `lgbm_ranker`

- Date: 2026-12-09
- Status: Trained on pre-holdout `2016–2024`, registered in MLflow as `lgbm_ranker` v1 (`@production`, `run_id=0541612475fe4967b3f8568c7ca474e8`)
- Feature Set Version: `FEATURE_SET_VERSION = 1` (102 point-in-time features)

## 1. Purpose
Rank the 53-stock core equity universe cross-sectionally each week to predict 5-day volatility-adjusted forward returns, selecting the top 10 stocks by predicted score with causal inverse-volatility portfolio weights (`services/engine/src/engine/ml/lgbm_ranker.py`). Recommendations only - never places orders.

## 2. Data
- Source: Alpaca Market Data API (free plan, SIP adjusted daily bars, `bars_daily_adj`).
- Universe: 53 core stocks in `config/universe.yaml` (all 14 ETFs excluded from ranking targets/holdings; SPY & sector ETFs used as exogenous feature benchmarks).
- Training Range (Pre-Holdout Only): 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START = 2025-01-01`).

## 3. Features & Preprocessing
- All 102 deterministic `float64` features from `packages/features` (`build_feature_set(version=1)`).
- Cross-sectionally rank-normalised daily into `(0, 1]` via `rank_normalise_features_daily`, with missing entries filled to neutral cross-sectional median 0.5. Point-in-time per timestamp `t`.

## 4. Target & Model Architecture
- Target: Cross-sectional rank of `(close[t+5] / close[t] - 1) / std_20(ret_1d[t])`, discretized to 10 integer relevance grades (0..9) for ranking.
- Primary Model: LightGBM (`LGBMRanker`, `objective="lambdarank"`, query group = UTC trading date).
- Baseline Comparison: LightGBM (`LGBMRegressor`, `objective="regression"`) trained on the same folds as a fair comparison.

## 5. Cross-Validation Method
- Expanding 5-fold walk-forward CV (`features.labels.purged_walk_forward_splits`) with **5-day purging** (drops training samples whose 5-day forward label window overlaps the test fold start) and **5-day embargo**.

## 6. Metrics (Pre-Holdout Out-of-Sample Walk-Forward CV, 2017-02-08 to 2024-12-31)

Full report with per-fold IC, decile spread chart, and exact TreeSHAP top-20 chart: `reports/strategies/lgbm_ranker.md`.

| Metric (OOF Walk-Forward, `2017–2024`) | `lambdarank` | `regression` Baseline |
|---|---:|---:|
| Mean Daily Spearman IC | **+0.0193** (5/5 folds positive) | +0.0037 (3/5 folds positive) |
| IC t-statistic | **+4.60** | +0.93 |
| IC Information Ratio | **+0.103** | +0.021 |
| Top-Decile minus Bottom-Decile 5d Return | +0.017% | +0.025% |
| Weekly Top-10 Gross CAGR | 19.84% | 22.61% |
| Weekly Top-10 Net CAGR (after costs) | 16.41% | 18.91% |
| Weekly Top-10 Net Sharpe (after costs) | 0.97 | 1.02 |
| Max Drawdown | -30.23% | -28.64% |
| Annualised Turnover | 24.30x | 25.56x |
| Deflated Sharpe Ratio (`n_trials = 2`) | 0.982 | 0.989 |
| Total Transaction Costs (on \$100k) | \$45,352.01 | \$53,095.07 |

Top-5 TreeSHAP features: `rvol_ratio_20_60` (0.201), `rvol_20` (0.076), `ret_kurt_60` (0.047), `sma_50_vs_200` (0.029), `vol_zscore_20` (0.025).

## 7. Limitations & Risks
- Survivorship Bias: The 53-stock core universe was selected in 2026; cross-sectional return magnitude is inflated relative to a point-in-time S&P 500 universe (see `reports/strategies/xs_momentum_sp500.md`).
- Weekly Turnover & Costs: Weekly rebalancing across 10 names incurs spread + impact costs modelled by `config/costs.yaml`; net-of-cost edge can be small if IC < 0.02.
- Regime Sensitivity: Cross-sectional tree models can experience sharp drawdowns during sudden factor/momentum crashes.
- Version Guard: Engine refuses to load any registered version whose `feature_set_version` tag differs from the running `FEATURE_SET_VERSION`.
