# Strategy Report: `lgbm_ranker_sp500_v1` (v1, `sp500_pit`)

- Period (Pre-Holdout Only): 2016-01-01 to 2024-12-31 (OOF evaluation from 2017-02-08 to 2024-12-31, strictly `< HOLDOUT_START`)
- CV Method: 5-fold expanding walk-forward (5-day purge & 5-day embargo), identical `DEFAULT_LGBM_RANKER_PARAMS`
- MLflow Registry: `lgbm_ranker` version 3 (`tags: universe=sp500_pit, feature_set_version=1`, `@production` NOT moved)
- Persisted OOF Backtest Run ID: `535ea7d7-9c39-4de6-9524-0fe2d8401e87` (996,603 OOF scores in `signals`/`lgbm_ranker_oof_sp500_v1` + `data/ml/lgbm_oof_scores_sp500_v1.parquet`)
- Git Commit: `9d9a539`

> Point-in-Time S&P 500 Universe (`sp500_pit`): Trained and evaluated on active point-in-time S&P 500 constituents at each timestamp `t` (no survivorship bias). The persisted `lambdarank` OOF backtest enforces `RiskLayer.from_db` caps (10% symbol, 30% sector incl. `Unknown`, 1.5 gross, 1.0 net, -10% drawdown halve / -20% pause); the diagnostic `regression` baseline column is uncapped for raw signal comparison.

## 1. Out-of-Sample Cross-Sectional IC & Weekly Strategy Performance (After Costs)

| Metric (OOF Walk-Forward) | LightGBM `lambdarank` (RiskLayer) | LightGBM `regression` Baseline (Uncapped) |
|---|---:|---:|
| Mean Daily Spearman IC | +0.0240 | +0.0260 |
| IC t-statistic | +6.85 | +6.89 |
| IC Information Ratio | +0.154 | +0.155 |
| Top-Decile minus Bottom-Decile 5d Return (raw) | -0.033% | -0.044% |
| Weekly Top-10% Gross CAGR | 8.87% | 11.53% |
| **Weekly Top-10% Net CAGR** | **5.92%** | **8.25%** |
| **Weekly Top-10% Net Sharpe** | **0.55** | **0.59** |
| Net Sortino | 0.73 | 0.81 |
| Max Drawdown | -22.68% | -34.20% |
| Annualised Turnover | 22.90x | 24.90x |
| Deflated Sharpe Ratio (n_trials=2) | 0.844 | 0.865 |
| Total Costs (USD on $100k) | $26,534.41 | $32,570.54 |

## 2. Per-Fold Walk-Forward IC

| Fold | Train Window | Test Window | LambdaRank IC (t) | Regression IC (t) |
|---:|---|---|---:|---:|
| 1 | 2016-02-02..2017-01-31 | 2017-02-08..2018-09-04 | +0.0275 (+4.71) | +0.0205 (+3.29) |
| 2 | 2016-02-02..2018-08-27 | 2018-09-05..2020-04-01 | +0.0228 (+2.94) | +0.0428 (+6.01) |
| 3 | 2016-02-02..2020-03-25 | 2020-04-02..2021-10-26 | +0.0339 (+3.87) | +0.0258 (+2.37) |
| 4 | 2016-02-02..2021-10-19 | 2021-10-27..2023-05-24 | +0.0133 (+1.50) | +0.0118 (+1.29) |
| 5 | 2016-02-02..2023-05-17 | 2023-05-25..2024-12-23 | +0.0224 (+2.99) | +0.0291 (+3.66) |

## 3. Decile Spread & Exact TreeSHAP Feature Importances

![Decile Spread](../img/lgbm_ranker_sp500_v1_deciles.png)

![TreeSHAP Summary](../img/lgbm_ranker_sp500_v1_shap.png)

| Rank | Feature | Mean \|TreeSHAP\| |
|---:|---|---:|
| 1 | `rvol_ratio_20_60` | 0.11433 |
| 2 | `rvol_20_cs_z` | 0.07698 |
| 3 | `rvol_20_sec_neut` | 0.03928 |
| 4 | `rvol_20` | 0.03838 |
| 5 | `ret_kurt_60` | 0.03421 |
| 6 | `vol_zscore_20` | 0.02446 |
| 7 | `plus_di_14` | 0.02028 |
| 8 | `atr_pct_20` | 0.01577 |
| 9 | `log_adv_60` | 0.01262 |
| 10 | `adx_14` | 0.01115 |
| 11 | `dist_52w_high` | 0.01068 |
| 12 | `vol_ratio_5_20` | 0.00731 |
| 13 | `beta_spy_60` | 0.00654 |
| 14 | `rvol_60` | 0.00614 |
| 15 | `sma_50_vs_200` | 0.00507 |
