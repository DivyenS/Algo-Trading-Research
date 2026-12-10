# Strategy Report: `lgbm_ranker`

- Period (Pre-Holdout Only): 2016-01-01 to 2024-12-31 (OOF evaluation from 2017-02-08 to 2024-12-31, strictly `< HOLDOUT_START`)
- CV Method: 5-fold expanding walk-forward (5-day purge & 5-day embargo)
- Git Commit: `c54aa34`

> Survivorship-Bias Caveat: Trained and evaluated on the 53 core stocks chosen in 2026 (`config/universe.yaml`); absolute returns are inflated by survivorship bias.

## 1. Out-of-Sample Cross-Sectional IC & Weekly Strategy Performance (After Costs)

| Metric (OOF Walk-Forward) | LightGBM `lambdarank` | LightGBM `regression` Baseline |
|---|---:|---:|
| Mean Daily Spearman IC | +0.0193 | +0.0037 |
| IC t-statistic | +4.60 | +0.93 |
| IC Information Ratio | +0.103 | +0.021 |
| Top-Decile minus Bottom-Decile 5d Return | +0.017% | +0.025% |
| Weekly Top-10 Gross CAGR | 19.84% | 22.61% |
| **Weekly Top-10 Net CAGR** | **16.41%** | **18.91%** |
| **Weekly Top-10 Net Sharpe** | **0.97** | **1.02** |
| Net Sortino | 1.34 | 1.46 |
| Max Drawdown | -30.23% | -28.64% |
| Annualised Turnover | 24.30x | 25.56x |
| Deflated Sharpe Ratio (n_trials=2) | 0.982 | 0.989 |
| Total Costs (USD on $100k) | $45,352.01 | $53,095.07 |

## 2. Per-Fold Walk-Forward IC

| Fold | Train Window | Test Window | LambdaRank IC (t) | Regression IC (t) |
|---:|---|---|---:|---:|
| 1 | 2016-02-02..2017-01-31 | 2017-02-08..2018-09-04 | +0.0138 (+1.58) | -0.0117 (-1.34) |
| 2 | 2016-02-02..2018-08-27 | 2018-09-05..2020-04-01 | +0.0294 (+3.08) | +0.0153 (+1.59) |
| 3 | 2016-02-02..2020-03-25 | 2020-04-02..2021-10-26 | +0.0170 (+1.80) | +0.0163 (+1.81) |
| 4 | 2016-02-02..2021-10-19 | 2021-10-27..2023-05-24 | +0.0151 (+1.41) | -0.0100 (-1.15) |
| 5 | 2016-02-02..2023-05-17 | 2023-05-25..2024-12-23 | +0.0211 (+2.53) | +0.0084 (+1.08) |

## 3. Decile Spread & Exact TreeSHAP Feature Importances

![Decile Spread](../img/lgbm_ranker_deciles.png)

![TreeSHAP Summary](../img/lgbm_ranker_shap.png)

| Rank | Feature | Mean \|TreeSHAP\| |
|---:|---|---:|
| 1 | `rvol_ratio_20_60` | 0.20140 |
| 2 | `rvol_20` | 0.07561 |
| 3 | `ret_kurt_60` | 0.04696 |
| 4 | `sma_50_vs_200` | 0.02902 |
| 5 | `vol_zscore_20` | 0.02526 |
| 6 | `bb_bandwidth_20_2` | 0.02367 |
| 7 | `rvol_20_sec_neut` | 0.02234 |
| 8 | `vol_ratio_5_20` | 0.02133 |
| 9 | `rvol_60` | 0.02100 |
| 10 | `beta_spy_60` | 0.02082 |
| 11 | `plus_di_14` | 0.02039 |
| 12 | `log_adv_60` | 0.01948 |
| 13 | `parkinson_vol_20` | 0.01635 |
| 14 | `dist_52w_low` | 0.01610 |
| 15 | `mom_6_1` | 0.01305 |
