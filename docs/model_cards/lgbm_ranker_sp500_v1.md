# Model Card: `lgbm_ranker` v1 (`sp500_pit` Universe)

- Date: 2026-12-10
- Status: Trained on pre-holdout 2016-01-01 to 2024-12-31, registered in MLflow as `lgbm_ranker` **v3** (`run_id=38fb2a970e4d47ebb4ae0a425aca282f`, tags `universe=sp500_pit`, `feature_set_version=1`). **`@production` alias NOT moved** (remains on v2 pending manual review).
- Feature Set Version: `FEATURE_SET_VERSION = 1` (`universe='sp500_pit'`, 102 point-in-time features, 1,417,103 rows, hash `4180cb70c7f98d84`)
- Persisted OOF Artefacts: Backtest run `535ea7d7-9c39-4de6-9524-0fe2d8401e87`; 996,603 OOF scores in DB `signals` (`strategy='lgbm_ranker_oof_sp500_v1'`) and `data/ml/lgbm_oof_scores_sp500_v1.parquet`.

## 1. Purpose
Cross-sectionally rank active point-in-time S&P 500 constituents (`sp500_pit`) weekly to predict 5-day volatility-adjusted forward returns, holding the top 10% of active members (~50 stocks) weighted inversely by trailing 20-day volatility and constrained by `RiskLayer.from_db` caps. Recommendations only - never places orders.

## 2. Data & Point-in-Time Hygiene
- Price Source: Alpaca Market Data API (free plan, SIP raw daily bars `bars_daily` + `corporate_actions` -> `bars_daily_adj` view).
- Universe: Point-in-time S&P 500 membership (`fja05680/sp500` historical snapshots + Wikipedia `#constituents` + `config/sp500_aliases.yaml`), 683 canonical constituents in `2016-2024` (677 usable = 99.12%).
- Membership Rule: Both cross-sectional feature ranking and target ranking at timestamp `t` use ONLY active S&P 500 members (`snapshot <= t`). Removed/delisted constituents are force-exited on the removal date.
- Sectors: SEC EDGAR 4-digit SIC codes (`config/sic_sectors.yaml`), 99.56% coverage in `2016-2024`; unmapped tickers map to `"Unknown"` (still subject to the 30% sector cap).
- Training Range (Pre-Holdout Only): 2016-01-01 to 2024-12-31 (`< HOLDOUT_START = 2025-01-01`).

## 3. Features, Target & Hyperparameters (Frozen - Identical to the Core-53 Model)
- All 102 deterministic `float64` features from `packages/features` (`build_feature_set(version=1, membership_mask=...)`), daily cross-sectionally rank-normalised among active members at `t`.
- Target: member-only cross-sectional rank of `(close[t+5] / close[t] - 1) / std_20(ret_1d[t])`, discretized to 10 relevance bins (0..9).
- Identical `DEFAULT_LGBM_RANKER_PARAMS` (`objective="lambdarank"`, `n_estimators=200`, `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=30`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=5.0`, `seed=42`). No re-tuning.

## 4. Cross-Validation Method
- Expanding 5-fold purged & embargoed walk-forward CV (`purge_days=5`, `embargo_days=5`, `min_train_days=252`).

## 5. Out-of-Sample Metrics (2017-02-08 to 2024-12-31, Pre-Holdout)

Full report & charts: `reports/strategies/lgbm_ranker_sp500_v1.md` and `reports/sp500_universe.md`.

| Metric (OOF Walk-Forward, `2017-2024`) | `lambdarank` (`RiskLayer`) | `regression` Baseline (Uncapped) |
|---|---:|---:|
| Mean Daily Spearman IC | **+0.0240** (5/5 folds positive) | +0.0260 (5/5 folds positive) |
| IC t-statistic | **+6.85** | +6.89 |
| IC Information Ratio | **+0.154** | +0.155 |
| Top-Decile minus Bottom-Decile 5d Return (raw) | -0.033% | -0.044% |
| Weekly Top-10% Gross CAGR | 8.87% | 11.53% |
| **Weekly Top-10% Net CAGR (after costs)** | **5.92%** | **8.25%** |
| **Weekly Top-10% Net Sharpe (after costs)** | **0.55** | **0.59** |
| Net Sortino | 0.73 | 0.81 |
| Max Drawdown | -22.68% | -34.20% |
| Annualised Turnover | 22.90x | 24.90x |
| Deflated Sharpe Ratio (`n_trials = 2`) | 0.844 | 0.865 |
| Total Transaction Costs (on \$100k) | \$26,534.41 | \$32,570.54 |

Top-5 TreeSHAP features: `rvol_ratio_20_60` (0.114), `rvol_20_cs_z` (0.077), `rvol_20_sec_neut` (0.039), `rvol_20` (0.038), `ret_kurt_60` (0.034).

## 6. Limitations
- High Turnover Cost Drag: Weekly top-10% rebalancing across ~50 names incurs 22.90x annualised turnover (`~2.95%`/yr cost drag), which is a primary motivation for testing monthly rebalancing + no-trade band as future work.
- Volatility-Dominated Signal (v1 Technical Features Only): Because v1 contains only price/volume/volatility indicators and the target is vol-adjusted return rank, TreeSHAP importance concentrates heavily on volatility ratios (tilting toward lower-volatility names whose raw unadjusted decile spread is slightly negative in a strong equity bull market). SEC XBRL fundamentals in (`FEATURE_SET_VERSION = 2`) will test whether profitability, valuation, and quality signals improve cross-sectional discrimination.
- Drawdown Caps: Enforcing -10% drawdown halving and -20% entry pauses cuts MaxDD from -34.2% to -22.7% at the expense of upside participation during rapid recoveries.
- Hold-Out Boundary: Data `>= 2025-01-01` has NOT been touched; final evaluation is deferred to the final hold-out evaluation.
