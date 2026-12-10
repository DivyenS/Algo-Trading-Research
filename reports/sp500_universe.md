# Point-in-Time S&P 500 Universe Report

## Verdict

> **Use the `sp500_pit` numbers.** The legacy Core-53 universe
> (`config/universe.yaml`) was hand-selected in 2026 with hindsight and suffers from
> severe survivorship bias. Every strategy below is evaluated with frozen parameters
> from `config/strategies.yaml` (no re-tuning), strict point-in-time membership
> (`snapshot <= t`, forced exit on removal), member-only cross-sectional features, and
> `RiskLayer.from_db` caps (10% symbol, 30% sector including `Unknown`, 1.5 gross,
> 1.0 net, drawdown halve/pause).

## 1. Universe, Data Ingestion, Alias, and Sector Audit

- Git Commit: `9d9a539`
- Research Window (Pre-Holdout): 2016-01-01 to 2024-12-31 (`< HOLDOUT_START`)
- Ingested Market Data Span: 2016-01-01 to 2026-12-08 (latest membership snapshot: 2026-12-09)
- Membership Source: `fja05680/sp500` historical snapshots + live Wikipedia `#constituents` snapshot + `config/sp500_aliases.yaml`
- Canonical Historical S&P 500 Tickers (2016-2026): 724 (research window 2016-2024: 683, current active S&P 500 members covered by 17:00 NY `daily-update`: 503)
- Raw DB Storage: `bars_daily` total rows = 1,783,837, `bars_daily_adj` S&P 500 rows = 1,745,970, `corporate_actions` total rows = 20,779, DQ errors = 0
- Ticker Rename & Reuse Handling (`config/sp500_aliases.yaml`): 26 canonical 1:1 renames (e.g. `FI -> FISV`, `FB -> META`, `MMC -> MRSH`, `BK -> BNY`), 6 stitched 1:1 renames (`TSO->ANDV`, `CDAY->DAY`, `MYL->VTRS`, `DISCA->WBD`, `COG->CTRA`, `CBS->VIAC`), 15 reused-ticker guards (e.g. `SNDK` split into `SNDK_2016` <= 2016-05-12 vs `SNDK` >= 2025-02-13; unrelated post-delisting bars dropped for `STI`, `TE`, `SE`, `MON`, `PX`, `XL`, `LB`; pre-merger Contura Energy dropped from `CTRA`; mismatched `PARA` excluded).
- Usable Alpaca SIP Coverage (2016-2024): `677 / 683` (missing: 6, partial >15d gap: 6)
- SEC EDGAR CIK & SIC Sector Coverage (2016-2026): CIK mapped = 722 (99.72%), SIC sector mapped = 721 (99.59%; research window: 99.56%), `Unknown` = 3 (`AABA, FRC, SBNY`).

### Sector Breakdown (SEC EDGAR 4-Digit SIC -> `config/sic_sectors.yaml`)

| Sector | Tickers |
|---|---:|
| Communication | 40 |
| Consumer Discretionary | 86 |
| Consumer Staples | 49 |
| Energy | 42 |
| Financials | 103 |
| Health Care | 84 |
| Industrials | 96 |
| Materials | 36 |
| Real Estate | 38 |
| Technology | 113 |
| Unknown | 3 |
| Utilities | 34 |

## 2. Core-53 vs `sp500_pit` Side-by-Side (After Costs, 2016-2024)

| Strategy | Universe | Run ID | Period | Net CAGR | Ann Vol | Sharpe | Sortino | Max DD | Turnover | Avg Exp | SPY Beta | DSR |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trend_ma_adx | Core-53 | `14442e54` | 2016-01-01..2024-12-31 | 4.41% | 5.07% | 0.88 | 1.17 | -12.55% | 0.96x | 35.05% | 0.23 | 0.994 |
| trend_ma_adx | sp500_pit | `2017bcd8` | 2016-01-01..2024-12-31 | 1.84% | 3.86% | 0.49 | 0.64 | -10.79% | 0.80x | 26.50% | 0.17 | 0.924 |
| xs_momentum | Core-53 | `6f1f4d35` | 2016-01-01..2024-12-31 | 21.45% | 22.81% | 0.97 | 1.37 | -32.82% | 2.62x | 88.01% | 1.05 | 0.998 |
| xs_momentum | sp500_pit | `7ba8247f` | 2016-01-01..2024-12-31 | 5.39% | 16.42% | 0.40 | 0.54 | -27.70% | 4.36x | 76.71% | 0.71 | 0.884 |
| bb_rsi2_meanrev | Core-53 | `869e87ba` | 2016-01-01..2024-12-31 | 4.89% | 9.33% | 0.56 | 0.77 | -16.20% | 12.81x | 19.87% | 0.28 | 0.944 |
| bb_rsi2_meanrev | sp500_pit | `7c8dd1ca` | 2016-01-01..2024-12-31 | -0.82% | 9.64% | -0.04 | -0.05 | -32.42% | 30.87x | 40.11% | 0.25 | 0.456 |
| donchian_turtle | Core-53 | `cb891543` | 2016-01-01..2024-12-31 | 17.27% | 17.47% | 1.00 | 1.39 | -30.12% | 11.27x | 123.50% | 0.64 | 0.998 |
| donchian_turtle | sp500_pit | `5dcb786a` | 2016-01-01..2024-12-31 | 3.95% | 11.01% | 0.41 | 0.55 | -21.17% | 10.67x | 79.88% | 0.43 | 0.886 |
| lgbm_ranker (v1 OOF) | Core-53 | `3fdb055d` | 2017-02-08..2024-12-31 | 16.41% | 17.23% | 0.97 | 1.34 | -30.23% | 24.30x | 99.80% | 0.81 | 0.982 |
| lgbm_ranker (v1 OOF) | sp500_pit | `535ea7d7` | 2017-02-08..2024-12-31 | 5.92% | 11.69% | 0.55 | 0.73 | -22.68% | 22.90x | 93.33% | 0.51 | 0.844 |
| lazy_prices (emb) | Core-53 | `a2b52914` | 2017-01-20..2024-12-31 | 19.51% | 17.97% | 1.08 | 1.55 | -29.28% | 0.79x | 98.67% | 0.90 | 0.993 |
| lazy_prices (emb) | sp500_pit | `984748a9` | 2017-01-20..2024-12-31 | 9.43% | 13.86% | 0.72 | 0.99 | -27.76% | 1.56x | 86.70% | 0.68 | 0.931 |
| lazy_prices (TF-IDF) | Core-53 | `0d5e502b` | 2017-01-20..2024-12-31 | 18.28% | 17.74% | 1.04 | 1.49 | -32.77% | 0.83x | 98.67% | 0.85 | 0.991 |
| lazy_prices (TF-IDF) | sp500_pit | `d2cd6c45` | 2017-01-20..2024-12-31 | 7.92% | 13.54% | 0.63 | 0.87 | -27.20% | 1.58x | 85.79% | 0.66 | 0.893 |

## 3. Quantified Survivorship-Bias Gap (`Core-53` minus `sp500_pit`)

| Strategy | Core-53 CAGR | `sp500_pit` CAGR | CAGR Gap | Core-53 Sharpe | `sp500_pit` Sharpe | Sharpe Gap | Max DD Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| trend_ma_adx | 4.41% | 1.84% | **+2.57%** | 0.88 | 0.49 | **+0.39** | -1.76% |
| xs_momentum | 21.45% | 5.39% | **+16.06%** | 0.97 | 0.40 | **+0.56** | -5.11% |
| bb_rsi2_meanrev | 4.89% | -0.82% | **+5.70%** | 0.56 | -0.04 | **+0.60** | +16.22% |
| donchian_turtle | 17.27% | 3.95% | **+13.32%** | 1.00 | 0.41 | **+0.59** | -8.95% |
| lgbm_ranker (v1 OOF) | 16.41% | 5.92% | **+10.48%** | 0.97 | 0.55 | **+0.42** | -7.55% |
| lazy_prices (emb) | 19.51% | 9.43% | **+10.09%** | 1.08 | 0.72 | **+0.36** | -1.52% |
| lazy_prices (TF-IDF) | 18.28% | 7.92% | **+10.36%** | 1.04 | 0.63 | **+0.40** | -5.58% |

## 4. Aggregate Exposure & Risk-Layer Cap Binding on `sp500_pit`

| Strategy (`sp500_pit`) | Avg Gross Exp | % Days Any Cap Binds | Symbol 10% | Sector 30% | Gross 1.5 | Net 1.0 | DD Halve (-10%) | DD Pause (-20%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| trend_ma_adx | 26.50% | 0.09% | 0.00% | 0.00% | 0.00% | 0.00% | 0.09% | 0.00% |
| xs_momentum | 76.71% | 45.41% | 0.00% | 30.21% | 0.00% | 0.00% | 13.52% | 1.68% |
| bb_rsi2_meanrev | 40.11% | 57.11% | 0.00% | 12.50% | 0.00% | 0.00% | 31.14% | 14.40% |
| donchian_turtle | 79.88% | 43.90% | 0.31% | 1.99% | 0.00% | 0.00% | 34.76% | 7.02% |
| lgbm_ranker (v1 OOF) | 93.33% | 31.25% | 0.00% | 21.79% | 0.00% | 0.00% | 8.56% | 0.91% |
| lazy_prices (emb) | 86.70% | 18.81% | 0.95% | 0.00% | 0.00% | 0.00% | 15.16% | 2.70% |
| lazy_prices (TF-IDF) | 85.79% | 22.06% | 0.95% | 0.00% | 0.00% | 0.00% | 18.31% | 2.80% |

## 5. ML (`lgbm_ranker` v1) & 10-K (`lazy_prices`) Coverage Details

- **lgbm_ranker v1 (sp500_pit):** MLflow `lgbm_ranker` v3 (`tags: universe=sp500_pit, feature_set_version=1`; `@production` kept untouched on v2); 5-fold purged walk-forward OOF daily Spearman IC = +0.0240 (`t = +6.85`, 5/5 folds positive); 996,603 OOF scores persisted in `signals` (`lgbm_ranker_oof_sp500_v1`) and `data/ml/lgbm_oof_scores_sp500_v1.parquet`; full strategy report in `reports/strategies/lgbm_ranker_sp500_v1.md` and model card in `docs/model_cards/lgbm_ranker_sp500_v1.md`.
- **lazy_prices 10-K ingestion (A3, zero paid LLM):** Ingested 5,449 parent SEC 10-K filings (667 symbols, 5,298 `item_1a` + 5,333 `item_7` sections, 0 errors) at `<= 8 req/s` with `SEC_USER_AGENT` and embedded all 10,631 sections via `local_hashing_v1` (`$0.00` LLM cost), yielding 4,696 causal YoY filing pairs across 643 historical S&P 500 constituents. Embedding variant (9.43% CAGR, 0.72 Sharpe) outperformed TF-IDF baseline (7.92% CAGR, 0.63 Sharpe) on `sp500_pit`.
- RiskLayer vs Survivorship-Bias Decomposition: Existing Core-53 standalone runs were executed without the `RiskLayer`, whereas all `sp500_pit` runs enforce `RiskLayer.from_db` (10% symbol, 30% sector incl. `Unknown`, 1.5 gross, 1.0 net, -10% drawdown halve / -20% pause). As a diagnostic on `xs_momentum_sp500` (top 10%): uncapped = 10.28% Net CAGR / 0.57 Sharpe / -36.18% MaxDD (6,125 trades); exposure caps only = 9.52% Net CAGR / 0.55 Sharpe / -35.80% MaxDD (6,124 trades); full `RiskLayer` = 5.39% Net CAGR / 0.40 Sharpe / -27.70% MaxDD (8,913 trades). Thus roughly half of the `Core-53` (21.45%) -> `sp500_pit` (5.39%) gap is survivorship bias (-11.17%/yr) and the remainder is sector + drawdown de-risking (which cuts MaxDD by 8.5 percentage points).

## 6. Remaining Missing & Partial Tickers (2016-2024 Research Window)

- Missing / Zero-Usable-Bar Tickers (6): `AABA`, `PARA`, `SNDK_2016`, `STI`, `TE`, `WYND`

### Partial Coverage Tickers (>15d Gap vs Membership Span, 6 tickers)

| Symbol | Member Span | Alpaca Bar Span | Rows |
|---|---|---|---:|
| `APTV` | 2016-01-01..2024-12-23 | 2017-11-17..2026-12-08 | 2275 |
| `ARNC` | 2016-01-01..2020-04-03 | 2016-11-01..2023-08-17 | 1709 |
| `BKR` | 2016-01-01..2024-12-23 | 2017-07-05..2026-12-08 | 2371 |
| `FTI` | 2016-01-01..2021-01-21 | 2017-01-17..2026-12-08 | 2488 |
| `IR` | 2016-01-01..2024-12-23 | 2017-05-12..2026-12-08 | 2407 |
| `UAA` | 2016-01-01..2022-06-09 | 2016-04-08..2026-12-08 | 2683 |

