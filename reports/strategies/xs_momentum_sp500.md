# Strategy Report: `xs_momentum` -- Point-in-Time S&P 500 vs Core 53-Stock Comparison

## Study Metadata (Pre-Holdout Only, Follow-up study)
- Period: 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START`)
- Membership Source: `hanshof/sp500_constituents` (`sp_500_historical_components.csv`, point-in-time `snapshot <= rebalance_date`)
- Persisted S&P 500 Top-10% Run ID: `188075f0-8dc6-417b-bcd6-b4a1a78565d7` (viewable in Streamlit Dashboard v1)
- Git Commit: `a7cea24`

## 1. Survivorship-Bias Comparison: Core 53 Stocks vs Point-in-Time S&P 500

| Metric (After Costs) | Core 53 (Top 20%, ~10 stocks) | S&P 500 PIT (Top 20%, ~100 stocks) | S&P 500 PIT (Top 10%, ~50 stocks) |
|---|---:|---:|---:|
| Gross CAGR | 21.82% | 10.76% | 11.32% |
| **Net CAGR** | **21.45%** | **10.39%** | **10.87%** |
| Annualised Volatility | 22.81% | 18.85% | 20.96% |
| **Net Sharpe** | **0.97** | **0.62** | **0.60** |
| Net Sortino | 1.37 | 0.86 | 0.83 |
| Max Drawdown | -32.82% | -34.84% | -35.15% |
| Calmar Ratio | 0.65 | 0.30 | 0.31 |
| Annualised Turnover | 2.62x | 2.82x | 3.41x |
| Avg Gross Exposure | 88.01% | 87.93% | 87.96% |
| Beta to SPY | 1.05 | 0.94 | 1.00 |
| Deflated Sharpe Ratio | 0.998 | 0.906 | 0.896 |
| Total Costs | $7,739.77 | $4,760.96 | $5,671.44 |

### Quantified Core-Universe Survivorship-Bias Gap
- Same quantile (Top 20%, Core 53 minus S&P 500 PIT): CAGR difference = **+11.06%**, Sharpe difference = **+0.35**.
- Core Top 20% minus S&P 500 Top 10% decile: CAGR difference = **+10.58%**, Sharpe difference = **+0.37**.

## 2. Alpaca Market Data API Historical Coverage Audit (`2016-2024`)

- **Unique historical S&P 500 tickers (2016-01-01..2024-12-31, dot-normalized):** 680
- Tickers with usable SIP bars during S&P 500 tenure: 676 (99.4%)
- Tickers with ZERO bars returned by Alpaca: 2
- Tickers with ZERO overlapping bars during tenure (reused symbol): 2
- Tickers with partial/truncated coverage (>15d start/end gap): 4

> Data-Quality & Residual Bias Note: Free-plan Alpaca SIP includes delisted
> equities back to 2016 (99.4% usable coverage across all 680 S&P 500 constituents),
> which is why rerunning on point-in-time membership cuts Net CAGR roughly in half
> compared to the hindsight-chosen 2026 core list. The 4 missing/reused symbols below
> leave only minor residual coverage gaps; point-in-time membership prevents trading
> reused tickers after their S&P 500 removal.

### Historical S&P 500 Tickers with Zero Alpaca Bars (2 tickers)

`FI`, `SNDK`

### Tickers with Zero Overlap During S&P 500 Tenure -- Reused Ticker (2 tickers)

| Symbol | S&P 500 Tenure (2016-2024) | Alpaca Bar Span (Reused Entity) | Rows |
|---|---|---|---:|
| `STI` | 2016-01-01 .. 2019-12-05 | 2022-05-02 .. 2024-12-31 | 671 |
| `TE` | 2016-01-01 .. 2016-06-27 | 2020-01-10 .. 2024-12-31 | 1252 |

### Tickers with Partial Coverage (>15d Gap vs Membership Span, 4 tickers)

| Symbol | S&P 500 Span (2016-2024) | Alpaca Bar Span | Rows |
|---|---|---|---:|
| `ANDV` | 2016-01-01 .. 2018-09-24 | 2017-08-01 .. 2018-09-28 | 294 |
| `APTV` | 2016-01-01 .. 2024-12-31 | 2017-11-17 .. 2024-12-31 | 1790 |
| `FTI` | 2016-01-01 .. 2021-01-21 | 2017-01-17 .. 2024-12-31 | 2003 |
| `UAA` | 2016-01-01 .. 2022-06-09 | 2016-04-08 .. 2024-12-31 | 2198 |
