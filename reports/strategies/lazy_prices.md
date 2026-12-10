# lazy_prices v1.0

- Universe: Core 53 stocks (ETFs excluded; benchmark `SPY`)
- Period (Pre-Holdout Only): 2017-01-20 to 2024-12-31 (`< HOLDOUT_START`)
- Rebalance: Monthly (last XNYS trading day), long top quintile (most similar YoY 10-K Item 1A & Item 7 sections), avoid bottom quintile (big changers)
- **10-K Sections Loaded:** 850 sections -> 378 causal YoY filing pairs
- Persisted Run IDs: embedding=`a2b52914-db4f-417d-be89-14efe9dfdd4b`, tfidf=`0d5e502b-e813-4ae4-a043-f67931fafb43`
- Git Commit: `c54aa34`

## Metrics (Before Costs / After Costs)

| Variant | Gross / Net CAGR | Ann Vol | Gross / Net Sharpe | Sortino | MaxDD | Calmar | Hit Rate | Trades | Avg Gross Exp | DSR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lazy_prices (embedding)` | 19.62% / **19.51%** | 17.97% | 1.09 / **1.08** | 1.55 | -29.28% | 0.67 | 86.7% | 165 | 98.7% | 0.993 |
| `lazy_prices (TF-IDF baseline)` | 18.39% / **18.28%** | 17.74% | 1.04 / **1.04** | 1.49 | -32.77% | 0.56 | 89.1% | 165 | 98.7% | 0.991 |

## Charts

![Lazy Prices Net Equity Curve](../img/lazy_prices.png)

## Notes

- Trials (`n_trials` for DSR): 2 (embedding cosine + causal TF-IDF cosine).
- Look-ahead test status: Passed (`test_llm_strategies.py`).
- Risk-factor change summaries: Schema `RiskFactorChangeSummary` and prompt `services/llm/prompts/RiskFactorChangeSummary/v1.md` are ready to generate per-filing change summaries once `LLM_API_KEY` is configured.
