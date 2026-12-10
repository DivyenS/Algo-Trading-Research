# LLM Look-Ahead Bias & Anonymisation Audit

- Pre-Holdout SEC 8-K Filings Audited: 1,109 (2020-01-03 to 2024-12-31)
- Extractor Evaluated: `loughran_mcdonald_v1` deterministic baseline (paid-API LLM comparison runs automatically once `LLM_API_KEY` is configured)
- Reference `LLM_TRAINING_CUTOFF` (`claude-3-5-sonnet-20241022`): 2024-04-30
- Entity Scrubbing Totals: company/ticker=24,742, products=7,965, people=1,588, dates/years=32,730

## Named vs Anonymised Score Agreement (Pre- vs Post-Training Cutoff)

| Slice | N | Mean Abs Diff | Mean Signed Diff | Pearson r |
|---|---:|---:|---:|---:|
| Full pre-holdout | 1,109 | 0.0371 | -0.0218 | 0.9231 |
| Pre-cutoff (`< 2024-04-30`) | 970 | 0.0379 | -0.0216 | 0.9257 |
| Post-cutoff (`>= 2024-04-30`) | 139 | 0.0318 | -0.0233 | 0.8877 |

## Backtest Impact: Named vs Anonymised `llm_pead`

| Variant | Gross / Net CAGR | Ann Vol | Gross / Net Sharpe | Sortino | MaxDD | Calmar | Hit Rate | Trades | Avg Gross Exp | DSR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm_pead (named)` | 1.66% / **1.06%** | 15.29% | 0.18 / **0.15** | 0.19 | -31.74% | 0.03 | 60.2% | 1,149 | 64.7% | 0.424 |
| `llm_pead (anonymised)` | 3.40% / **2.78%** | 15.61% | 0.29 / **0.25** | 0.34 | -29.92% | 0.09 | 59.4% | 1,151 | 65.9% | 0.519 |

## Interpretation

Because the deterministic Loughran-McDonald baseline has zero parametric company memory, named vs anonymised differences reflect only entity-name words that overlap with financial sentiment tokens (very small gap). Once an LLM API key is configured, re-running this audit with the generative model directly isolates memorised post-event outcome leakage across the `LLM_TRAINING_CUTOFF` boundary.
