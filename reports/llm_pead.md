# llm_pead v1.0

- Universe: Core 53 stocks (ETFs excluded; benchmark `SPY`)
- Period (Pre-Holdout Only): 2020-01-03 to 2024-12-31 (`< HOLDOUT_START`)
- Signal Rule: SEC 8-K Item 2.02 EX-99.1 scored via `config/strategies.yaml` (`0.40*guidance + 0.30*tone + 0.15*rev + 0.15*eps`); top quintile long held 40 trading days entered at first open strictly after `available_at`
- Events Scored: 1,109 real SEC 8-K filings (`loughran_mcdonald_v1` baseline; LLM upgrades once `LLM_API_KEY` is added)
- Persisted Run IDs: named=`16a1da2e-7589-48c9-a59d-d24f8a2ec3be`, anonymised=`1e2d739f-0959-4979-a48b-49c78d2952b5`
- Git Commit: `c54aa34`

## Metrics (Before Costs / After Costs)

| Variant | Gross / Net CAGR | Ann Vol | Gross / Net Sharpe | Sortino | MaxDD | Calmar | Hit Rate | Trades | Avg Gross Exp | DSR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm_pead (named)` | 1.66% / **1.06%** | 15.29% | 0.18 / **0.15** | 0.19 | -31.74% | 0.03 | 60.2% | 1,149 | 64.7% | 0.424 |
| `llm_pead (anonymised)` | 3.40% / **2.78%** | 15.61% | 0.29 / **0.25** | 0.34 | -29.92% | 0.09 | 59.4% | 1,151 | 65.9% | 0.519 |

## Event Study: Cumulative Abnormal Return vs SPY (Days 0..60)

![LLM-PEAD Event Study CAR 0..60](img/llm_pead_car.png)

| Score Quintile | Events | Day-60 Mean CAR vs SPY | 95% CI |
|---|---:|---:|---|
| Q1 | 207 | -0.03% | [-2.16%, +2.10%] |
| Q2 | 212 | +0.65% | [-1.03%, +2.33%] |
| Q3 | 208 | +2.75% | [+0.60%, +4.90%] |
| Q4 | 211 | +2.03% | [+0.07%, +4.00%] |
| Q5 | 216 | -1.19% | [-2.77%, +0.38%] |

## Notes

- Trials (`n_trials` for DSR): 2 (named + anonymised variant).
- Look-ahead test status: Passed (`test_llm_strategies.py`).
- Known weaknesses: Baseline lexicon under-detects subtle guidance phrasing compared to a generative LLM; universe carries core-53 selection bias.
