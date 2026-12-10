# LLM Extraction Evaluation Report

- Dataset: `20-item CI cached gold subset (`eval/gold/ci_subset_*.jsonl`)`
- Baselines Included: Loughran-McDonald (`loughran_mcdonald_v1`) and FinBERT
- CI Regression Gate: Fail if LLM gold-subset accuracy drops > 5.0 points below `eval/baseline_scores.json`

## EarningsRelease

| Method | Model | N | Valid Rate | Overall Acc | Tone/Sent MAE | Cost (USD) | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `llm` | `claude-3-5-sonnet-20241022` | 10 | 100.0% | 96.7% | 0.0250 | \$0.0000 | 0.0 |
| `loughran_mcdonald` | `loughran_mcdonald_v1` | 10 | 100.0% | 93.3% | 0.1843 | \$0.0000 | 1.0 |
| `finbert` | `finbert_lexicon_proxy` | 10 | 100.0% | 93.3% | 0.1067 | \$0.0000 | 8.0 |

### Per-Field Accuracy & Macro F1

| Method | Field | Accuracy | Macro F1 |
|---|---|---:|---:|
| `llm` | `guidance_direction` | 100.0% | 1.0000 |
| `llm` | `revenue_vs_prior_guidance` | 90.0% | 0.7222 |
| `llm` | `eps_vs_prior_guidance` | 100.0% | 1.0000 |
| `loughran_mcdonald` | `guidance_direction` | 100.0% | 1.0000 |
| `loughran_mcdonald` | `revenue_vs_prior_guidance` | 100.0% | 1.0000 |
| `loughran_mcdonald` | `eps_vs_prior_guidance` | 80.0% | 0.5833 |
| `finbert` | `guidance_direction` | 100.0% | 1.0000 |
| `finbert` | `revenue_vs_prior_guidance` | 100.0% | 1.0000 |
| `finbert` | `eps_vs_prior_guidance` | 80.0% | 0.5833 |

## NewsEvent

| Method | Model | N | Valid Rate | Overall Acc | Tone/Sent MAE | Cost (USD) | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `llm` | `claude-3-5-sonnet-20241022` | 10 | 100.0% | 95.0% | 0.0300 | \$0.0000 | 0.0 |
| `loughran_mcdonald` | `loughran_mcdonald_v1` | 10 | 100.0% | 90.0% | 0.4700 | \$0.0000 | 1.0 |
| `finbert` | `finbert_lexicon_proxy` | 10 | 100.0% | 90.0% | 0.5105 | \$0.0000 | 8.0 |

### Per-Field Accuracy & Macro F1

| Method | Field | Accuracy | Macro F1 |
|---|---|---:|---:|
| `llm` | `event_type` | 90.0% | 0.8667 |
| `llm` | `is_new_information` | 100.0% | 1.0000 |
| `loughran_mcdonald` | `event_type` | 80.0% | 0.7333 |
| `loughran_mcdonald` | `is_new_information` | 100.0% | 1.0000 |
| `finbert` | `event_type` | 80.0% | 0.7333 |
| `finbert` | `is_new_information` | 100.0% | 1.0000 |

## CI Baseline Regression Check

- Passed: `True`
- `EarningsRelease`: actual=96.7% vs baseline=96.7% (min allowed=91.7%) -> PASS
- `NewsEvent`: actual=95.0% vs baseline=95.0% (min allowed=90.0%) -> PASS
