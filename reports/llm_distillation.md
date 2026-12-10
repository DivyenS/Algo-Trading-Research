# LLM Distillation Report

> Status: Pre-distillation baseline recorded on the 20-item CI gold subset. Next step: approve teacher API spend (`LLM_DAILY_BUDGET_USD`), export 5k-10k teacher labels via `uv run python -m llm export-distill`, run QLoRA fine-tuning in `notebooks/05_llm_distillation.ipynb` on Colab GPU, and serve via Ollama to update the student rows.

## Pipeline Overview

1. Teacher labelling: run large model over 5,000-10,000 filings/news respecting `LLM_DAILY_BUDGET_USD` (needs manual approval of API spend).
2. Export chronological ShareGPT/JSONL dataset via `llm.distillation.export_distillation_dataset`.
3. Fine-tune a small open-weight instruct model (Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct) with QLoRA in Colab using `notebooks/05_llm_distillation.ipynb` (run manually on a Colab GPU).
4. Export GGUF and serve locally through Ollama (`LLM_PROVIDER=ollama`, `LLM_SMALL_MODEL_ENDPOINT=http://ollama:11434`, model `fin-extractor-distilled`).

## Teacher vs Student Benchmark (per 1,000 Documents)

| Schema | Teacher | Student | N | Teacher-Student Agreement | Teacher Gold Acc | Student Gold Acc | Teacher \$/1k | Student \$/1k | Teacher s/1k | Student s/1k |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EarningsRelease` | `claude-3-5-sonnet-20241022` | `loughran_mcdonald_v1 (pre-QLoRA local baseline)` | 10 | 90.0% | 96.7% | 93.3% | \$3.14 | \$0.00 | 620.0s | 2.0s |
| `NewsEvent` | `claude-3-5-sonnet-20241022` | `loughran_mcdonald_v1 (pre-QLoRA local baseline)` | 10 | 95.0% | 95.0% | 90.0% | \$1.60 | \$0.00 | 410.0s | 1.0s |
