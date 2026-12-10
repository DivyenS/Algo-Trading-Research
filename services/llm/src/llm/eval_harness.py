"""LLM extraction evaluation harness & CI 20-item cached regression gate.

Computes per-field accuracy, macro F1 for categorical fields, MAE for tone/sentiment,
schema-valid rate, cost, and latency, alongside Loughran-McDonald and FinBERT baselines.
Writes ``reports/llm_eval.md`` and checks regression against ``eval/baseline_scores.json``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from common.logging import get_logger
from llm.anonymiser import LookaheadAnonymiser, compute_named_vs_anonymised_gap
from llm.baselines import (
    FinBertScorer,
    extract_earnings_baseline,
    extract_news_baseline,
    loughran_mcdonald_sentiment,
)
from llm.client import CachedCallEntry, InMemoryLLMCache, LLMClient, compute_cache_key
from llm.extractor import DocumentExtractor
from llm.schemas import EarningsRelease, NewsEvent
from llm.settings import LLMSettings

logger = get_logger("llm.eval_harness")


@dataclass(frozen=True)
class GoldItem:
    """Single gold-labelled evaluation item loaded from JSONL."""

    id: str
    schema_name: str
    symbol: str
    sector: str
    available_at: str
    text: str
    gold: dict[str, Any]

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EvalMetrics:
    """Aggregated evaluation metrics for one schema + model/baseline."""

    schema_name: str
    model_name: str
    n_items: int
    schema_valid_rate: float
    field_accuracy: dict[str, float]
    field_macro_f1: dict[str, float]
    tone_mae: float
    overall_accuracy: float
    total_cost_usd: float
    mean_latency_ms: float


def load_gold_jsonl(path: Path, *, schema_name: str) -> list[GoldItem]:
    """Read gold evaluation records from a JSONL file."""
    if not path.is_file():
        return []
    items: list[GoldItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        raw = json.loads(cleaned)
        items.append(
            GoldItem(
                id=str(raw["id"]),
                schema_name=str(raw.get("schema_name") or schema_name),
                symbol=str(raw.get("symbol") or "UNKNOWN").upper(),
                sector=str(raw.get("sector") or "Unknown"),
                available_at=str(raw.get("available_at") or ""),
                text=str(raw["text"]),
                gold=dict(raw["gold"]),
            )
        )
    return items


def populate_cache_from_fixture(
    cache: InMemoryLLMCache,
    fixture_path: Path,
    *,
    model: str,
    prompt_version: str = "v1",
) -> int:
    """Seed an ``InMemoryLLMCache`` with recorded JSON responses for zero-network CI eval."""
    if not fixture_path.is_file():
        return 0
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    loaded = 0
    for entry in raw.get("entries", []):
        doc_hash = str(entry["text_hash"])
        schema_name = str(entry["schema_name"])
        response_obj = dict(entry["response"])
        cache_key = compute_cache_key(
            document_hash=doc_hash,
            prompt_version=prompt_version,
            model=model,
            schema_name=schema_name,
        )
        cache.put(
            CachedCallEntry(
                cache_key=cache_key,
                model=model,
                prompt_version=prompt_version,
                input_tokens=int(entry.get("input_tokens", 350)),
                output_tokens=int(entry.get("output_tokens", 140)),
                cost_usd=float(entry.get("cost_usd", 0.0002)),
                latency_ms=int(entry.get("latency_ms", 420)),
                response={"content": json.dumps(response_obj), "parsed": response_obj},
            )
        )
        loaded += 1
    return loaded


def _evaluate_predictions(
    items: Sequence[GoldItem],
    predictions: Sequence[dict[str, Any] | None],
    *,
    schema_name: str,
    model_name: str,
    costs: Sequence[float],
    latencies: Sequence[int],
) -> EvalMetrics:
    n = len(items)
    if n == 0:
        return EvalMetrics(
            schema_name=schema_name,
            model_name=model_name,
            n_items=0,
            schema_valid_rate=0.0,
            field_accuracy={},
            field_macro_f1={},
            tone_mae=0.0,
            overall_accuracy=0.0,
            total_cost_usd=0.0,
            mean_latency_ms=0.0,
        )

    cat_fields = (
        ["guidance_direction", "revenue_vs_prior_guidance", "eps_vs_prior_guidance"]
        if schema_name == "EarningsRelease"
        else ["event_type", "is_new_information"]
    )
    score_field = "tone" if schema_name == "EarningsRelease" else "sentiment"

    valid_count = sum(1 for p in predictions if p is not None)
    field_acc: dict[str, float] = {}
    field_f1: dict[str, float] = {}

    for field in cat_fields:
        y_true = [str(it.gold.get(field)) for it in items]
        y_pred = [str(p.get(field)) if p is not None else "__INVALID__" for p in predictions]
        acc = float(np.mean([yt == yp for yt, yp in zip(y_true, y_pred, strict=True)]))
        labels = sorted(set(y_true))
        mf1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
        field_acc[field] = round(acc, 4)
        field_f1[field] = round(mf1, 4)

    abs_errs: list[float] = []
    for it, pred in zip(items, predictions, strict=True):
        gold_val = float(it.gold.get(score_field, 0.0))
        pred_val = float(pred.get(score_field, 0.0)) if pred is not None else 0.0
        abs_errs.append(abs(gold_val - pred_val))
    tone_mae = round(float(np.mean(abs_errs)), 4) if abs_errs else 0.0
    overall = round(float(np.mean(list(field_acc.values()))), 4) if field_acc else 0.0

    return EvalMetrics(
        schema_name=schema_name,
        model_name=model_name,
        n_items=n,
        schema_valid_rate=round(valid_count / n, 4),
        field_accuracy=field_acc,
        field_macro_f1=field_f1,
        tone_mae=tone_mae,
        overall_accuracy=overall,
        total_cost_usd=round(float(sum(costs)), 6),
        mean_latency_ms=round(float(np.mean(latencies)), 1) if latencies else 0.0,
    )


def evaluate_gold_set(
    earnings_items: Sequence[GoldItem],
    news_items: Sequence[GoldItem],
    *,
    extractor: DocumentExtractor | None = None,
    finbert: FinBertScorer | None = None,
    prompt_version: str = "v1",
) -> dict[str, dict[str, EvalMetrics]]:
    """Evaluate LLM (if ``extractor`` given) + Loughran-McDonald + FinBERT on gold sets."""
    fb = finbert or FinBertScorer()
    results: dict[str, dict[str, EvalMetrics]] = {"EarningsRelease": {}, "NewsEvent": {}}

    for schema_name, items in (("EarningsRelease", earnings_items), ("NewsEvent", news_items)):
        if not items:
            continue

        # LLM predictions (via cached/live DocumentExtractor)
        if extractor is not None:
            llm_preds: list[dict[str, Any] | None] = []
            costs: list[float] = []
            latencies: list[int] = []
            for it in items:
                out = extractor.extract_text(
                    it.text,
                    schema_name=schema_name,
                    prompt_version=prompt_version,
                    document_hash=it.text_hash,
                    metadata={
                        "symbol": it.symbol,
                        "doc_type": "8-K" if schema_name == "EarningsRelease" else "news",
                        "available_at": it.available_at,
                    },
                )
                llm_preds.append(out.output if out.valid else None)
                costs.append(out.cost_usd)
                latencies.append(out.latency_ms)
            results[schema_name]["llm"] = _evaluate_predictions(
                items,
                llm_preds,
                schema_name=schema_name,
                model_name=extractor.client.model,
                costs=costs,
                latencies=latencies,
            )

        # Loughran-McDonald baseline
        lm_preds: list[dict[str, Any] | None] = []
        for it in items:
            if schema_name == "EarningsRelease":
                lm_preds.append(extract_earnings_baseline(it.text).model_dump(mode="json"))
            else:
                lm_preds.append(
                    extract_news_baseline(it.text, symbol=it.symbol).model_dump(mode="json")
                )
        results[schema_name]["loughran_mcdonald"] = _evaluate_predictions(
            items,
            lm_preds,
            schema_name=schema_name,
            model_name="loughran_mcdonald_v1",
            costs=[0.0] * len(items),
            latencies=[1] * len(items),
        )

        # FinBERT baseline (combines FinBERT polarity with deterministic event fields)
        fb_preds: list[dict[str, Any] | None] = []
        for it in items:
            fb_score = fb.score(it.text).score
            if schema_name == "EarningsRelease":
                base = extract_earnings_baseline(it.text).model_dump(mode="json")
                base["tone"] = fb_score
                fb_preds.append(EarningsRelease.model_validate(base).model_dump(mode="json"))
            else:
                base = extract_news_baseline(it.text, symbol=it.symbol).model_dump(mode="json")
                base["sentiment"] = fb_score
                fb_preds.append(NewsEvent.model_validate(base).model_dump(mode="json"))
        results[schema_name]["finbert"] = _evaluate_predictions(
            items,
            fb_preds,
            schema_name=schema_name,
            model_name=fb.backend_name,
            costs=[0.0] * len(items),
            latencies=[8] * len(items),
        )

    return results


def render_eval_markdown(
    results: dict[str, dict[str, EvalMetrics]],
    *,
    dataset_label: str,
    baseline_check: dict[str, Any] | None = None,
) -> str:
    """Format evaluation results as a Markdown report (``reports/llm_eval.md``)."""
    lines = [
        "# LLM Extraction Evaluation Report",
        "",
        f"- Dataset: `{dataset_label}`",
        "- Baselines Included: Loughran-McDonald (`loughran_mcdonald_v1`) and FinBERT",
        "- CI Regression Gate: Fail if LLM gold-subset accuracy drops "
        "> 5.0 points below `eval/baseline_scores.json`",
        "",
    ]

    for schema_name in ("EarningsRelease", "NewsEvent"):
        block = results.get(schema_name) or {}
        if not block:
            continue
        lines.append(f"## {schema_name}")
        lines.append("")
        lines.append(
            "| Method | Model | N | Valid Rate | Overall Acc | Tone/Sent MAE | "
            "Cost (USD) | Mean Latency (ms) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for label, m in block.items():
            lines.append(
                f"| `{label}` | `{m.model_name}` | {m.n_items} | {m.schema_valid_rate:.1%} "
                f"| {m.overall_accuracy:.1%} | {m.tone_mae:.4f} | \\${m.total_cost_usd:.4f} "
                f"| {m.mean_latency_ms:.1f} |"
            )
        lines.append("")
        lines.append("### Per-Field Accuracy & Macro F1")
        lines.append("")
        lines.append("| Method | Field | Accuracy | Macro F1 |")
        lines.append("|---|---|---:|---:|")
        for label, m in block.items():
            for fld, acc in m.field_accuracy.items():
                mf1 = m.field_macro_f1.get(fld, 0.0)
                lines.append(f"| `{label}` | `{fld}` | {acc:.1%} | {mf1:.4f} |")
        lines.append("")

    if baseline_check is not None:
        lines.append("## CI Baseline Regression Check")
        lines.append("")
        lines.append(f"- Passed: `{baseline_check['passed']}`")
        for detail in baseline_check.get("details", []):
            lines.append(f"- {detail}")
        lines.append("")

    return "\n".join(lines)


def check_baseline_regression(
    results: dict[str, dict[str, EvalMetrics]],
    baseline_path: Path,
    *,
    max_drop: float = 0.05,
) -> dict[str, Any]:
    """Verify LLM accuracy does not drop more than ``max_drop`` (5 points) below baseline."""
    if not baseline_path.is_file():
        return {"passed": True, "details": ["No baseline_scores.json present; skipped gate."]}
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    passed = True
    details: list[str] = []
    for schema_name, expected in baseline.get("schemas", {}).items():
        llm_metrics = (results.get(schema_name) or {}).get("llm")
        if llm_metrics is None:
            continue
        floor = float(expected["overall_accuracy"]) - max_drop
        ok = llm_metrics.overall_accuracy >= floor - 1e-9
        if not ok:
            passed = False
        details.append(
            f"`{schema_name}`: actual={llm_metrics.overall_accuracy:.1%} vs "
            f"baseline={expected['overall_accuracy']:.1%} (min allowed={floor:.1%}) -> "
            f"{'PASS' if ok else 'FAIL'}"
        )
    return {"passed": passed, "details": details}


def run_ci_cached_eval(
    *,
    gold_dir: Path = Path("eval/gold"),
    cache_fixture: Path = Path("eval/fixtures/llm_eval_cache.json"),
    baseline_path: Path = Path("eval/baseline_scores.json"),
    report_path: Path | None = Path("reports/llm_eval.md"),
) -> tuple[dict[str, dict[str, EvalMetrics]], dict[str, Any]]:
    """Run deterministic 20-item CI evaluation using cached LLM responses + baselines."""
    earnings_path = gold_dir / "earnings_releases.jsonl"
    news_path = gold_dir / "news.jsonl"
    dataset_label = "Full human-labelled gold set"
    if not earnings_path.is_file() or not news_path.is_file():
        earnings_path = gold_dir / "ci_subset_earnings.jsonl"
        news_path = gold_dir / "ci_subset_news.jsonl"
        dataset_label = "20-item CI cached gold subset (`eval/gold/ci_subset_*.jsonl`)"

    earnings = load_gold_jsonl(earnings_path, schema_name="EarningsRelease")
    news = load_gold_jsonl(news_path, schema_name="NewsEvent")

    settings = LLMSettings(
        llm_provider="anthropic",
        llm_model="claude-3-5-sonnet-20241022",
        llm_api_key="",
        llm_daily_budget_usd=5.0,
    )
    cache = InMemoryLLMCache()
    populate_cache_from_fixture(cache, cache_fixture, model=settings.llm_model, prompt_version="v1")
    client = LLMClient(settings, cache=cache)
    extractor = DocumentExtractor(client)

    results = evaluate_gold_set(earnings, news, extractor=extractor)
    gate = check_baseline_regression(results, baseline_path, max_drop=0.05)

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            render_eval_markdown(results, dataset_label=dataset_label, baseline_check=gate),
            encoding="utf-8",
        )
    return results, gate


def run_anonymiser_audit_on_gold(
    items: Sequence[GoldItem],
    *,
    model_name: str = "loughran_mcdonald_v1",
) -> dict[str, Any]:
    """Compare named vs anonymised baseline scores on a collection of gold items."""
    import pandas as pd

    anon = LookaheadAnonymiser()
    named_vals: list[float] = []
    anon_vals: list[float] = []
    total_repl = {"company": 0, "product": 0, "person": 0, "date": 0}
    for it in items:
        res_anon = anon.anonymise(it.text, symbol=it.symbol)
        total_repl["company"] += res_anon.num_company_replacements
        total_repl["product"] += res_anon.num_product_replacements
        total_repl["person"] += res_anon.num_person_replacements
        total_repl["date"] += res_anon.num_date_replacements
        named_vals.append(loughran_mcdonald_sentiment(it.text).score)
        anon_vals.append(loughran_mcdonald_sentiment(res_anon.text).score)

    gap = compute_named_vs_anonymised_gap(
        pd.Series(named_vals, dtype="float64"),
        pd.Series(anon_vals, dtype="float64"),
    )
    return {"model": model_name, "gap": gap, "replacements": total_repl}
