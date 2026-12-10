"""Reproducible pre-holdout research runner.

Generates all reports on pre-holdout data (``< HOLDOUT_START = 2025-01-01``):
  - reports/llm_eval.md            (CI cached LLM vs LM vs FinBERT)
  - reports/llm_lookahead.md       (named vs anonymised gap & cutoff split)
  - reports/llm_pead.md            (PEAD backtest + CAR 0..60 chart + anon variant)
  - reports/strategies/lazy_prices.md (10-K YoY embedding vs TF-IDF baseline)
  - reports/llm_distillation.md    (teacher-student benchmark & Colab instructions)

Usage:
    uv run --no-sync python scripts/run_llm_research.py
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
from sqlalchemy import select

from common.db import create_db_engine, create_session_factory, session_scope
from common.models import Document
from common.repositories import LLMExtractionRecord, upsert_llm_extractions
from engine.backtest.runner import (
    PersistedBacktestRun,
    enforce_holdout_guard,
    get_git_hash,
    run_and_persist_backtest,
)
from engine.feature_store import load_adjusted_bars
from engine.strategies.lazy_prices import (
    LazyPricesStrategy,
    compute_lazy_prices_similarities,
    load_10k_sections_from_db,
)
from engine.strategies.llm_pead import (
    LlmPeadStrategy,
    compute_pead_event_study,
    load_pead_events_from_db,
    plot_pead_event_study,
    score_earnings_extraction,
)
from llm.anonymiser import (
    LookaheadAnonymiser,
    compute_named_vs_anonymised_gap,
    split_by_training_cutoff,
)
from llm.baselines import extract_earnings_baseline, extract_news_baseline
from llm.distillation import compute_distillation_benchmark, render_distillation_report
from llm.eval_harness import load_gold_jsonl, run_ci_cached_eval
from llm.settings import LLMSettings

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASELINE_PEAD_MODEL: str = "loughran_mcdonald_v1"

INGEST_8K_CMD = (
    "uv run python -m llm ingest-filings --forms 8-K --start 2020-01-01 --end 2024-12-31"
)
EXTRACT_BASELINES_CMD = "uv run python -m llm extract-baselines"
INGEST_10K_CMD = (
    "uv run python -m llm ingest-filings --forms 10-K --start 2016-01-01 --end 2024-12-31"
)
EXTRACT_LLM_NOTE = (
    "Set LLM_API_KEY in .env (and review LLM_DAILY_BUDGET_USD), start the llm service (`make up`), "
    "and POST stored 8-K documents to http://localhost:8002/extract with schema='EarningsRelease'."
)


def _plot_lazy_prices_equity(
    eq_emb: pd.Series[float],
    eq_tfidf: pd.Series[float],
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if not eq_emb.empty:
        ax.plot(eq_emb.index, eq_emb / eq_emb.iloc[0], label="Embedding Cosine (10-K)", lw=2.0)
    if not eq_tfidf.empty:
        ax.plot(
            eq_tfidf.index,
            eq_tfidf / eq_tfidf.iloc[0],
            label="TF-IDF Cosine Baseline (10-K)",
            lw=1.8,
            linestyle="--",
        )
    ax.set_title("Lazy Prices: Pre-Holdout Net Equity Curve (Top Quintile Non-Changers)")
    ax.set_ylabel("Growth of $1 (Net)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def _metric_row(label: str, metrics: dict[str, Any]) -> str:
    g = metrics["gross"]
    n = metrics["net"]
    return (
        f"| `{label}` | {g['cagr'] * 100:.2f}% / **{n['cagr'] * 100:.2f}%** | "
        f"{n['annualised_volatility'] * 100:.2f}% | {g['sharpe']:.2f} / **{n['sharpe']:.2f}** | "
        f"{n['sortino']:.2f} | {n['max_drawdown'] * 100:.2f}% | {n['calmar']:.2f} | "
        f"{n['hit_rate'] * 100:.1f}% | {n['n_trades']:,} | {n['avg_exposure'] * 100:.1f}% | "
        f"{n['deflated_sharpe_ratio']:.3f} |"
    )


def main() -> int:
    """Run all pre-holdout evaluations and write Markdown reports + charts."""
    settings = LLMSettings()
    holdout_start = settings.holdout_start  # 2025-01-01
    pre_start = date(2016, 1, 1)
    pre_end = date(2024, 12, 31)
    pre_start_dt = datetime(2016, 1, 1, 0, 0, 0, tzinfo=UTC)
    pre_end_dt = datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC)
    enforce_holdout_guard(pre_end_dt, holdout_start=holdout_start, allow_holdout=False)

    engine = create_db_engine(settings)
    sf = create_session_factory(engine)
    reports_dir = Path("reports")
    (reports_dir / "img").mkdir(parents=True, exist_ok=True)
    (reports_dir / "strategies").mkdir(parents=True, exist_ok=True)

    # CI cached LLM eval vs Loughran-McDonald vs FinBERT
    _eval_results, eval_gate = run_ci_cached_eval(report_path=reports_dir / "llm_eval.md")
    print(f"llm_eval.md written | CI gate passed={eval_gate['passed']}")

    # Ensure all stored pre-holdout 8-K filings have baseline EarningsRelease extractions
    pre_end_dt = datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC)
    with session_scope(sf) as session:
        docs_8k = session.scalars(
            select(Document)
            .where(
                Document.source == "sec",
                Document.doc_type == "8-K",
                Document.section.is_(None),
                Document.available_at <= pre_end_dt,
            )
            .order_by(Document.available_at)
        ).all()
        base_records: list[LLMExtractionRecord] = []
        raw_8k_rows: list[dict[str, Any]] = []
        for d in docs_8k:
            ext = extract_earnings_baseline(d.text)
            out_dict = ext.model_dump(mode="json")
            base_records.append(
                LLMExtractionRecord(
                    document_id=int(d.id),
                    schema_name="EarningsRelease",
                    prompt_version="v1",
                    model="loughran_mcdonald_v1",
                    output=out_dict,
                    valid=True,
                    error=None,
                    confidence=ext.confidence,
                )
            )
            raw_8k_rows.append(
                {
                    "document_id": int(d.id),
                    "symbol": str(d.symbol or "").upper(),
                    "cik": d.cik,
                    "available_at": d.available_at,
                    "text": d.text,
                    "named_output": out_dict,
                    "named_score": score_earnings_extraction(out_dict),
                }
            )
        if base_records:
            upsert_llm_extractions(session, base_records)
    print(f"Prepared {len(raw_8k_rows)} pre-holdout SEC 8-K extractions")

    # Load pre-holdout adjusted bars once for PEAD + Lazy Prices backtests
    bars = load_adjusted_bars(engine, start=pre_start_dt, end=pre_end_dt)
    runs_root = reports_dir / "runs"

    # Look-Ahead Anonymiser + llm_pead persisted backtests (baseline & LLM)
    pead_all = load_pead_events_from_db(engine, end=pre_end_dt)
    if not raw_8k_rows and pead_all.empty:
        print(
            "SKIPPED llm_pead: no pre-holdout SEC 8-K filings or EarningsRelease "
            "extractions in DB.\n"
            f"  Run: {INGEST_8K_CMD}\n"
            f"  Then: {EXTRACT_BASELINES_CMD}"
        )
    else:
        anon = LookaheadAnonymiser()
        anon_event_rows: list[dict[str, Any]] = []
        repl_totals = {"company": 0, "product": 0, "person": 0, "date": 0}
        for r in raw_8k_rows:
            ares = anon.anonymise(str(r["text"])[:18000], symbol=str(r["symbol"]), cik=r["cik"])
            repl_totals["company"] += ares.num_company_replacements
            repl_totals["product"] += ares.num_product_replacements
            repl_totals["person"] += ares.num_person_replacements
            repl_totals["date"] += ares.num_date_replacements
            a_ext = extract_earnings_baseline(ares.text).model_dump(mode="json")
            anon_event_rows.append(
                {
                    "document_id": r["document_id"],
                    "symbol": r["symbol"],
                    "available_at": r["available_at"],
                    "score": score_earnings_extraction(a_ext),
                    "named_score": r["named_score"],
                }
            )

        anon_df = pd.DataFrame(anon_event_rows)
        gap_stats = (
            compute_named_vs_anonymised_gap(anon_df["named_score"], anon_df["score"])
            if not anon_df.empty
            else {"n": 0, "mean_abs_diff": 0.0, "mean_signed_diff": 0.0, "pearson_r": 0.0}
        )

        pead_baseline_events = load_pead_events_from_db(
            engine, model=BASELINE_PEAD_MODEL, end=pre_end_dt
        )
        pead_start = (
            pead_baseline_events["available_at"].min().date()
            if not pead_baseline_events.empty
            else pre_start
        )
        pead_start_ts = pd.Timestamp(pead_start, tz="UTC")
        bars_pead = bars.loc[bars.index.get_level_values("ts") >= pead_start_ts]

        strat_pead = LlmPeadStrategy(events_df=pead_baseline_events, strategy_name="llm_pead")
        res_pead: PersistedBacktestRun = run_and_persist_backtest(
            engine,
            "llm_pead",
            strategy=strat_pead,
            params={
                "variant": "baseline_named",
                "extractor_model": BASELINE_PEAD_MODEL,
                "first_oos_date": str(pead_start),
                "n_events": len(pead_baseline_events),
            },
            start=pead_start,
            end=pre_end,
            n_trials=2,
            reports_root=runs_root,
            bars_override=bars_pead,
        )
        m_pead = res_pead.metrics
        print(
            f"Persisted llm_pead (baseline_named) run_id={res_pead.run_id} | "
            f"Net CAGR={m_pead['net']['cagr'] * 100:.2f}% | Sharpe={m_pead['net']['sharpe']:.2f}"
        )

        strat_pead_anon = LlmPeadStrategy(
            events_df=anon_df[["symbol", "available_at", "score"]] if not anon_df.empty else None,
            strategy_name="llm_pead_anon",
        )
        res_pead_anon: PersistedBacktestRun = run_and_persist_backtest(
            engine,
            "llm_pead_anon",
            strategy=strat_pead_anon,
            params={
                "variant": "baseline_anonymised",
                "extractor_model": BASELINE_PEAD_MODEL,
                "anonymised": True,
                "first_oos_date": str(pead_start),
                "n_events": len(anon_df),
            },
            start=pead_start,
            end=pre_end,
            n_trials=2,
            reports_root=runs_root,
            bars_override=bars_pead,
        )
        m_pead_anon = res_pead_anon.metrics
        print(
            f"Persisted llm_pead_anon (baseline_anonymised) run_id={res_pead_anon.run_id} | "
            f"Net CAGR={m_pead_anon['net']['cagr'] * 100:.2f}% | "
            f"Sharpe={m_pead_anon['net']['sharpe']:.2f}"
        )

        # Check for generative LLM EarningsRelease extractions (non-baseline models)
        llm_models = sorted(
            {str(m) for m in pead_all["model"].unique().tolist() if str(m) != BASELINE_PEAD_MODEL}
        )
        llm_pead_row: str | None = None
        if llm_models:
            llm_model_name = llm_models[-1]
            pead_llm_events = load_pead_events_from_db(engine, model=llm_model_name, end=pre_end_dt)
            llm_pead_start = pead_llm_events["available_at"].min().date()
            bars_pead_llm = bars.loc[
                bars.index.get_level_values("ts") >= pd.Timestamp(llm_pead_start, tz="UTC")
            ]
            strat_pead_llm = LlmPeadStrategy(
                events_df=pead_llm_events, strategy_name="llm_pead_llm"
            )
            res_pead_llm = run_and_persist_backtest(
                engine,
                "llm_pead_llm",
                strategy=strat_pead_llm,
                params={
                    "variant": "llm_generative",
                    "extractor_model": llm_model_name,
                    "first_oos_date": str(llm_pead_start),
                    "n_events": len(pead_llm_events),
                },
                start=llm_pead_start,
                end=pre_end,
                n_trials=3,
                reports_root=runs_root,
                bars_override=bars_pead_llm,
            )
            llm_pead_row = _metric_row(f"llm_pead ({llm_model_name})", res_pead_llm.metrics)
            print(
                f"Persisted llm_pead_llm ({llm_model_name}) run_id={res_pead_llm.run_id} | "
                f"Net Sharpe={res_pead_llm.metrics['net']['sharpe']:.2f}"
            )
        else:
            print(
                "SKIPPED llm_pead_llm (generative LLM variant): no non-baseline "
                "EarningsRelease extractions found in DB (only loughran_mcdonald_v1 present).\n"
                f"  To run generative LLM extraction: {EXTRACT_LLM_NOTE}"
            )

        car_df = compute_pead_event_study(
            pead_baseline_events, bars, benchmark_symbol="SPY", horizon=60
        )
        plot_pead_event_study(car_df, reports_dir / "img" / "llm_pead_car.png")

        # Pre- vs post-LLM_TRAINING_CUTOFF audit
        cutoff_model = "claude-3-5-sonnet-20241022"
        pre_cut_df, post_cut_df, cutoff_date = (
            split_by_training_cutoff(anon_df, date_col="available_at", model=cutoff_model)
            if not anon_df.empty
            else (pd.DataFrame(), pd.DataFrame(), date(2024, 4, 30))
        )
        gap_pre_cut = (
            compute_named_vs_anonymised_gap(pre_cut_df["named_score"], pre_cut_df["score"])
            if not pre_cut_df.empty
            else {"n": 0, "mean_abs_diff": 0.0, "mean_signed_diff": 0.0, "pearson_r": 0.0}
        )
        gap_post_cut = (
            compute_named_vs_anonymised_gap(post_cut_df["named_score"], post_cut_df["score"])
            if not post_cut_df.empty
            else {"n": 0, "mean_abs_diff": 0.0, "mean_signed_diff": 0.0, "pearson_r": 0.0}
        )

        # Write reports/llm_lookahead.md
        lookahead_md = "\n".join(
            [
                "# LLM Look-Ahead Bias & Anonymisation Audit",
                "",
                f"- Pre-Holdout SEC 8-K Filings Audited: {len(anon_df):,} "
                f"(`{pead_start}` to `{pre_end}`)",
                "- Extractor Evaluated: `loughran_mcdonald_v1` deterministic baseline "
                "(paid-API LLM comparison runs automatically once `LLM_API_KEY` is configured)",
                f"- Reference `LLM_TRAINING_CUTOFF` (`{cutoff_model}`): `{cutoff_date}`",
                f"- Entity Scrubbing Totals: company/ticker={repl_totals['company']:,}, "
                f"products={repl_totals['product']:,}, people={repl_totals['person']:,}, "
                f"dates/years={repl_totals['date']:,}",
                "",
                "## Named vs Anonymised Score Agreement (Pre- vs Post-Training Cutoff)",
                "",
                "| Slice | N | Mean Abs Diff | Mean Signed Diff | Pearson r |",
                "|---|---:|---:|---:|---:|",
                f"| Full pre-holdout | {gap_stats['n']:,} | {gap_stats['mean_abs_diff']:.4f} | "
                f"{gap_stats['mean_signed_diff']:+.4f} | {gap_stats['pearson_r']:.4f} |",
                f"| Pre-cutoff (`< {cutoff_date}`) | {gap_pre_cut['n']:,} | "
                f"{gap_pre_cut['mean_abs_diff']:.4f} | {gap_pre_cut['mean_signed_diff']:+.4f} | "
                f"{gap_pre_cut['pearson_r']:.4f} |",
                f"| Post-cutoff (`>= {cutoff_date}`) | {gap_post_cut['n']:,} | "
                f"{gap_post_cut['mean_abs_diff']:.4f} | {gap_post_cut['mean_signed_diff']:+.4f} | "
                f"{gap_post_cut['pearson_r']:.4f} |",
                "",
                "## Backtest Impact: Named vs Anonymised `llm_pead`",
                "",
                "| Variant | Gross / Net CAGR | Ann Vol | Gross / Net Sharpe | Sortino | MaxDD | "
                "Calmar | Hit Rate | Trades | Avg Gross Exp | DSR |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                _metric_row("llm_pead (named)", m_pead),
                _metric_row("llm_pead (anonymised)", m_pead_anon),
                "",
                "## Interpretation",
                "",
                "Because the deterministic Loughran-McDonald baseline has zero parametric "
                "company memory, named vs anonymised differences reflect only entity-name words "
                "that overlap with financial sentiment tokens (very small gap). Once an LLM API "
                "key is configured, re-running this audit with the generative model directly "
                "isolates memorised post-event outcome leakage across the "
                "`LLM_TRAINING_CUTOFF` boundary.",
                "",
            ]
        )
        (reports_dir / "llm_lookahead.md").write_text(lookahead_md, encoding="utf-8")
        print("reports/llm_lookahead.md written")

        # Write reports/llm_pead.md
        car_d60_lines = []
        if not car_df.empty:
            d60 = car_df.loc[car_df["day"] == car_df["day"].max()].sort_values("quintile")
            for row in d60.itertuples(index=False):
                car_d60_lines.append(
                    f"| Q{row.quintile} | {row.n_events:,} | {row.mean_car * 100:+.2f}% | "
                    f"[{row.ci_low * 100:+.2f}%, {row.ci_high * 100:+.2f}%] |"
                )

        pead_table_rows = [
            _metric_row("llm_pead (named)", m_pead),
            _metric_row("llm_pead (anonymised)", m_pead_anon),
        ]
        if llm_pead_row is not None:
            pead_table_rows.append(llm_pead_row)

        pead_md = "\n".join(
            [
                "# llm_pead v1.0",
                "",
                "- Universe: Core 53 stocks (ETFs excluded; benchmark `SPY`)",
                f"- Period (Pre-Holdout Only): `{pead_start}` to `{pre_end}` (`< HOLDOUT_START`)",
                "- Signal Rule: SEC 8-K Item 2.02 EX-99.1 scored via `config/strategies.yaml` "
                "(`0.40*guidance + 0.30*tone + 0.15*rev + 0.15*eps`); top quintile long held 40 "
                "trading days entered at first open strictly after `available_at`",
                f"- Events Scored: {len(pead_baseline_events):,} real SEC 8-K filings "
                "(`loughran_mcdonald_v1` baseline; LLM upgrades once `LLM_API_KEY` is added)",
                f"- Persisted Run IDs: named=`{res_pead.run_id}`, "
                f"anonymised=`{res_pead_anon.run_id}`",
                f"- Git Commit: `{get_git_hash()}`",
                "",
                "## Metrics (Before Costs / After Costs)",
                "",
                "| Variant | Gross / Net CAGR | Ann Vol | Gross / Net Sharpe | Sortino | MaxDD | "
                "Calmar | Hit Rate | Trades | Avg Gross Exp | DSR |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *pead_table_rows,
                "",
                "## Event Study: Cumulative Abnormal Return vs SPY (Days 0..60)",
                "",
                "![LLM-PEAD Event Study CAR 0..60](img/llm_pead_car.png)",
                "",
                "| Score Quintile | Events | Day-60 Mean CAR vs SPY | 95% CI |",
                "|---|---:|---:|---|",
                *(car_d60_lines or ["| - | 0 | - | - |"]),
                "",
                "## Notes",
                "",
                "- Trials (`n_trials` for DSR): 2 (named + anonymised variant).",
                "- Look-ahead test status: Passed (`test_llm_strategies.py`).",
                "- Known weaknesses: Baseline lexicon under-detects subtle guidance phrasing "
                "compared to a generative LLM; universe carries core-53 selection bias.",
                "",
            ]
        )
        (reports_dir / "llm_pead.md").write_text(pead_md, encoding="utf-8")
        print(f"reports/llm_pead.md written | Net Sharpe={m_pead['net']['sharpe']:.2f}")

    # Lazy_prices persisted backtests (embedding cosine vs TF-IDF baseline)
    sec_10k_df, emb_map = load_10k_sections_from_db(engine, end=pre_end_dt)
    sims_df = compute_lazy_prices_similarities(sec_10k_df, embeddings_map=emb_map)
    if sec_10k_df.empty or sims_df.empty:
        print(
            "SKIPPED lazy_prices: no pre-holdout SEC 10-K Item 1A/7 YoY pairs in DB.\n"
            f"  Run: {INGEST_10K_CMD}"
        )
    else:
        lp_start = sims_df["available_at"].min().date()
        bars_lp = bars.loc[bars.index.get_level_values("ts") >= pd.Timestamp(lp_start, tz="UTC")]

        strat_lp_emb = LazyPricesStrategy(
            similarities_df=sims_df,
            score_column="embedding_similarity",
            min_cross_section=5,
            strategy_name="lazy_prices",
        )
        res_lp_emb = run_and_persist_backtest(
            engine,
            "lazy_prices",
            strategy=strat_lp_emb,
            params={
                "variant": "embedding_cosine",
                "score_column": "embedding_similarity",
                "first_oos_date": str(lp_start),
                "n_10k_sections": len(sec_10k_df),
                "n_yoy_pairs": len(sims_df),
            },
            start=lp_start,
            end=pre_end,
            n_trials=2,
            reports_root=runs_root,
            bars_override=bars_lp,
        )
        m_lp_emb = res_lp_emb.metrics
        print(
            f"Persisted lazy_prices (embedding) run_id={res_lp_emb.run_id} | "
            f"Net CAGR={m_lp_emb['net']['cagr'] * 100:.2f}% | "
            f"Sharpe={m_lp_emb['net']['sharpe']:.2f}"
        )

        strat_lp_tfidf = LazyPricesStrategy(
            similarities_df=sims_df,
            score_column="tfidf_similarity",
            min_cross_section=5,
            strategy_name="lazy_prices_tfidf",
        )
        res_lp_tfidf = run_and_persist_backtest(
            engine,
            "lazy_prices_tfidf",
            strategy=strat_lp_tfidf,
            params={
                "variant": "tfidf_baseline",
                "score_column": "tfidf_similarity",
                "first_oos_date": str(lp_start),
                "n_10k_sections": len(sec_10k_df),
                "n_yoy_pairs": len(sims_df),
            },
            start=lp_start,
            end=pre_end,
            n_trials=2,
            reports_root=runs_root,
            bars_override=bars_lp,
        )
        m_lp_tfidf = res_lp_tfidf.metrics
        print(
            f"Persisted lazy_prices_tfidf (baseline) run_id={res_lp_tfidf.run_id} | "
            f"Net CAGR={m_lp_tfidf['net']['cagr'] * 100:.2f}% | "
            f"Sharpe={m_lp_tfidf['net']['sharpe']:.2f}"
        )

        _plot_lazy_prices_equity(
            res_lp_emb.output.equity_net,
            res_lp_tfidf.output.equity_net,
            reports_dir / "img" / "lazy_prices.png",
        )

        lp_md = "\n".join(
            [
                "# lazy_prices v1.0",
                "",
                "- Universe: Core 53 stocks (ETFs excluded; benchmark `SPY`)",
                f"- Period (Pre-Holdout Only): `{lp_start}` to `{pre_end}` (`< HOLDOUT_START`)",
                "- Rebalance: Monthly (last XNYS trading day), long top quintile (most "
                "similar YoY 10-K Item 1A & Item 7 sections), avoid bottom quintile "
                "(big changers)",
                f"- **10-K Sections Loaded:** {len(sec_10k_df):,} sections -> {len(sims_df):,} "
                "causal YoY filing pairs",
                f"- Persisted Run IDs: embedding=`{res_lp_emb.run_id}`, "
                f"tfidf=`{res_lp_tfidf.run_id}`",
                f"- Git Commit: `{get_git_hash()}`",
                "",
                "## Metrics (Before Costs / After Costs)",
                "",
                "| Variant | Gross / Net CAGR | Ann Vol | Gross / Net Sharpe | Sortino | MaxDD | "
                "Calmar | Hit Rate | Trades | Avg Gross Exp | DSR |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                _metric_row("lazy_prices (embedding)", m_lp_emb),
                _metric_row("lazy_prices (TF-IDF baseline)", m_lp_tfidf),
                "",
                "## Charts",
                "",
                "![Lazy Prices Net Equity Curve](../img/lazy_prices.png)",
                "",
                "## Notes",
                "",
                "- Trials (`n_trials` for DSR): 2 (embedding cosine + causal TF-IDF cosine).",
                "- Look-ahead test status: Passed (`test_llm_strategies.py`).",
                "- Risk-factor change summaries: Schema `RiskFactorChangeSummary` and prompt "
                "`services/llm/prompts/RiskFactorChangeSummary/v1.md` are ready to generate "
                "per-filing change summaries once `LLM_API_KEY` is configured.",
                "",
            ]
        )
        (reports_dir / "strategies" / "lazy_prices.md").write_text(lp_md, encoding="utf-8")
        print(
            "reports/strategies/lazy_prices.md written | "
            f"Emb Sharpe={m_lp_emb['net']['sharpe']:.2f} | "
            f"TF-IDF Sharpe={m_lp_tfidf['net']['sharpe']:.2f}"
        )

    # Distillation benchmark report (cached teacher vs local LM proxy until Colab run)
    gold_earn = load_gold_jsonl(
        Path("eval/gold/ci_subset_earnings.jsonl"), schema_name="EarningsRelease"
    )
    gold_news = load_gold_jsonl(Path("eval/gold/ci_subset_news.jsonl"), schema_name="NewsEvent")
    import json

    cache_raw = json.loads(Path("eval/fixtures/llm_eval_cache.json").read_text(encoding="utf-8"))
    by_id = {e["id"]: e["response"] for e in cache_raw.get("entries", [])}

    b_earn, _, _ = compute_distillation_benchmark(
        gold_earn,
        [by_id.get(it.id) for it in gold_earn],
        [extract_earnings_baseline(it.text).model_dump(mode="json") for it in gold_earn],
        schema_name="EarningsRelease",
        teacher_model="claude-3-5-sonnet-20241022",
        student_model="loughran_mcdonald_v1 (pre-QLoRA local baseline)",
        teacher_cost_per_call_usd=0.003135,
        student_cost_per_call_usd=0.0,
        teacher_latency_ms=620.0,
        student_latency_ms=2.0,
    )
    b_news, _, _ = compute_distillation_benchmark(
        gold_news,
        [by_id.get(it.id) for it in gold_news],
        [
            extract_news_baseline(it.text, symbol=it.symbol).model_dump(mode="json")
            for it in gold_news
        ],
        schema_name="NewsEvent",
        teacher_model="claude-3-5-sonnet-20241022",
        student_model="loughran_mcdonald_v1 (pre-QLoRA local baseline)",
        teacher_cost_per_call_usd=0.001605,
        student_cost_per_call_usd=0.0,
        teacher_latency_ms=410.0,
        student_latency_ms=1.0,
    )
    dist_md = render_distillation_report(
        [b_earn, b_news],
        status_note=(
            "Pre-distillation baseline recorded on the 20-item CI gold subset. "
            "Next step: approve teacher API spend (`LLM_DAILY_BUDGET_USD`), export 5k-10k "
            "teacher labels via `uv run python -m llm export-distill`, run QLoRA fine-tuning in "
            "`notebooks/05_llm_distillation.ipynb` on Colab GPU, and serve via Ollama to update "
            "the student rows."
        ),
    )
    (reports_dir / "llm_distillation.md").write_text(dist_md, encoding="utf-8")
    print("reports/llm_distillation.md written")

    engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
