"""CLI entrypoint for the llm service (``python -m llm ...``)."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from sqlalchemy import select

from common.db import create_db_engine, create_session_factory, session_scope
from common.logging import bind_run_id, configure_logging
from common.models import Document
from common.repositories import LLMExtractionRecord, upsert_llm_extractions
from common.time_utils import parse_date
from llm.baselines import extract_earnings_baseline, extract_news_baseline
from llm.distillation import export_distillation_dataset
from llm.eval_harness import run_ci_cached_eval
from llm.news_ingestion import ingest_news_pipeline
from llm.sec_ingestion import ingest_universe_filings
from llm.settings import LLMSettings


def _cmd_eval(args: argparse.Namespace) -> int:
    results, gate = run_ci_cached_eval(
        gold_dir=Path(args.gold_dir),
        cache_fixture=Path(args.cache_fixture),
        baseline_path=Path(args.baseline),
        report_path=Path(args.report),
    )
    for schema, block in results.items():
        for method, m in block.items():
            print(
                f"{schema:16s} | {method:18s} | n={m.n_items:3d} | "
                f"valid={m.schema_valid_rate:.1%} | acc={m.overall_accuracy:.1%} | "
                f"mae={m.tone_mae:.4f} | cost=${m.total_cost_usd:.4f}"
            )
    print(f"Report written -> {args.report} | CI baseline gate passed={gate['passed']}")
    return 0 if gate["passed"] else 1


def _cmd_ingest_filings(args: argparse.Namespace) -> int:
    settings = LLMSettings()
    engine = create_db_engine(settings)
    syms = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    )
    forms = tuple(f.strip().upper() for f in args.forms.split(",") if f.strip())
    try:
        res = ingest_universe_filings(
            engine,
            settings,
            symbols=syms,
            start=parse_date(args.start),
            end=parse_date(args.end) if args.end else date.today(),
            form_types=forms,
            max_filings_per_type=args.max_per_type,
        )
        print(
            f"SEC ingest complete | symbols={res.symbols_processed} | filings={res.filings_seen} "
            f"| parents={res.parent_docs_upserted} | sections={res.child_sections_upserted} "
            f"| errors={res.errors}"
        )
        return 0
    finally:
        engine.dispose()


def _cmd_ingest_news(args: argparse.Namespace) -> int:
    settings = LLMSettings()
    engine = create_db_engine(settings)
    syms = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    )
    try:
        res = ingest_news_pipeline(
            engine,
            settings,
            symbols=syms,
            fetch_api=not args.parquet_only,
            persist_embeddings=not args.skip_embeddings,
        )
        print(
            f"News ingest complete | files={res.files_read} | raw={res.raw_articles_seen} "
            f"| exact_dups={res.exact_duplicates_skipped} "
            f"| near_dups={res.near_duplicates_skipped} "
            f"| docs={res.documents_upserted} | embs={res.embeddings_upserted}"
        )
        return 0
    finally:
        engine.dispose()


def _cmd_extract_baselines(args: argparse.Namespace) -> int:
    settings = LLMSettings()
    engine = create_db_engine(settings)
    sf = create_session_factory(engine)
    total = 0
    try:
        with session_scope(sf) as session:
            docs = session.scalars(
                select(Document)
                .where(Document.doc_type.in_(["8-K", "news"]), Document.section.is_(None))
                .order_by(Document.available_at)
                .limit(args.limit)
            ).all()
            records: list[LLMExtractionRecord] = []
            for d in docs:
                if d.doc_type == "8-K":
                    ext = extract_earnings_baseline(d.text)
                    records.append(
                        LLMExtractionRecord(
                            document_id=int(d.id),
                            schema_name="EarningsRelease",
                            prompt_version="v1",
                            model="loughran_mcdonald_v1",
                            output=ext.model_dump(mode="json"),
                            valid=True,
                            error=None,
                            confidence=ext.confidence,
                        )
                    )
                else:
                    ext_n = extract_news_baseline(d.text, symbol=d.symbol)
                    records.append(
                        LLMExtractionRecord(
                            document_id=int(d.id),
                            schema_name="NewsEvent",
                            prompt_version="v1",
                            model="loughran_mcdonald_v1",
                            output=ext_n.model_dump(mode="json"),
                            valid=True,
                            error=None,
                            confidence=ext_n.confidence,
                        )
                    )
            total = upsert_llm_extractions(session, records)
        print(f"Baseline extractions persisted -> {total} rows (model=loughran_mcdonald_v1)")
        return 0
    finally:
        engine.dispose()


def _cmd_export_distill(args: argparse.Namespace) -> int:
    settings = LLMSettings()
    engine = create_db_engine(settings)
    try:
        counts = export_distillation_dataset(
            engine,
            output_dir=Path(args.output_dir),
            teacher_model=args.teacher_model or None,
            max_samples=args.max_samples,
        )
        print(f"Exported distillation dataset -> {args.output_dir}: {counts}")
        return 0
    finally:
        engine.dispose()


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch LLM service CLI subcommands."""
    settings = LLMSettings()
    configure_logging("llm.cli", settings.log_level)
    bind_run_id()

    parser = argparse.ArgumentParser(prog="python -m llm", description="LLM Engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="Run gold-set evaluation and write reports/llm_eval.md")
    p_eval.add_argument("--gold-dir", default="eval/gold")
    p_eval.add_argument("--cache-fixture", default="eval/fixtures/llm_eval_cache.json")
    p_eval.add_argument("--baseline", default="eval/baseline_scores.json")
    p_eval.add_argument("--report", default="reports/llm_eval.md")
    p_eval.set_defaults(func=_cmd_eval)

    p_sec = sub.add_parser("ingest-filings", help="Ingest SEC EDGAR 8-K/10-K/10-Q filings")
    p_sec.add_argument("--symbols", default="", help="Comma-separated symbols (default all CIKs)")
    p_sec.add_argument("--start", default="2016-01-01")
    p_sec.add_argument("--end", default="")
    p_sec.add_argument("--forms", default="8-K,10-K")
    p_sec.add_argument("--max-per-type", type=int, default=None)
    p_sec.set_defaults(func=_cmd_ingest_filings)

    p_news = sub.add_parser("ingest-news", help="Ingest Parquet + incremental Alpaca news")
    p_news.add_argument("--symbols", default="")
    p_news.add_argument("--parquet-only", action="store_true")
    p_news.add_argument("--skip-embeddings", action="store_true")
    p_news.set_defaults(func=_cmd_ingest_news)

    p_base = sub.add_parser(
        "extract-baselines", help="Run zero-cost Loughran-McDonald baseline extraction on DB docs"
    )
    p_base.add_argument("--limit", type=int, default=50000)
    p_base.set_defaults(func=_cmd_extract_baselines)

    p_dist = sub.add_parser("export-distill", help="Export teacher extractions for QLoRA Colab")
    p_dist.add_argument("--output-dir", default="data/distillation")
    p_dist.add_argument("--teacher-model", default="")
    p_dist.add_argument("--max-samples", type=int, default=10000)
    p_dist.set_defaults(func=_cmd_export_distill)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
