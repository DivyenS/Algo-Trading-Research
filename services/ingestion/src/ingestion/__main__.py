"""CLI entrypoint for the ingestion service (``python -m ingestion <command>``)."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Literal

from common.db import create_db_engine, create_session_factory
from common.logging import bind_run_id, configure_logging
from common.time_utils import parse_date, to_ny, utc_now
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.backfill import resolve_universe_symbols, run_backfill
from ingestion.daily_update import run_daily_update
from ingestion.data_quality import run_data_quality_checks_from_db
from ingestion.scheduler import record_heartbeat
from ingestion.settings import IngestionSettings
from ingestion.sp500_ingest import ingest_sp500_universe


def _parse_symbols(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``python -m ingestion``."""
    parser = argparse.ArgumentParser(prog="ingestion", description="Market data ingestion CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    bf = sub.add_parser("backfill", help="Load data/alpaca/*.parquet then API gap-fill")
    bf.add_argument("--timeframe", choices=["1Day", "1Min"], default="1Day")
    bf.add_argument("--symbols", type=str, default=None, help="Comma-separated symbols")
    bf.add_argument("--start", type=str, default=None, help="Start date YYYY-MM-DD")
    bf.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD")
    bf.add_argument("--data-dir", type=str, default=None, help="Path to data/alpaca directory")
    bf.add_argument("--skip-parquet", action="store_true")
    bf.add_argument("--skip-api", action="store_true")
    bf.add_argument("--skip-news", action="store_true")
    bf.add_argument("--skip-corporate-actions", action="store_true")

    du = sub.add_parser("daily-update", help="Ingest the latest trading session via Alpaca API")
    du.add_argument("--date", type=str, default=None, help="Session date YYYY-MM-DD")
    du.add_argument("--symbols", type=str, default=None, help="Comma-separated symbols")
    du.add_argument("--skip-dq", action="store_true")

    dq = sub.add_parser("dq", help="Run data-quality checks on stored daily bars")
    dq.add_argument("--date", type=str, default=None, help="As-of date YYYY-MM-DD")
    dq.add_argument("--symbols", type=str, default=None, help="Comma-separated symbols")

    sp = sub.add_parser(
        "ingest-sp500",
        help="Refresh S&P 500 PIT membership, map SEC SIC sectors, and ingest raw bars + CAs",
    )
    sp.add_argument("--start", type=str, default=None, help="Start date YYYY-MM-DD")
    sp.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD")
    sp.add_argument("--data-dir", type=str, default="data/sp500")
    sp.add_argument("--force-refresh-csv", action="store_true")
    sp.add_argument("--force-full-bars", action="store_true")
    sp.add_argument("--skip-dq", action="store_true")

    sub.add_parser("heartbeat", help="Record a one-off heartbeat in service_heartbeats")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute an ingestion CLI subcommand."""
    args = build_parser().parse_args(argv)
    settings = IngestionSettings()
    configure_logging("ingestion", settings.log_level)
    bind_run_id()

    engine = create_db_engine(settings)
    factory = create_session_factory(engine)

    try:
        if args.command == "backfill":
            timeframe: Literal["1Day", "1Min"] = args.timeframe
            start_d: date = parse_date(args.start) if args.start else settings.history_start
            end_d: date | None = parse_date(args.end) if args.end else None
            data_dir = Path(args.data_dir) if args.data_dir else Path(settings.ingestion_data_dir)

            client: AlpacaMarketDataClient | None = None
            if not args.skip_api:
                client = AlpacaMarketDataClient(
                    settings.alpaca_api_key,
                    settings.alpaca_secret_key,
                    max_calls_per_min=settings.alpaca_rate_limit_per_min,
                )
            try:
                summary = run_backfill(
                    factory,
                    timeframe=timeframe,
                    symbols=_parse_symbols(args.symbols),
                    start=start_d,
                    end=end_d,
                    data_dir=data_dir,
                    client=client,
                    skip_parquet=args.skip_parquet,
                    skip_api=args.skip_api,
                    load_news=not args.skip_news,
                    load_corporate_actions=not args.skip_corporate_actions,
                    feed=settings.alpaca_hist_feed if timeframe == "1Day" else "iex",
                )
            finally:
                if client is not None:
                    client.close()

            print(
                f"Backfill complete: symbols={summary.symbols_processed}, "
                f"parquet_daily={summary.parquet.daily_bars_upserted if summary.parquet else 0}, "
                f"api_bars={summary.api_bars_upserted}, "
                f"api_ca={summary.api_corporate_actions_upserted}"
            )
            return 0

        if args.command == "daily-update":
            target_d = parse_date(args.date) if args.date else None
            with AlpacaMarketDataClient(
                settings.alpaca_api_key,
                settings.alpaca_secret_key,
                max_calls_per_min=settings.alpaca_rate_limit_per_min,
            ) as client:
                result = run_daily_update(
                    factory,
                    client,
                    target_date=target_d,
                    symbols=_parse_symbols(args.symbols),
                    feed=settings.alpaca_hist_feed,
                    run_dq=not args.skip_dq,
                    alert_webhook_url=settings.alert_webhook_url,
                )
            print(
                f"Daily update {result.target_date}: skipped_holiday={result.skipped_holiday}, "
                f"bars={result.bars_upserted}, ca={result.corporate_actions_upserted}, "
                f"dq_errors={result.dq_errors_count}"
            )
            return 0

        if args.command == "dq":
            as_of = parse_date(args.date) if args.date else to_ny(utc_now()).date()
            syms = _parse_symbols(args.symbols) or resolve_universe_symbols(factory)
            findings = run_data_quality_checks_from_db(
                factory,
                as_of_date=as_of,
                expected_symbols=syms,
                alert_webhook_url=settings.alert_webhook_url,
            )
            print(f"DQ complete ({as_of}): findings={len(findings)}")
            return 0

        if args.command == "ingest-sp500":
            sp_start = parse_date(args.start) if args.start else settings.history_start
            sp_end = parse_date(args.end) if args.end else None
            with AlpacaMarketDataClient(
                settings.alpaca_api_key,
                settings.alpaca_secret_key,
                max_calls_per_min=settings.alpaca_rate_limit_per_min,
            ) as client:
                res = ingest_sp500_universe(
                    factory,
                    client,
                    sec_user_agent=settings.sec_user_agent,
                    data_dir=Path(args.data_dir),
                    start_date=sp_start,
                    end_date=sp_end,
                    holdout_start=settings.holdout_start,
                    force_refresh_csv=args.force_refresh_csv,
                    force_full_bars=args.force_full_bars,
                    run_dq=not args.skip_dq,
                    alert_webhook_url=settings.alert_webhook_url,
                )
            print(
                f"S&P 500 ingest complete: tickers={res.total_canonical_tickers} "
                f"(active={res.current_active_sp500}), raw_bars={res.raw_bars_upserted}, "
                f"stitched={res.stitched_bars_upserted}, ca={res.corporate_actions_upserted}, "
                f"cik={res.cik_mapped_count}, sector={res.sector_mapped_count}, "
                f"missing_research={res.research_missing_tickers}, "
                f"partial_research={res.research_partial_tickers}, dq_errors={res.dq_errors_count}"
            )
            return 0

        if args.command == "heartbeat":
            record_heartbeat(factory, service="ingestion", status="ok")
            print("Heartbeat recorded.")
            return 0

        return 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
