"""Initial historical market data and news downloader (Alpaca Market Data API, free plan).

Writes resumable, atomic Parquet files under ``data/alpaca/``:
  - data/alpaca/bars_daily_raw/<SYMBOL>.parquet   (raw daily bars, SIP)
  - data/alpaca/bars_daily_adj/<SYMBOL>.parquet   (split + dividend adjusted, SIP)
  - data/alpaca/corporate_actions.parquet
  - data/alpaca/news/news_<YEAR>.parquet          (full-content articles, deduped by id)
  - data/alpaca/bars_minute_iex/<SYMBOL>.parquet  (optional, --minute flag, IEX only)
  - data/alpaca/universe.csv
  - data/alpaca/manifest.json

Usage:
  uv run python scripts/download_alpaca.py --skip-news   # ~1-5 min (prices + corporate actions)
  uv run python scripts/download_alpaca.py               # overnight (adds full news history)

Finished Parquet files are skipped on re-run unless ``--force`` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from common.config import load_yaml_config
from common.logging import bind_run_id, configure_logging, get_logger
from common.repositories import BarRecord
from common.time_utils import parse_date, to_ny, utc_now
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.settings import IngestionSettings

BAR_COLUMNS = [
    "symbol",
    "ts",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trade_count",
    "vwap",
    "feed",
    "adjustment",
]

CA_COLUMNS = ["symbol", "ex_date", "action_type", "ratio", "cash_amount"]

NEWS_COLUMNS = [
    "id",
    "created_at",
    "updated_at",
    "headline",
    "summary",
    "content",
    "author",
    "source",
    "url",
    "symbols",
]

logger = get_logger("scripts.download_alpaca")


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, target)


def _bars_to_dataframe(bars: Sequence[BarRecord], *, feed: str, adjustment: str) -> pd.DataFrame:
    if not bars:
        return pd.DataFrame(columns=BAR_COLUMNS)
    rows = [
        {
            "symbol": b.symbol,
            "ts": b.ts,
            "open": float(b.open),
            "high": float(b.high),
            "low": float(b.low),
            "close": float(b.close),
            "volume": int(b.volume),
            "trade_count": b.trade_count,
            "vwap": b.vwap,
            "feed": feed,
            "adjustment": adjustment,
        }
        for b in bars
    ]
    df = pd.DataFrame(rows, columns=BAR_COLUMNS)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.sort_values("ts").reset_index(drop=True)


def load_universe_table() -> pd.DataFrame:
    """Load the core universe from ``config/universe.yaml`` as a DataFrame."""
    cfg = load_yaml_config("universe.yaml")
    rows: list[dict[str, str]] = []
    for sector, syms in cfg.get("sectors", {}).items():
        for sym in syms:
            rows.append({"symbol": sym.strip().upper(), "sector": sector, "asset_type": "stock"})
    for etf in cfg.get("etfs", []):
        rows.append({"symbol": etf.strip().upper(), "sector": "", "asset_type": "etf"})
    return (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["symbol"])
        .sort_values("symbol")
        .reset_index(drop=True)
    )


def _download_news_year(
    client: AlpacaMarketDataClient,
    symbols: Sequence[str],
    year: int,
    *,
    end_dt: datetime,
) -> pd.DataFrame:
    year_start = datetime(year, 1, 1, 0, 0, tzinfo=UTC)
    year_end = min(datetime(year + 1, 1, 1, 0, 0, tzinfo=UTC), end_dt)
    if year_start >= year_end:
        return pd.DataFrame(columns=NEWS_COLUMNS)

    by_id: dict[str, dict[str, Any]] = {}
    # Batch symbols to keep query string compact
    batch_size = 25
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(batch),
                "start": year_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": year_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "include_content": "true",
                "limit": 50,
            }
            if page_token:
                params["page_token"] = page_token
            data = client._get_json("/v1beta1/news", params)
            for item in data.get("news") or []:
                art_id = str(item.get("id", ""))
                if not art_id or art_id in by_id:
                    continue
                by_id[art_id] = {
                    "id": art_id,
                    "created_at": item.get("created_at"),
                    "updated_at": item.get("updated_at"),
                    "headline": item.get("headline") or "",
                    "summary": item.get("summary") or "",
                    "content": item.get("content") or "",
                    "author": item.get("author") or "",
                    "source": item.get("source") or "",
                    "url": item.get("url") or "",
                    "symbols": list(item.get("symbols") or []),
                }
            page_token = data.get("next_page_token")
            if not page_token:
                break

    if not by_id:
        return pd.DataFrame(columns=NEWS_COLUMNS)

    df = pd.DataFrame(list(by_id.values()), columns=NEWS_COLUMNS)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True, errors="coerce")
    return df.sort_values("created_at").reset_index(drop=True)


def run_download(
    client: AlpacaMarketDataClient,
    *,
    output_dir: Path = Path("data/alpaca"),
    start: date = date(2016, 1, 1),
    end: date | None = None,
    symbols: Sequence[str] | None = None,
    skip_news: bool = False,
    include_minute: bool = False,
    force: bool = False,
    hist_feed: Literal["sip", "iex"] = "sip",
) -> dict[str, Any]:
    """Download Parquet files for the universe and write ``manifest.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    universe_df = load_universe_table()
    if symbols:
        sym_set = {s.strip().upper() for s in symbols if s.strip()}
        universe_df = universe_df[universe_df["symbol"].isin(sym_set)].reset_index(drop=True)
        # Include explicitly requested symbols not in universe.yaml
        existing = set(universe_df["symbol"])
        extra = [
            {"symbol": s, "sector": "", "asset_type": "stock"} for s in sorted(sym_set - existing)
        ]
        if extra:
            universe_df = pd.concat([universe_df, pd.DataFrame(extra)], ignore_index=True)

    universe_df.to_csv(output_dir / "universe.csv", index=False)
    target_symbols = universe_df["symbol"].tolist()

    now_utc = utc_now()
    resolved_end = end or to_ny(now_utc).date()
    start_dt = datetime.combine(start, time(0, 0), tzinfo=UTC)
    end_dt = min(
        datetime.combine(resolved_end + timedelta(days=1), time(0, 0), tzinfo=UTC),
        now_utc - timedelta(minutes=16),
    )

    raw_dir = output_dir / "bars_daily_raw"
    adj_dir = output_dir / "bars_daily_adj"
    min_dir = output_dir / "bars_minute_iex"
    news_dir = output_dir / "news"

    raw_counts: dict[str, int] = {}
    adj_counts: dict[str, int] = {}
    min_counts: dict[str, int] = {}

    # Daily bars (raw & split+dividend adjusted)
    for idx, sym in enumerate(target_symbols, start=1):
        raw_path = raw_dir / f"{sym}.parquet"
        if raw_path.is_file() and not force:
            raw_counts[sym] = len(pd.read_parquet(raw_path, columns=["ts"]))
        else:
            raw_bars = client.fetch_bars(
                [sym],
                timeframe="1Day",
                start=start_dt,
                end=end_dt,
                feed=hist_feed,
                adjustment="raw",
            )
            df_raw = _bars_to_dataframe(raw_bars, feed=hist_feed, adjustment="raw")
            _atomic_write_parquet(df_raw, raw_path)
            raw_counts[sym] = len(df_raw)

        adj_path = adj_dir / f"{sym}.parquet"
        if adj_path.is_file() and not force:
            adj_counts[sym] = len(pd.read_parquet(adj_path, columns=["ts"]))
        else:
            adj_bars = client.fetch_bars(
                [sym],
                timeframe="1Day",
                start=start_dt,
                end=end_dt,
                feed=hist_feed,
                adjustment="all",
            )
            df_adj = _bars_to_dataframe(adj_bars, feed=hist_feed, adjustment="all")
            _atomic_write_parquet(df_adj, adj_path)
            adj_counts[sym] = len(df_adj)

        if idx % 10 == 0 or idx == len(target_symbols):
            logger.info(
                "daily_download_progress",
                completed=idx,
                total=len(target_symbols),
                last_symbol=sym,
                raw_rows=raw_counts[sym],
            )

    # Corporate actions (splits + cash dividends)
    ca_path = output_dir / "corporate_actions.parquet"
    if ca_path.is_file() and not force:
        ca_total = len(pd.read_parquet(ca_path))
    else:
        all_ca = []
        ca_end = resolved_end + timedelta(days=35)  # cover process_date lag for recent dividends
        for i in range(0, len(target_symbols), 25):
            batch = target_symbols[i : i + 25]
            all_ca.extend(client.fetch_corporate_actions(batch, start=start, end=ca_end))
        ca_rows = [
            {
                "symbol": c.symbol,
                "ex_date": c.ex_date.isoformat(),
                "action_type": c.action_type,
                "ratio": c.ratio,
                "cash_amount": c.cash_amount,
            }
            for c in all_ca
        ]
        df_ca = (
            pd.DataFrame(ca_rows, columns=CA_COLUMNS)
            .drop_duplicates(subset=["symbol", "ex_date", "action_type"])
            .sort_values(["symbol", "ex_date", "action_type"])
            .reset_index(drop=True)
            if ca_rows
            else pd.DataFrame(columns=CA_COLUMNS)
        )
        _atomic_write_parquet(df_ca, ca_path)
        ca_total = len(df_ca)
        logger.info("corporate_actions_downloaded", rows=ca_total)

    # Optional 1-minute IEX bars (last 2 years only)
    if include_minute:
        min_start_dt = max(start_dt, end_dt - timedelta(days=730))
        for sym in target_symbols:
            min_path = min_dir / f"{sym}.parquet"
            if min_path.is_file() and not force:
                min_counts[sym] = len(pd.read_parquet(min_path, columns=["ts"]))
                continue
            min_bars = client.fetch_bars(
                [sym],
                timeframe="1Min",
                start=min_start_dt,
                end=end_dt,
                feed="iex",
                adjustment="raw",
            )
            df_min = _bars_to_dataframe(min_bars, feed="iex", adjustment="raw")
            _atomic_write_parquet(df_min, min_path)
            min_counts[sym] = len(df_min)

    # Historical news (year-by-year Parquet, skipped with --skip-news)
    news_counts: dict[str, int] = {}
    if not skip_news:
        for year in range(start.year, resolved_end.year + 1):
            news_path = news_dir / f"news_{year}.parquet"
            if news_path.is_file() and not force and year < resolved_end.year:
                news_counts[str(year)] = len(pd.read_parquet(news_path, columns=["id"]))
                continue
            df_news = _download_news_year(client, target_symbols, year, end_dt=end_dt)
            _atomic_write_parquet(df_news, news_path)
            news_counts[str(year)] = len(df_news)
            logger.info("news_year_downloaded", year=year, rows=len(df_news))

    # Write manifest.json
    counts_block: dict[str, int] = {
        "bars_daily_raw": sum(raw_counts.values()),
        "bars_daily_adj": sum(adj_counts.values()),
        "corporate_actions": ca_total,
    }
    if include_minute:
        counts_block["bars_minute_iex"] = sum(min_counts.values())
    if not skip_news:
        counts_block["news"] = sum(news_counts.values())

    manifest: dict[str, Any] = {
        "generated_at_utc": utc_now().isoformat(),
        "start": start.isoformat(),
        "end": resolved_end.isoformat(),
        "hist_feed": hist_feed,
        "symbols_count": len(target_symbols),
        "symbols": target_symbols,
        "counts": counts_block,
        "per_symbol_daily_raw": raw_counts,
        "per_year_news": news_counts,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("manifest_written", path=str(manifest_path), counts=counts_block)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``scripts/download_alpaca.py``."""
    parser = argparse.ArgumentParser(
        description="Download Alpaca free-plan historical bars, corporate actions, and news."
    )
    parser.add_argument("--output-dir", type=str, default="data/alpaca")
    parser.add_argument("--start", type=str, default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD")
    parser.add_argument("--symbols", type=str, default=None, help="Optional comma-separated subset")
    parser.add_argument("--skip-news", action="store_true", help="Skip news download (~5 min run)")
    parser.add_argument("--minute", action="store_true", help="Also download 2y IEX minute bars")
    parser.add_argument("--force", action="store_true", help="Overwrite existing Parquet files")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    settings = IngestionSettings()
    configure_logging("download_alpaca", settings.log_level)
    bind_run_id()

    start_d = parse_date(args.start) if args.start else settings.history_start
    end_d = parse_date(args.end) if args.end else None
    syms = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    )

    with AlpacaMarketDataClient(
        settings.alpaca_api_key,
        settings.alpaca_secret_key,
        max_calls_per_min=settings.alpaca_rate_limit_per_min,
    ) as client:
        manifest = run_download(
            client,
            output_dir=Path(args.output_dir),
            start=start_d,
            end=end_d,
            symbols=syms,
            skip_news=args.skip_news,
            include_minute=args.minute,
            force=args.force,
            hist_feed=settings.alpaca_hist_feed,
        )

    print(
        f"Download complete -> {args.output_dir}/manifest.json | "
        f"symbols={manifest['symbols_count']} | counts={manifest['counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
