"""Integration tests for Parquet loader, manifest verification, resumable API gap-fill."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
from sqlalchemy import Engine, text

from common.db import create_db_engine, create_session_factory
from common.settings import BaseAppSettings
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.backfill import backfill_bars_from_api, run_backfill


def _test_settings() -> BaseAppSettings:
    return BaseAppSettings(
        _env_file=None,  # type: ignore[call-arg]
        postgres_host=os.environ.get("POSTGRES_HOST", "localhost"),
        postgres_port=int(os.environ.get("POSTGRES_PORT", "5432")),
        postgres_db=os.environ.get("POSTGRES_DB", "trading"),
        postgres_user=os.environ.get("POSTGRES_USER", "postgres"),
        postgres_password=os.environ.get("POSTGRES_PASSWORD", "change-me"),
    )


@pytest.fixture
def db_engine() -> Iterator[Engine]:
    """Provide a SQLAlchemy engine pointing at local TimescaleDB."""
    engine = create_db_engine(_test_settings())
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.mark.integration
def test_parquet_double_load_idempotent_and_matches_manifest(
    db_engine: Engine, tmp_path: Path
) -> None:
    """Loading Parquet files twice gives identical counts matching manifest.json."""
    sym = "_TEST_NVDA"
    data_dir = tmp_path / "alpaca"
    (data_dir / "bars_daily_raw").mkdir(parents=True)
    (data_dir / "news").mkdir(parents=True)

    # Create NVDA-style 10:1 split bars across 2024-06-07 -> 2024-06-10
    df_bars = pd.DataFrame(
        {
            "symbol": [sym, sym],
            "ts": [pd.Timestamp("2024-06-07T04:00:00Z"), pd.Timestamp("2024-06-10T04:00:00Z")],
            "open": [1197.70, 120.37],
            "high": [1216.92, 123.10],
            "low": [1180.22, 117.01],
            "close": [1208.88, 121.79],
            "volume": [41_238_580, 314_162_666],
            "trade_count": [1_119_491, 2_798_766],
            "vwap": [1200.54, 121.14],
            "feed": ["sip", "sip"],
            "adjustment": ["raw", "raw"],
        }
    )
    df_bars.to_parquet(data_dir / "bars_daily_raw" / f"{sym}.parquet", index=False)

    df_ca = pd.DataFrame(
        {
            "symbol": [sym],
            "ex_date": ["2024-06-10"],
            "ca_type": ["forward_split"],
            "new_rate": [10.0],
            "old_rate": [1.0],
            "rate": [None],
        }
    )
    df_ca.to_parquet(data_dir / "corporate_actions.parquet", index=False)

    df_news = pd.DataFrame(
        {
            "id": [999001, 999002],
            "headline": ["_TEST_NVDA split headline 1", "_TEST_NVDA split headline 2"],
            "summary": ["Summary 1", "Summary 2"],
            "content": ["Article body 1", "Article body 2"],
            "url": ["https://example.com/test-bf-1", "https://example.com/test-bf-2"],
            "created_at": [
                pd.Timestamp("2024-06-07T15:00:00Z"),
                pd.Timestamp("2024-06-10T15:00:00Z"),
            ],
            "symbols": [[sym], [sym]],
        }
    )
    df_news.to_parquet(data_dir / "news" / "news_2024.parquet", index=False)

    manifest = {
        "counts": {
            "bars_daily_raw": 2,
            "corporate_actions": 1,
            "news": 2,
        }
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    factory = create_session_factory(db_engine)
    try:
        res1 = run_backfill(
            factory,
            timeframe="1Day",
            symbols=[sym],
            data_dir=data_dir,
            skip_api=True,
        )
        res2 = run_backfill(
            factory,
            timeframe="1Day",
            symbols=[sym],
            data_dir=data_dir,
            skip_api=True,
        )

        assert res1.manifest_check is not None
        assert res1.manifest_check.matched is True
        assert res2.manifest_check is not None
        assert res2.manifest_check.matched is True

        with db_engine.connect() as conn:
            bar_cnt = conn.execute(
                text("SELECT count(*) FROM bars_daily WHERE symbol = :s"), {"s": sym}
            ).scalar_one()
            ca_cnt = conn.execute(
                text("SELECT count(*) FROM corporate_actions WHERE symbol = :s"), {"s": sym}
            ).scalar_one()
            doc_cnt = conn.execute(
                text("SELECT count(*) FROM documents WHERE symbol = :s"), {"s": sym}
            ).scalar_one()
            assert bar_cnt == 2
            assert ca_cnt == 1
            assert doc_cnt == 2

            # adjusted series across 10:1 split is continuous (~120.89 -> 121.79)
            adj_closes = list(
                conn.execute(
                    text("SELECT close FROM bars_daily_adj WHERE symbol = :s ORDER BY ts ASC"),
                    {"s": sym},
                ).scalars()
            )
            assert adj_closes[0] == pytest.approx(120.888, rel=1e-4)
            assert adj_closes[1] == pytest.approx(121.79, rel=1e-4)
    finally:
        with db_engine.begin() as conn:
            conn.execute(text("DELETE FROM documents WHERE symbol = :s"), {"s": sym})
            conn.execute(text("DELETE FROM corporate_actions WHERE symbol = :s"), {"s": sym})
            conn.execute(text("DELETE FROM bars_daily WHERE symbol = :s"), {"s": sym})


@pytest.mark.integration
def test_api_backfill_resumes_after_mid_run_interruption(db_engine: Engine) -> None:
    """Killing mid-run and restarting resumes from max stored ts with 0 duplicates."""
    sym = "_TEST_RESUME"
    months_requested: list[str] = []
    fail_once = [True]

    month_bars = {
        "2024-01": [{"t": "2024-01-16T05:00:00Z", "o": 100, "h": 102, "l": 99, "c": 101, "v": 100}],
        "2024-02": [
            {"t": "2024-02-15T05:00:00Z", "o": 101, "h": 103, "l": 100, "c": 102, "v": 110}
        ],
        "2024-03": [
            {"t": "2024-03-15T04:00:00Z", "o": 102, "h": 104, "l": 101, "c": 103, "v": 120}
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        start_ym = request.url.params["start"][:7]
        months_requested.append(start_ym)
        if start_ym == "2024-02" and fail_once[0]:
            fail_once[0] = False
            raise KeyboardInterrupt("Simulated mid-run kill during month 2")
        return httpx.Response(
            200, json={"bars": {sym: month_bars.get(start_ym, [])}, "next_page_token": None}
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AlpacaMarketDataClient(
        "key",
        "secret",
        http_client=http,
        sleep=lambda _: None,
        now_fn=lambda: datetime(2024, 4, 1, 12, 0, tzinfo=UTC),
    )
    factory = create_session_factory(db_engine)
    try:
        # First run commits Jan, then crashes mid-run on Feb
        with pytest.raises(KeyboardInterrupt):
            backfill_bars_from_api(
                factory,
                client,
                [sym],
                timeframe="1Day",
                start=date(2024, 1, 1),
                end=date(2024, 3, 31),
                feed="sip",
            )

        with db_engine.connect() as conn:
            mid_cnt = conn.execute(
                text("SELECT count(*) FROM bars_daily WHERE symbol = :s"), {"s": sym}
            ).scalar_one()
            assert mid_cnt == 1  # Jan committed cleanly before crash

        # Restart resumes from after Jan 16 -> completes Feb & Mar without re-fetching Jan 1..16
        months_requested.clear()
        bars2, _ = backfill_bars_from_api(
            factory,
            client,
            [sym],
            timeframe="1Day",
            start=date(2024, 1, 1),
            end=date(2024, 3, 31),
            feed="sip",
        )
        assert bars2 >= 2

        # Third run is already up to date (or idempotent -> still 3 rows total)
        backfill_bars_from_api(
            factory,
            client,
            [sym],
            timeframe="1Day",
            start=date(2024, 1, 1),
            end=date(2024, 3, 31),
            feed="sip",
        )
        with db_engine.connect() as conn:
            final_cnt = conn.execute(
                text("SELECT count(*) FROM bars_daily WHERE symbol = :s"), {"s": sym}
            ).scalar_one()
            assert final_cnt == 3
    finally:
        http.close()
        with db_engine.begin() as conn:
            conn.execute(text("DELETE FROM bars_daily WHERE symbol = :s"), {"s": sym})
