"""Unit tests for scripts/download_alpaca.py (schema, manifest, resumability)."""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest

from ingestion.alpaca_client import AlpacaMarketDataClient


def _load_download_module():  # type: ignore[no-untyped-def]
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "download_alpaca.py"
    spec = importlib.util.spec_from_file_location("download_alpaca", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.unit
def test_download_script_writes_spec_schema_and_skips_completed_files(tmp_path: Path) -> None:
    """Writes expected Parquet columns + manifest.json and skips existing files on re-run."""
    mod = _load_download_module()
    bar_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal bar_calls
        if request.url.path == "/v2/stocks/bars":
            bar_calls += 1
            sym = request.url.params["symbols"]
            adj = request.url.params["adjustment"]
            close = 120.89 if adj == "all" else 1208.88
            return httpx.Response(
                200,
                json={
                    "bars": {
                        sym: [
                            {
                                "t": "2024-06-07T04:00:00Z",
                                "o": close,
                                "h": close + 1,
                                "l": close - 1,
                                "c": close,
                                "v": 1000,
                                "n": 50,
                                "vw": close,
                            }
                        ]
                    },
                    "next_page_token": None,
                },
            )
        return httpx.Response(
            200,
            json={
                "corporate_actions": {
                    "forward_splits": [
                        {"symbol": "NVDA", "ex_date": "2024-06-10", "new_rate": 10, "old_rate": 1}
                    ]
                },
                "next_page_token": None,
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AlpacaMarketDataClient(
        "key",
        "secret",
        http_client=http,
        sleep=lambda _: None,
        now_fn=lambda: datetime(2024, 6, 15, 12, 0, tzinfo=UTC),
    )
    out_dir = tmp_path / "alpaca"
    try:
        m1 = mod.run_download(
            client,
            output_dir=out_dir,
            start=date(2024, 6, 1),
            end=date(2024, 6, 14),
            symbols=["NVDA"],
            skip_news=True,
        )
        assert bar_calls == 2  # raw + adj
        assert m1["counts"]["bars_daily_raw"] == 1
        assert m1["counts"]["bars_daily_adj"] == 1
        assert m1["counts"]["corporate_actions"] == 1

        df_raw = pd.read_parquet(out_dir / "bars_daily_raw" / "NVDA.parquet")
        assert list(df_raw.columns) == mod.BAR_COLUMNS
        assert (out_dir / "universe.csv").is_file()
        assert json.loads((out_dir / "manifest.json").read_text())["counts"] == m1["counts"]

        # Re-run skips finished Parquet files (zero new bar API calls!)
        bar_calls = 0
        m2 = mod.run_download(
            client,
            output_dir=out_dir,
            start=date(2024, 6, 1),
            end=date(2024, 6, 14),
            symbols=["NVDA"],
            skip_news=True,
        )
        assert bar_calls == 0
        assert m2["counts"] == m1["counts"]
    finally:
        http.close()
