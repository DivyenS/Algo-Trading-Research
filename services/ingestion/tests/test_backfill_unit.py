"""Unit tests for Parquet parsers and calendar-month chunking."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd
import pytest

from ingestion.backfill import iter_month_ranges
from ingestion.parquet_loader import (
    parse_bars_dataframe,
    parse_corporate_actions_dataframe,
    parse_news_dataframe,
)


@pytest.mark.unit
def test_iter_month_ranges_handles_partial_and_leap_months() -> None:
    """Splits date ranges into inclusive calendar-month boundaries."""
    chunks = iter_month_ranges(date(2024, 1, 15), date(2024, 3, 10))
    assert chunks == [
        (date(2024, 1, 15), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),
        (date(2024, 3, 1), date(2024, 3, 10)),
    ]
    assert iter_month_ranges(date(2024, 5, 10), date(2024, 5, 1)) == []


@pytest.mark.unit
def test_parse_bars_dataframe_normalizes_daily_and_preserves_minute() -> None:
    """Daily Parquet bars normalize to 16:00 NY UTC; minute bars keep exact UTC timestamp."""
    df_daily = pd.DataFrame(
        {
            "symbol": ["AAPL"],
            "ts": [pd.Timestamp("2024-06-07T04:00:00Z")],
            "open": [194.0],
            "high": [197.0],
            "low": [193.5],
            "close": [196.89],
            "volume": [53_000_000],
            "trade_count": [400_000],
            "vwap": [195.8],
            "feed": ["sip"],
            "adjustment": ["raw"],
        }
    )
    daily = parse_bars_dataframe(df_daily, timeframe="1Day")
    assert len(daily) == 1
    assert daily[0].ts == datetime(2024, 6, 7, 20, 0, tzinfo=UTC)
    assert daily[0].source == "alpaca_sip"

    df_min = pd.DataFrame(
        {
            "symbol": ["SPY"],
            "ts": [pd.Timestamp("2024-06-07T13:31:00Z")],
            "open": [534.0],
            "high": [534.5],
            "low": [533.9],
            "close": [534.2],
            "volume": [10_000],
            "feed": ["iex"],
        }
    )
    minute = parse_bars_dataframe(df_min, timeframe="1Min")
    assert minute[0].ts == datetime(2024, 6, 7, 13, 31, tzinfo=UTC)
    assert minute[0].source == "alpaca_iex"


@pytest.mark.unit
def test_parse_corporate_actions_supports_both_normalized_and_raw_alpaca_schemas() -> None:
    """Parses both normalized action_type/ratio/cash_amount and Alpaca forward_split/rate."""
    df_alpaca = pd.DataFrame(
        {
            "symbol": ["NVDA", "NVDA"],
            "ex_date": ["2024-06-10", "2024-06-11"],
            "ca_type": ["forward_split", "cash_dividend"],
            "new_rate": [10.0, None],
            "old_rate": [1.0, None],
            "rate": [None, 0.01],
        }
    )
    records = parse_corporate_actions_dataframe(df_alpaca)
    assert len(records) == 2
    assert records[0].action_type == "split"
    assert records[0].ratio == pytest.approx(10.0)
    assert records[1].action_type == "dividend"
    assert records[1].cash_amount == pytest.approx(0.01)


@pytest.mark.unit
def test_parse_news_dataframe_handles_symbols_and_hash_determinism() -> None:
    """News Parquet rows produce deterministic text_hash and parse symbol lists cleanly."""
    df = pd.DataFrame(
        {
            "id": [101],
            "headline": ["NVDA announces 10-for-1 split"],
            "summary": ["Nvidia splits stock 10:1."],
            "content": ["Full press release text here."],
            "url": ["https://example.com/nvda-split"],
            "created_at": [pd.Timestamp("2024-05-22T20:20:00Z")],
            "symbols": [["NVDA", "AMD"]],
        }
    )
    docs1 = parse_news_dataframe(df)
    docs2 = parse_news_dataframe(df)
    assert len(docs1) == 1
    assert docs1[0].symbol == "NVDA"
    assert docs1[0].available_at == datetime(2024, 5, 22, 20, 20, tzinfo=UTC)
    assert docs1[0].text_hash == docs2[0].text_hash
