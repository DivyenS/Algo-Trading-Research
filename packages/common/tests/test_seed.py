"""Unit tests for universe seeding and SEC CIK caching."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from common.seed import (
    build_core_universe_records,
    format_cik,
    load_sec_company_tickers,
    parse_sec_company_tickers,
)


@pytest.mark.unit
def test_format_cik_zero_pads_and_validates() -> None:
    """CIKs are formatted as 10-digit zero-padded strings."""
    assert format_cik(320193) == "0000320193"
    assert format_cik("789019") == "0000789019"
    with pytest.raises(ValueError, match="Invalid CIK"):
        format_cik("ABC")


@pytest.mark.unit
def test_load_sec_company_tickers_downloads_once_and_caches(tmp_path: Path) -> None:
    """SEC company_tickers.json is downloaded with SEC_USER_AGENT and cached on disk."""
    calls = 0
    seen_ua: list[str] = []

    sample_payload = {
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
        "1": {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        seen_ua.append(request.headers.get("User-Agent", ""))
        return httpx.Response(200, json=sample_payload)

    cache_file = tmp_path / "sec" / "company_tickers.json"
    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        first = load_sec_company_tickers(
            user_agent="Test User test@example.com",
            cache_path=cache_file,
            http_client=client,
        )
        assert calls == 1
        assert seen_ua == ["Test User test@example.com"]
        assert cache_file.exists()
        assert first["AAPL"] == ("0000320193", "Apple Inc.")

        # Second call hits disk cache, NOT the network
        second = load_sec_company_tickers(
            user_agent="Test User test@example.com",
            cache_path=cache_file,
            http_client=client,
        )
        assert calls == 1
        assert second == first
    finally:
        client.close()


@pytest.mark.unit
def test_build_core_universe_records_maps_ciks_and_reports_missing() -> None:
    """Core stocks receive CIKs where available and missing stocks are returned explicitly."""
    universe_cfg = {
        "sectors": {
            "Technology": ["AAPL", "UNKNOWNCO"],
        },
        "etfs": ["SPY"],
    }
    sec_tickers = parse_sec_company_tickers(
        json.loads('{"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}')
    )
    securities, memberships, missing = build_core_universe_records(
        universe_cfg, sec_tickers, start_date=date(2016, 1, 1)
    )
    by_sym = {s.symbol: s for s in securities}
    assert by_sym["AAPL"].cik == "0000320193"
    assert by_sym["AAPL"].name == "Apple Inc."
    assert by_sym["AAPL"].asset_type == "stock"
    assert by_sym["UNKNOWNCO"].cik is None
    assert by_sym["SPY"].asset_type == "etf"
    assert by_sym["SPY"].cik is None
    assert missing == ["UNKNOWNCO"]
    assert len(memberships) == 3
    assert all(m.universe == "core" for m in memberships)
