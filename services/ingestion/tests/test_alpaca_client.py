"""Unit tests for Alpaca Market Data client (pagination, 429 retry, throttling, SIP guard)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from ingestion.alpaca_client import (
    AlpacaDataError,
    AlpacaMarketDataClient,
    SlidingWindowRateLimiter,
)


@pytest.mark.unit
def test_fetch_bars_paginates_and_normalizes_daily_timestamps() -> None:
    """Paginates through next_page_token and normalizes daily bars to 16:00 NY UTC."""
    pages_served = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pages_served
        pages_served += 1
        token = request.url.params.get("page_token")
        if token is None:
            return httpx.Response(
                200,
                json={
                    "bars": {
                        "AAPL": [
                            {
                                "t": "2024-06-07T04:00:00Z",
                                "o": 194.0,
                                "h": 197.0,
                                "l": 193.5,
                                "c": 196.89,
                                "v": 53_000_000,
                                "n": 400_000,
                                "vw": 195.8,
                            }
                        ]
                    },
                    "next_page_token": "tok-2",
                },
            )
        assert token == "tok-2"
        return httpx.Response(
            200,
            json={
                "bars": {
                    "AAPL": [
                        {
                            "t": "2024-06-10T04:00:00Z",
                            "o": 196.9,
                            "h": 197.3,
                            "l": 192.1,
                            "c": 193.12,
                            "v": 97_000_000,
                            "n": 700_000,
                            "vw": 194.2,
                        }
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
    try:
        bars = client.fetch_bars(
            ["aapl"],
            timeframe="1Day",
            start=datetime(2024, 6, 7, 0, 0, tzinfo=UTC),
            end=datetime(2024, 6, 11, 0, 0, tzinfo=UTC),
            feed="sip",
        )
    finally:
        http.close()

    assert pages_served == 2
    assert len(bars) == 2
    assert bars[0].symbol == "AAPL"
    # EDT 16:00 America/New_York = 20:00 UTC
    assert bars[0].ts == datetime(2024, 6, 7, 20, 0, tzinfo=UTC)
    assert bars[1].ts == datetime(2024, 6, 10, 20, 0, tzinfo=UTC)
    assert bars[0].source == "alpaca_sip"


@pytest.mark.unit
def test_retries_on_429_with_backoff_and_succeeds() -> None:
    """HTTP 429 triggers exponential backoff retry and succeeds once server recovers."""
    attempts = 0
    sleeps: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, text="rate limit")
        if attempts == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(200, json={"bars": {}, "next_page_token": None})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AlpacaMarketDataClient(
        "key",
        "secret",
        max_retries=4,
        base_backoff_seconds=0.5,
        http_client=http,
        sleep=sleeps.append,
        jitter_fn=lambda _a, _b: 0.0,
        now_fn=lambda: datetime(2024, 6, 15, 12, 0, tzinfo=UTC),
    )
    try:
        bars = client.fetch_bars(
            ["SPY"],
            timeframe="1Day",
            start=datetime(2024, 6, 1, 0, 0, tzinfo=UTC),
            end=datetime(2024, 6, 10, 0, 0, tzinfo=UTC),
        )
    finally:
        http.close()

    assert bars == []
    assert attempts == 3
    assert sleeps == [1.5, 1.0]  # Retry-After=1.5 on attempt 0; 0.5 * 2^1 = 1.0 on attempt 1


@pytest.mark.unit
def test_gives_up_after_max_retries_on_persistent_429() -> None:
    """Raises AlpacaDataError after exhausting max_retries attempts."""
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, text="still limited")

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AlpacaMarketDataClient(
        "key",
        "secret",
        max_retries=3,
        http_client=http,
        sleep=lambda _: None,
        jitter_fn=lambda _a, _b: 0.0,
        now_fn=lambda: datetime(2024, 6, 15, 12, 0, tzinfo=UTC),
    )
    try:
        with pytest.raises(AlpacaDataError, match="failed after 4 attempts"):
            client.fetch_bars(
                ["SPY"],
                timeframe="1Day",
                start=datetime(2024, 6, 1, 0, 0, tzinfo=UTC),
                end=datetime(2024, 6, 10, 0, 0, tzinfo=UTC),
            )
    finally:
        http.close()

    assert attempts == 4  # initial try + 3 retries


@pytest.mark.unit
def test_non_retryable_401_fails_immediately() -> None:
    """HTTP 401/403 errors fail fast without retrying."""
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, text="unauthorized")

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AlpacaMarketDataClient(
        "bad",
        "bad",
        max_retries=5,
        http_client=http,
        sleep=lambda _: None,
        now_fn=lambda: datetime(2024, 6, 15, 12, 0, tzinfo=UTC),
    )
    try:
        with pytest.raises(AlpacaDataError, match="non-retryable HTTP 401"):
            client.fetch_bars(
                ["SPY"],
                timeframe="1Day",
                start=datetime(2024, 6, 1, 0, 0, tzinfo=UTC),
                end=datetime(2024, 6, 10, 0, 0, tzinfo=UTC),
            )
    finally:
        http.close()

    assert attempts == 1


@pytest.mark.unit
def test_rate_limiter_throttles_when_window_full() -> None:
    """SlidingWindowRateLimiter sleeps until oldest timestamp exits the window."""
    now = [100.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = SlidingWindowRateLimiter(
        max_calls=3, period_seconds=60.0, clock=lambda: now[0], sleep=fake_sleep
    )
    for _ in range(3):
        limiter.acquire()
        now[0] += 1.0  # t=100, 101, 102 -> now=103

    assert sleeps == []
    limiter.acquire()  # must wait until t=160 (57 seconds)
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(57.0)


@pytest.mark.unit
def test_sip_end_time_guard_clamps_to_over_15_minutes_ago() -> None:
    """SIP queries clamp end time to > 15 minutes before now per Alpaca free-plan rules."""
    seen_end: list[str] = []
    fixed_now = datetime(2024, 6, 10, 18, 0, 0, tzinfo=UTC)

    def handler(request: httpx.Request) -> httpx.Response:
        seen_end.append(request.url.params["end"])
        return httpx.Response(200, json={"bars": {}, "next_page_token": None})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AlpacaMarketDataClient(
        "key",
        "secret",
        http_client=http,
        sleep=lambda _: None,
        now_fn=lambda: fixed_now,
    )
    try:
        client.fetch_bars(
            ["SPY"],
            timeframe="1Day",
            start=datetime(2024, 6, 1, 0, 0, tzinfo=UTC),
            end=fixed_now,  # requests right up to now -> must be clamped to 17:44:00Z
            feed="sip",
        )
    finally:
        http.close()

    assert seen_end == ["2024-06-10T17:44:00Z"]
    assert fixed_now - datetime(2024, 6, 10, 17, 44, 0, tzinfo=UTC) > timedelta(minutes=15)


@pytest.mark.unit
def test_fetch_corporate_actions_parses_splits_and_dividends() -> None:
    """Parses forward splits, reverse splits, and cash dividends accurately."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "corporate_actions": {
                    "forward_splits": [
                        {"symbol": "NVDA", "ex_date": "2024-06-10", "new_rate": 10, "old_rate": 1}
                    ],
                    "reverse_splits": [
                        {"symbol": "XYZ", "ex_date": "2024-05-01", "new_rate": 1, "old_rate": 5}
                    ],
                    "cash_dividends": [{"symbol": "NVDA", "ex_date": "2024-06-11", "rate": 0.01}],
                },
                "next_page_token": None,
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AlpacaMarketDataClient("key", "secret", http_client=http, sleep=lambda _: None)
    try:
        actions = client.fetch_corporate_actions(
            ["NVDA", "XYZ"], start=date(2024, 5, 1), end=date(2024, 6, 30)
        )
    finally:
        http.close()

    assert len(actions) == 3
    by_key = {(a.symbol, a.ex_date, a.action_type): a for a in actions}
    assert by_key[("NVDA", date(2024, 6, 10), "split")].ratio == pytest.approx(10.0)
    assert by_key[("XYZ", date(2024, 5, 1), "split")].ratio == pytest.approx(0.2)
    assert by_key[("NVDA", date(2024, 6, 11), "dividend")].cash_amount == pytest.approx(0.01)
