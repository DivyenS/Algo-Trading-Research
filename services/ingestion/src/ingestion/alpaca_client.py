"""Alpaca Market Data & News REST client (data.alpaca.markets ONLY - never trading).

Implements no-execution and rate-limit rules:
- Market data & news only (``https://data.alpaca.markets``); zero trading/order endpoints.
- Rate limiting throttled to 180 requests/minute (free-plan limit: 200/min).
- Exponential backoff with jitter on HTTP 429 and 5xx responses, respecting ``Retry-After``.
- Full ``next_page_token`` pagination for bars, corporate actions, and news.
- SIP end-time guard ensuring historical SIP queries end more than 15 minutes ago.
"""

from __future__ import annotations

import hashlib
import random
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from typing import Any, Literal

import httpx

from common.logging import get_logger
from common.repositories import BarRecord, CorporateActionRecord, DocumentRecord
from common.time_utils import daily_bar_ts, ensure_utc, parse_date, parse_utc, to_ny, utc_now

ALPACA_DATA_BASE_URL = "https://data.alpaca.markets"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
SIP_MIN_DELAY = timedelta(minutes=16)

logger = get_logger("ingestion.alpaca_client")


class AlpacaDataError(RuntimeError):
    """Raised when an Alpaca Market Data API request fails permanently."""


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter (default: 180 requests per 60 seconds)."""

    def __init__(
        self,
        max_calls: int = 180,
        period_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_calls <= 0 or period_seconds <= 0:
            raise ValueError("max_calls and period_seconds must be positive")
        self.max_calls = max_calls
        self.period_seconds = period_seconds
        self._clock = clock
        self._sleep = sleep
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a request slot is available within the sliding window."""
        with self._lock:
            now = self._clock()
            cutoff = now - self.period_seconds
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()

            if len(self._timestamps) >= self.max_calls:
                wait_for = self._timestamps[0] + self.period_seconds - now
                if wait_for > 0:
                    self._sleep(wait_for)
                now = self._clock()
                cutoff = now - self.period_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

            self._timestamps.append(now)


def normalize_bar_timestamp(ts: datetime, timeframe: Literal["1Day", "1Min"]) -> datetime:
    """Normalize bar timestamp to UTC (daily bars -> 16:00 America/New_York)."""
    ts_utc = ensure_utc(ts)
    if timeframe == "1Day":
        return daily_bar_ts(to_ny(ts_utc).date())
    return ts_utc


def compute_news_text_hash(
    headline: str, content: str, summary: str, url: str | None, created_at: datetime
) -> str:
    """Compute a deterministic SHA-256 hash for news deduplication."""
    body = content.strip() or summary.strip() or headline.strip()
    canonical = f"{headline.strip()}\n{body}\n{url or ''}\n{ensure_utc(created_at).isoformat()}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _format_rfc3339(dt: datetime) -> str:
    return ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


class AlpacaMarketDataClient:
    """Rate-limited, retrying client for ``https://data.alpaca.markets``."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        *,
        max_calls_per_min: int = 180,
        max_retries: int = 5,
        base_backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 30.0,
        timeout_seconds: float = 30.0,
        http_client: httpx.Client | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
        now_fn: Callable[[], datetime] = utc_now,
    ) -> None:
        if not api_key or not secret_key:
            raise ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set.")
        self._api_key = api_key
        self._secret_key = secret_key
        self._max_retries = max_retries
        self._base_backoff = base_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._sleep = sleep
        self._jitter = jitter_fn
        self._now = now_fn
        self._rate_limiter = rate_limiter or SlidingWindowRateLimiter(
            max_calls=max_calls_per_min,
            period_seconds=60.0,
            sleep=sleep,
        )
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=ALPACA_DATA_BASE_URL,
            timeout=timeout_seconds,
            headers={
                "APCA-API-KEY-ID": api_key,
                "APCA-API-SECRET-KEY": secret_key,
                "Accept": "application/json",
            },
        )

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this wrapper."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> AlpacaMarketDataClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _compute_backoff(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                parsed = float(retry_after)
                if parsed > 0:
                    return min(parsed, self._max_backoff)
            except ValueError:
                pass
        exp_delay: float = min(self._base_backoff * (2**attempt), self._max_backoff)
        return float(exp_delay + self._jitter(0.0, exp_delay * 0.25))

    def _get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = path if path.startswith("http") else f"{ALPACA_DATA_BASE_URL}{path}"
        headers = {
            "APCA-API-KEY-ID": self._api_key,
            "APCA-API-SECRET-KEY": self._secret_key,
            "Accept": "application/json",
        }
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            self._rate_limiter.acquire()
            try:
                response = self._client.get(url, params=params, headers=headers)
            except httpx.TransportError as exc:
                last_error = exc
                if attempt >= self._max_retries:
                    break
                delay = self._compute_backoff(attempt, None)
                logger.warning(
                    "alpaca_transport_retry",
                    path=path,
                    attempt=attempt + 1,
                    delay_s=round(delay, 3),
                    error=str(exc),
                )
                self._sleep(delay)
                continue

            if response.status_code == 200:
                payload: dict[str, Any] = response.json()
                return payload

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = AlpacaDataError(
                    f"Alpaca API HTTP {response.status_code} on {path}: {response.text[:300]}"
                )
                if attempt >= self._max_retries:
                    break
                delay = self._compute_backoff(attempt, response.headers.get("Retry-After"))
                logger.warning(
                    "alpaca_http_retry",
                    path=path,
                    status_code=response.status_code,
                    attempt=attempt + 1,
                    delay_s=round(delay, 3),
                )
                self._sleep(delay)
                continue

            raise AlpacaDataError(
                f"Alpaca API non-retryable HTTP {response.status_code} on {path}: "
                f"{response.text[:300]}"
            )

        raise AlpacaDataError(
            f"Alpaca API failed after {self._max_retries + 1} attempts on {path}: {last_error}"
        )

    def _clamp_end_for_feed(self, end: datetime, feed: Literal["sip", "iex"]) -> datetime:
        end_utc = ensure_utc(end)
        if feed == "sip":
            latest_allowed = ensure_utc(self._now()) - SIP_MIN_DELAY
            if end_utc > latest_allowed:
                return latest_allowed
        return end_utc

    def fetch_bars(
        self,
        symbols: Sequence[str],
        *,
        timeframe: Literal["1Day", "1Min"],
        start: datetime,
        end: datetime,
        feed: Literal["sip", "iex"] = "sip",
        adjustment: Literal["raw", "split", "dividend", "all"] = "raw",
        limit: int = 10_000,
    ) -> list[BarRecord]:
        """Fetch paginated OHLCV bars from ``/v2/stocks/bars``."""
        norm_syms = [s.strip().upper() for s in symbols if s.strip()]
        if not norm_syms:
            return []

        start_utc = ensure_utc(start)
        end_utc = self._clamp_end_for_feed(end, feed)
        if start_utc >= end_utc:
            return []

        results: list[BarRecord] = []
        page_token: str | None = None
        source = f"alpaca_{feed}"

        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(norm_syms),
                "timeframe": timeframe,
                "start": _format_rfc3339(start_utc),
                "end": _format_rfc3339(end_utc),
                "feed": feed,
                "adjustment": adjustment,
                "limit": limit,
            }
            if page_token:
                params["page_token"] = page_token

            data = self._get_json("/v2/stocks/bars", params)
            bars_by_sym = data.get("bars") or {}
            for sym, raw_bars in bars_by_sym.items():
                for item in raw_bars:
                    raw_ts = parse_utc(item["t"])
                    results.append(
                        BarRecord(
                            symbol=sym.upper(),
                            ts=normalize_bar_timestamp(raw_ts, timeframe),
                            open=float(item["o"]),
                            high=float(item["h"]),
                            low=float(item["l"]),
                            close=float(item["c"]),
                            volume=int(item["v"]),
                            vwap=float(item["vw"]) if item.get("vw") is not None else None,
                            trade_count=int(item["n"]) if item.get("n") is not None else None,
                            source=source,
                        )
                    )

            page_token = data.get("next_page_token")
            if not page_token:
                break

        return results

    def fetch_corporate_actions(
        self,
        symbols: Sequence[str],
        *,
        start: date,
        end: date,
        limit: int = 1000,
    ) -> list[CorporateActionRecord]:
        """Fetch paginated splits and cash dividends from ``/v1/corporate-actions``."""
        norm_syms = [s.strip().upper() for s in symbols if s.strip()]
        if not norm_syms or end < start:
            return []

        results: list[CorporateActionRecord] = []
        page_token: str | None = None

        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(norm_syms),
                "types": "forward_split,reverse_split,cash_dividend",
                "start": start.isoformat(),
                "end": end.isoformat(),
                "limit": limit,
            }
            if page_token:
                params["page_token"] = page_token

            data = self._get_json("/v1/corporate-actions", params)
            ca_block = data.get("corporate_actions") or {}

            for split_key in ("forward_splits", "reverse_splits"):
                for item in ca_block.get(split_key) or []:
                    ex_raw = item.get("ex_date")
                    sym = str(item.get("symbol", "")).strip().upper()
                    old_rate = float(item.get("old_rate") or 0.0)
                    new_rate = float(item.get("new_rate") or 0.0)
                    if not sym or not ex_raw or old_rate <= 0 or new_rate <= 0:
                        continue
                    results.append(
                        CorporateActionRecord(
                            symbol=sym,
                            ex_date=parse_date(ex_raw),
                            action_type="split",
                            ratio=new_rate / old_rate,
                            cash_amount=None,
                        )
                    )

            for item in ca_block.get("cash_dividends") or []:
                ex_raw = item.get("ex_date")
                sym = str(item.get("symbol", "")).strip().upper()
                rate = item.get("rate")
                if not sym or not ex_raw or rate is None:
                    continue
                amount = float(rate)
                if amount <= 0:
                    continue
                results.append(
                    CorporateActionRecord(
                        symbol=sym,
                        ex_date=parse_date(ex_raw),
                        action_type="dividend",
                        ratio=None,
                        cash_amount=amount,
                    )
                )

            page_token = data.get("next_page_token")
            if not page_token:
                break

        return results

    def fetch_news(
        self,
        symbols: Sequence[str],
        *,
        start: datetime,
        end: datetime,
        include_content: bool = True,
        limit: int = 50,
    ) -> list[DocumentRecord]:
        """Fetch paginated news articles from ``/v1beta1/news``."""
        norm_syms = [s.strip().upper() for s in symbols if s.strip()]
        start_utc = ensure_utc(start)
        end_utc = ensure_utc(end)
        if not norm_syms or start_utc >= end_utc:
            return []

        results: list[DocumentRecord] = []
        page_token: str | None = None

        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(norm_syms),
                "start": _format_rfc3339(start_utc),
                "end": _format_rfc3339(end_utc),
                "include_content": str(include_content).lower(),
                "limit": limit,
            }
            if page_token:
                params["page_token"] = page_token

            data = self._get_json("/v1beta1/news", params)
            for item in data.get("news") or []:
                created_raw = item.get("created_at")
                if not created_raw:
                    continue
                available_at = parse_utc(created_raw)
                headline = str(item.get("headline") or "").strip()
                summary = str(item.get("summary") or "").strip()
                content = str(item.get("content") or "").strip()
                text_body = content or summary or headline
                if not text_body:
                    continue
                url = str(item["url"]) if item.get("url") else None
                item_syms = item.get("symbols") or []
                primary_sym = str(item_syms[0]).upper() if item_syms else None
                text_hash = compute_news_text_hash(headline, content, summary, url, available_at)
                results.append(
                    DocumentRecord(
                        source="news",
                        doc_type="news",
                        symbol=primary_sym,
                        url=url,
                        title=headline or None,
                        available_at=available_at,
                        text=text_body,
                        text_hash=text_hash,
                    )
                )

            page_token = data.get("next_page_token")
            if not page_token:
                break

        return results
