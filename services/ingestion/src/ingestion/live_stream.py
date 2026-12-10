"""Optional live 1-minute bar WebSocket stream (IEX only, max 30 symbols)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta
from typing import Any, Protocol

import websockets
from sqlalchemy.orm import Session, sessionmaker

from common.calendar import is_trading_day, session_open_close
from common.db import session_scope
from common.logging import get_logger
from common.repositories import BarRecord, upsert_bars
from common.time_utils import ensure_utc, parse_utc, to_ny, utc_now
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.settings import ALPACA_FREE_PLAN_MAX_WS_SYMBOLS

ALPACA_IEX_STREAM_URL = "wss://stream.data.alpaca.markets/v2/iex"

logger = get_logger("ingestion.live_stream")


class WebSocketLike(Protocol):
    """Minimal async WebSocket protocol for real websockets and deterministic test fakes."""

    async def send(self, data: str) -> None: ...
    async def recv(self) -> str | bytes: ...
    async def close(self) -> None: ...


WSConnectFactory = Callable[[str], Awaitable[WebSocketLike]]


def is_market_open(now: datetime | None = None) -> bool:
    """Return True if ``now`` falls within regular XNYS trading hours."""
    ts = ensure_utc(now) if now is not None else utc_now()
    ny_date = to_ny(ts).date()
    if not is_trading_day(ny_date):
        return False
    open_utc, close_utc = session_open_close(ny_date)
    return open_utc <= ts <= close_utc


def parse_ws_bar_message(msg: dict[str, Any]) -> BarRecord | None:
    """Parse an Alpaca WebSocket minute bar payload (``T == 'b'``) into a ``BarRecord``."""
    if msg.get("T") != "b":
        return None
    sym = str(msg.get("S", "")).strip().upper()
    ts_raw = msg.get("t")
    if not sym or not ts_raw:
        return None
    return BarRecord(
        symbol=sym,
        ts=parse_utc(str(ts_raw)),
        open=float(msg["o"]),
        high=float(msg["h"]),
        low=float(msg["l"]),
        close=float(msg["c"]),
        volume=int(msg["v"]),
        vwap=float(msg["vw"]) if msg.get("vw") is not None else None,
        trade_count=int(msg["n"]) if msg.get("n") is not None else None,
        source="alpaca_iex",
    )


async def _default_ws_connect(url: str) -> WebSocketLike:
    conn: Any = await websockets.connect(url)
    return conn  # type: ignore[no-any-return]


class LiveMinuteBarStream:
    """Auto-reconnecting IEX minute-bar WebSocket consumer with 5 s batching and REST gap-fill."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        rest_client: AlpacaMarketDataClient,
        api_key: str,
        secret_key: str,
        symbols: Sequence[str],
        *,
        flush_interval_seconds: float = 5.0,
        reconnect_base_delay_seconds: float = 1.0,
        stream_url: str = ALPACA_IEX_STREAM_URL,
        ws_connect: WSConnectFactory = _default_ws_connect,
        now_fn: Callable[[], datetime] = utc_now,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        norm_syms = sorted({s.strip().upper() for s in symbols if s.strip()})
        if not norm_syms:
            raise ValueError("LiveMinuteBarStream requires at least 1 symbol.")
        if len(norm_syms) > ALPACA_FREE_PLAN_MAX_WS_SYMBOLS:
            raise ValueError(
                f"Alpaca free-plan WebSocket supports at most "
                f"{ALPACA_FREE_PLAN_MAX_WS_SYMBOLS} symbols, got {len(norm_syms)}."
            )

        self.symbols = norm_syms
        self._session_factory = session_factory
        self._rest_client = rest_client
        self._api_key = api_key
        self._secret_key = secret_key
        self._flush_interval = flush_interval_seconds
        self._reconnect_base_delay = reconnect_base_delay_seconds
        self._stream_url = stream_url
        self._ws_connect = ws_connect
        self._now = now_fn
        self._sleep = sleep_fn

        self._buffer: list[BarRecord] = []
        self._last_seen_ts: dict[str, datetime] = {}
        self._stop_event = asyncio.Event()

    def stop(self) -> None:
        """Signal the stream loop to flush remaining bars and stop cleanly."""
        self._stop_event.set()

    def flush_buffer(self) -> int:
        """Flush buffered minute bars to PostgreSQL in a single idempotent batch."""
        if not self._buffer:
            return 0
        batch = list(self._buffer)
        self._buffer.clear()
        with session_scope(self._session_factory) as session:
            written = upsert_bars(session, batch, timeframe="1Min")
        logger.info("live_stream_batch_flushed", rows=written)
        return written

    def backfill_disconnect_gap(self, reconnect_ts: datetime) -> int:
        """REST-backfill any minute bars missed while disconnected (IEX feed)."""
        if not self._last_seen_ts:
            return 0
        earliest_last = min(self._last_seen_ts.values())
        gap_start = ensure_utc(earliest_last) + timedelta(minutes=1)
        gap_end = ensure_utc(reconnect_ts)
        if gap_start >= gap_end:
            return 0

        recovered = self._rest_client.fetch_bars(
            self.symbols,
            timeframe="1Min",
            start=gap_start,
            end=gap_end,
            feed="iex",
            adjustment="raw",
        )
        if not recovered:
            return 0
        with session_scope(self._session_factory) as session:
            written = upsert_bars(session, recovered, timeframe="1Min")
        for bar in recovered:
            prev = self._last_seen_ts.get(bar.symbol)
            if prev is None or bar.ts > prev:
                self._last_seen_ts[bar.symbol] = bar.ts
        logger.info(
            "live_stream_gap_backfilled",
            gap_start=gap_start.isoformat(),
            gap_end=gap_end.isoformat(),
            rows=written,
        )
        return written

    def _ingest_payload(self, raw_payload: str | bytes) -> int:
        text_payload = (
            raw_payload.decode("utf-8") if isinstance(raw_payload, bytes) else raw_payload
        )
        parsed = json.loads(text_payload)
        items = parsed if isinstance(parsed, list) else [parsed]
        added = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            bar = parse_ws_bar_message(item)
            if bar is not None:
                self._buffer.append(bar)
                prev = self._last_seen_ts.get(bar.symbol)
                if prev is None or bar.ts > prev:
                    self._last_seen_ts[bar.symbol] = bar.ts
                added += 1
        return added

    async def run(self, *, max_sessions: int | None = None) -> int:
        """Run the market-hours WebSocket loop with auto-reconnect and REST gap-fill.

        Returns the total number of minute bars written (streamed + gap-backfilled).
        """
        total_written = 0
        sessions = 0
        had_disconnect = False
        attempt = 0

        while not self._stop_event.is_set():
            if max_sessions is not None and sessions >= max_sessions:
                break

            now = ensure_utc(self._now())
            if not is_market_open(now):
                logger.debug("live_stream_outside_market_hours", now=now.isoformat())
                if max_sessions is not None:
                    break
                await self._sleep(30.0)
                continue

            sessions += 1
            ws: WebSocketLike | None = None
            try:
                ws = await self._ws_connect(self._stream_url)
                await ws.send(
                    json.dumps({"action": "auth", "key": self._api_key, "secret": self._secret_key})
                )
                await ws.send(json.dumps({"action": "subscribe", "bars": self.symbols}))

                if had_disconnect:
                    total_written += self.backfill_disconnect_gap(ensure_utc(self._now()))
                    had_disconnect = False

                attempt = 0
                last_flush = ensure_utc(self._now())

                while not self._stop_event.is_set():
                    cur_now = ensure_utc(self._now())
                    if not is_market_open(cur_now):
                        break
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=self._flush_interval)
                        self._ingest_payload(raw)
                    except TimeoutError:
                        pass

                    now_after = ensure_utc(self._now())
                    if (now_after - last_flush).total_seconds() >= self._flush_interval:
                        total_written += self.flush_buffer()
                        last_flush = now_after

            except (ConnectionError, OSError, websockets.WebSocketException) as exc:
                had_disconnect = True
                total_written += self.flush_buffer()
                logger.warning(
                    "live_stream_disconnected",
                    attempt=attempt + 1,
                    error=str(exc),
                )
                delay = min(self._reconnect_base_delay * (2**attempt), 30.0)
                attempt += 1
                if max_sessions is None or sessions < max_sessions:
                    await self._sleep(delay)
            finally:
                total_written += self.flush_buffer()
                if ws is not None:
                    await ws.close()

        return total_written
