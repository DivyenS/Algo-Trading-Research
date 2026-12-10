"""Unit and integration tests for daily update, live stream recovery, heartbeat."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from sqlalchemy import Engine, text

from common.db import create_db_engine, create_session_factory
from common.settings import BaseAppSettings
from ingestion.alpaca_client import AlpacaMarketDataClient
from ingestion.daily_update import run_daily_update
from ingestion.live_stream import LiveMinuteBarStream, is_market_open
from ingestion.scheduler import create_ingestion_scheduler, record_heartbeat
from ingestion.settings import IngestionSettings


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


@pytest.mark.unit
def test_daily_update_is_noop_on_holiday() -> None:
    """Holiday date skips API calls completely."""
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, text="should never be called")

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AlpacaMarketDataClient("key", "secret", http_client=http, sleep=lambda _: None)
    try:
        # 2024-07-04 is Independence Day (NYSE holiday)
        result = run_daily_update(
            None,  # type: ignore[arg-type]
            client,
            target_date=date(2024, 7, 4),
            symbols=["SPY"],
        )
    finally:
        http.close()

    assert result.skipped_holiday is True
    assert result.bars_upserted == 0
    assert calls == 0


@pytest.mark.unit
def test_live_stream_enforces_30_symbol_limit_and_market_hours() -> None:
    """free-plan IEX WebSocket rejects > 30 symbols and enforces market hours."""
    http = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})))
    client = AlpacaMarketDataClient("key", "secret", http_client=http, sleep=lambda _: None)
    try:
        too_many = [f"SYM{i}" for i in range(31)]
        with pytest.raises(ValueError, match="at most 30 symbols"):
            LiveMinuteBarStream(None, client, "k", "s", too_many)  # type: ignore[arg-type]
    finally:
        http.close()

    # 2024-06-10 10:00 NY (14:00 UTC) -> open; 2024-07-04 14:00 UTC (holiday) -> closed
    assert is_market_open(datetime(2024, 6, 10, 14, 0, tzinfo=UTC)) is True
    assert is_market_open(datetime(2024, 6, 10, 21, 0, tzinfo=UTC)) is False
    assert is_market_open(datetime(2024, 7, 4, 14, 0, tzinfo=UTC)) is False
    # Early close 2024-11-29 closes at 13:00 NY (18:00 UTC) -> 18:30 UTC is closed
    assert is_market_open(datetime(2024, 11, 29, 17, 30, tzinfo=UTC)) is True
    assert is_market_open(datetime(2024, 11, 29, 18, 30, tzinfo=UTC)) is False


@pytest.mark.unit
def test_scheduler_registers_1700_ny_and_heartbeat_jobs() -> None:
    """APScheduler configures the 17:00 NY daily SIP job and 60s heartbeat job."""
    cfg = IngestionSettings(_env_file=None)  # type: ignore[call-arg]
    scheduler = create_ingestion_scheduler(cfg, None)  # type: ignore[arg-type]
    job_ids = {j.id for j in scheduler.get_jobs()}
    assert "daily_sip_update_1700_ny" in job_ids
    assert "ingestion_heartbeat" in job_ids


@pytest.mark.integration
def test_daily_update_ingests_session_and_writes_dq_and_alerts(db_engine: Engine) -> None:
    """Manual trigger ingests latest session and persists DQ findings."""
    sym = "_TEST_DU"
    target = date(2024, 6, 10)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/stocks/bars":
            return httpx.Response(
                200,
                json={
                    "bars": {
                        sym: [
                            {
                                "t": "2024-06-10T04:00:00Z",
                                "o": 100.0,
                                "h": 102.0,
                                "l": 99.0,
                                "c": 101.0,
                                "v": 500_000,
                                "n": 1000,
                                "vw": 100.5,
                            }
                        ]
                    },
                    "next_page_token": None,
                },
            )
        return httpx.Response(200, json={"corporate_actions": {}, "next_page_token": None})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AlpacaMarketDataClient(
        "key",
        "secret",
        http_client=http,
        sleep=lambda _: None,
        now_fn=lambda: datetime(2024, 6, 10, 21, 0, tzinfo=UTC),
    )
    factory = create_session_factory(db_engine)
    try:
        res = run_daily_update(
            factory,
            client,
            target_date=target,
            symbols=[sym],
            feed="sip",
            run_dq=True,
        )
        assert res.skipped_holiday is False
        assert res.bars_upserted == 1
        assert res.dq_errors_count == 0

        with db_engine.connect() as conn:
            bar_cnt = conn.execute(
                text("SELECT count(*) FROM bars_daily WHERE symbol = :s"), {"s": sym}
            ).scalar_one()
            dq_cnt = conn.execute(
                text(
                    "SELECT count(*) FROM data_quality_checks WHERE check_name = 'daily_dq_summary'"
                )
            ).scalar_one()
            assert bar_cnt == 1
            assert dq_cnt >= 1
    finally:
        http.close()
        with db_engine.begin() as conn:
            conn.execute(text("DELETE FROM bars_daily WHERE symbol = :s"), {"s": sym})
            conn.execute(
                text(
                    "DELETE FROM data_quality_checks "
                    "WHERE symbol = :s OR check_name = 'daily_dq_summary'"
                ),
                {"s": sym},
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_stream_simulated_disconnect_recovers_all_missing_minutes(
    db_engine: Engine,
) -> None:
    """Simulated WebSocket disconnect REST-backfills gap with zero missing minutes."""
    sym = "_TEST_WS"
    base = datetime(2024, 6, 10, 14, 0, tzinfo=UTC)  # 10:00 NY (market open)
    clock = [base]

    def _ws_bar(minute_offset: int) -> str:
        t = (base + timedelta(minutes=minute_offset)).strftime("%Y-%m-%dT%H:%M:%SZ")
        return json.dumps(
            [
                {
                    "T": "b",
                    "S": sym,
                    "o": 100.0 + minute_offset,
                    "h": 101.0 + minute_offset,
                    "l": 99.5 + minute_offset,
                    "c": 100.5 + minute_offset,
                    "v": 1000,
                    "n": 10,
                    "vw": 100.25 + minute_offset,
                    "t": t,
                }
            ]
        )

    class _FakeWS:
        def __init__(self, script: list[str | Exception]) -> None:
            self._script = list(script)
            self.sent: list[str] = []

        async def send(self, data: str) -> None:
            self.sent.append(data)

        async def recv(self) -> str:
            if not self._script:
                raise ConnectionError("end of test stream")
            item = self._script.pop(0)
            clock[0] = clock[0] + timedelta(seconds=10)
            if isinstance(item, Exception):
                # Advance clock across a 3-minute outage before reconnect (minutes 2, 3, 4 missed)
                clock[0] = base + timedelta(minutes=5)
                raise item
            return item

        async def close(self) -> None:
            return None

    # Session 1 streams minutes 0 & 1, then drops!
    # Session 2 reconnects at minute 5 -> REST fills minutes 2, 3, 4 -> streams minute 5!
    sessions_ws = [
        _FakeWS([_ws_bar(0), _ws_bar(1), ConnectionError("simulated disconnect")]),
        _FakeWS([_ws_bar(5)]),
    ]

    async def fake_connect(_url: str) -> _FakeWS:
        return sessions_ws.pop(0)

    def rest_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["feed"] == "iex"
        gap_bars = [
            {
                "t": (base + timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "o": 100.0 + m,
                "h": 101.0 + m,
                "l": 99.5 + m,
                "c": 100.5 + m,
                "v": 1000,
                "n": 10,
                "vw": 100.25 + m,
            }
            for m in (2, 3, 4)
        ]
        return httpx.Response(200, json={"bars": {sym: gap_bars}, "next_page_token": None})

    http = httpx.Client(transport=httpx.MockTransport(rest_handler))
    rest_client = AlpacaMarketDataClient("key", "secret", http_client=http, sleep=lambda _: None)
    factory = create_session_factory(db_engine)

    async def no_sleep(_s: float) -> None:
        return None

    stream = LiveMinuteBarStream(
        factory,
        rest_client,
        "key",
        "secret",
        [sym],
        flush_interval_seconds=0.05,
        ws_connect=fake_connect,
        now_fn=lambda: clock[0],
        sleep_fn=no_sleep,
    )

    try:
        written = await stream.run(max_sessions=2)
        assert written >= 6

        with db_engine.connect() as conn:
            stored_ts = list(
                conn.execute(
                    text("SELECT ts FROM bars_minute WHERE symbol = :s ORDER BY ts ASC"),
                    {"s": sym},
                ).scalars()
            )
        expected_ts = [base + timedelta(minutes=m) for m in range(6)]
        assert stored_ts == expected_ts
    finally:
        http.close()
        with db_engine.begin() as conn:
            conn.execute(text("DELETE FROM bars_minute WHERE symbol = :s"), {"s": sym})


@pytest.mark.integration
def test_heartbeat_writes_visible_row_in_db(db_engine: Engine) -> None:
    """Heartbeat writes to service_heartbeats and is visible in the DB."""
    factory = create_session_factory(db_engine)
    svc = "_test_ingestion_hb"
    try:
        record_heartbeat(factory, service=svc, status="ok", details={"check": "m2.8"})
        with db_engine.connect() as conn:
            row = (
                conn.execute(
                    text("SELECT status, details FROM service_heartbeats WHERE service = :s"),
                    {"s": svc},
                )
                .mappings()
                .one()
            )
        assert row["status"] == "ok"
        assert row["details"] == {"check": "m2.8"}
    finally:
        with db_engine.begin() as conn:
            conn.execute(text("DELETE FROM service_heartbeats WHERE service = :s"), {"s": svc})
