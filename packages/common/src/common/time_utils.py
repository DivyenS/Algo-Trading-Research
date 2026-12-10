"""Timezone-aware UTC and America/New_York time conversion helpers."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
DAILY_BAR_NY_CLOSE_TIME = time(16, 0, 0)


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(tz=UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Validate that ``dt`` is timezone-aware and convert it to UTC.

    Raises:
        ValueError: If ``dt`` is timezone-naive.
    """
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"Expected timezone-aware datetime, got naive datetime: {dt!r}")
    return dt.astimezone(UTC)


def to_ny(dt: datetime) -> datetime:
    """Convert a timezone-aware datetime to ``America/New_York``."""
    return ensure_utc(dt).astimezone(NY_TZ)


def parse_date(value: date | datetime | str) -> date:
    """Parse a date, datetime, or ISO ``YYYY-MM-DD`` string into a ``date``."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def parse_utc(value: datetime | str) -> datetime:
    """Parse a timezone-aware datetime or ISO 8601 string (including 'Z') to UTC."""
    if isinstance(value, datetime):
        return ensure_utc(value)
    normalized = value.replace("Z", "+00:00") if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    return ensure_utc(parsed)


def daily_bar_ts(session_date: date | str) -> datetime:
    """Return the canonical daily-bar timestamp: 16:00 America/New_York in UTC.

    Daily bars always use the session date at 16:00 America/New_York
    converted to UTC, properly handling EST/EDT transitions.
    """
    d = parse_date(session_date)
    ny_close = datetime.combine(d, DAILY_BAR_NY_CLOSE_TIME, tzinfo=NY_TZ)
    return ny_close.astimezone(UTC)
