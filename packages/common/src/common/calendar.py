"""NYSE (XNYS) market calendar helpers backed by ``exchange_calendars``."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd

from common.time_utils import NY_TZ, UTC, ensure_utc, parse_date, to_ny

STANDARD_CLOSE_NY = time(16, 0, 0)
_NEXT_OPEN_SEARCH_DAYS = 14


@lru_cache(maxsize=1)
def get_xnys_calendar() -> xcals.ExchangeCalendar:
    """Return a cached XNYS (New York Stock Exchange) calendar instance."""
    return xcals.get_calendar("XNYS")


def _to_session_label(d: date | str) -> pd.Timestamp:
    parsed = parse_date(d)
    return pd.Timestamp(parsed.isoformat())


def is_trading_day(d: date | str) -> bool:
    """Return True if ``d`` is an XNYS trading session."""
    cal = get_xnys_calendar()
    return bool(cal.is_session(_to_session_label(d)))


def trading_days(start: date | str, end: date | str) -> list[date]:
    """Return all XNYS trading dates in the inclusive range ``[start, end]``."""
    start_d = parse_date(start)
    end_d = parse_date(end)
    if end_d < start_d:
        raise ValueError(f"end ({end_d}) must be on or after start ({start_d})")
    cal = get_xnys_calendar()
    sessions = cal.sessions_in_range(_to_session_label(start_d), _to_session_label(end_d))
    return [ts.date() for ts in sessions]


def session_open_close(d: date | str) -> tuple[datetime, datetime]:
    """Return ``(open_utc, close_utc)`` for an XNYS trading date.

    Handles standard sessions (09:30-16:00 NY) as well as early closes
    (e.g., 09:30-13:00 NY on the day after Thanksgiving or July 3).

    Raises:
        ValueError: If ``d`` is not an XNYS trading day (weekend or holiday).
    """
    label = _to_session_label(d)
    cal = get_xnys_calendar()
    if not cal.is_session(label):
        raise ValueError(f"{parse_date(d).isoformat()} is not an XNYS trading day")

    open_ts = cal.session_open(label)
    close_ts = cal.session_close(label)
    open_dt = open_ts.to_pydatetime().astimezone(UTC)
    close_dt = close_ts.to_pydatetime().astimezone(UTC)
    return open_dt, close_dt


def is_early_close(d: date | str) -> bool:
    """Return True if ``d`` is a trading day that closes before 16:00 New York time.

    Returns False for weekends and holidays.
    """
    if not is_trading_day(d):
        return False
    _, close_utc = session_open_close(d)
    return close_utc.astimezone(NY_TZ).time() < STANDARD_CLOSE_NY


def next_open(ts: datetime, *, inclusive: bool = True) -> datetime:
    """Return the next XNYS session open in UTC at or after ``ts``.

    Execution timing:
    - If ``inclusive=True`` (default), a timestamp at or before 09:30 New York on a
      trading day ``d`` returns the open of ``d``; a timestamp strictly after 09:30 NY
      returns the open of the next trading day ``d+1``.
    - If ``inclusive=False``, always returns the first session open strictly after ``ts``.

    Raises:
        ValueError: If ``ts`` is timezone-naive.
    """
    ts_utc = ensure_utc(ts)
    start_d = to_ny(ts_utc).date()
    end_d = start_d + timedelta(days=_NEXT_OPEN_SEARCH_DAYS)

    for session_d in trading_days(start_d, end_d):
        open_utc, _ = session_open_close(session_d)
        if inclusive and open_utc >= ts_utc:
            return open_utc
        if not inclusive and open_utc > ts_utc:
            return open_utc

    raise RuntimeError(
        f"Could not find next XNYS session open within {_NEXT_OPEN_SEARCH_DAYS} days of {ts_utc}"
    )


def next_trading_day(d: date | str) -> date:
    """Return the first XNYS trading date strictly after ``d``."""
    base = parse_date(d)
    days = trading_days(base + timedelta(days=1), base + timedelta(days=_NEXT_OPEN_SEARCH_DAYS))
    if not days:
        raise RuntimeError(f"No XNYS trading day found after {base}")
    return days[0]


def previous_trading_day(d: date | str) -> date:
    """Return the most recent XNYS trading date strictly before ``d``."""
    base = parse_date(d)
    days = trading_days(base - timedelta(days=_NEXT_OPEN_SEARCH_DAYS), base - timedelta(days=1))
    if not days:
        raise RuntimeError(f"No XNYS trading day found before {base}")
    return days[-1]
