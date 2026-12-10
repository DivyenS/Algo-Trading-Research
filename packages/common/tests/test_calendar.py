"""Unit tests for XNYS calendar helpers."""

from datetime import UTC, date, datetime

import pytest

from common.calendar import (
    is_early_close,
    is_trading_day,
    next_open,
    next_trading_day,
    previous_trading_day,
    session_open_close,
    trading_days,
)
from common.time_utils import NY_TZ


@pytest.mark.unit
def test_trading_days_excludes_weekends_and_holiday() -> None:
    """Thanksgiving week 2024 has 4 trading days (Thu Nov 28 is a holiday)."""
    days = trading_days(date(2024, 11, 25), date(2024, 12, 1))
    assert days == [
        date(2024, 11, 25),
        date(2024, 11, 26),
        date(2024, 11, 27),
        date(2024, 11, 29),
    ]
    assert not is_trading_day(date(2024, 11, 28))  # Thanksgiving
    assert not is_trading_day(date(2024, 11, 30))  # Saturday
    assert is_trading_day("2024-11-29")


@pytest.mark.unit
def test_trading_days_rejects_inverted_range() -> None:
    """end < start raises ValueError."""
    with pytest.raises(ValueError, match="must be on or after"):
        trading_days(date(2024, 6, 10), date(2024, 6, 5))


@pytest.mark.unit
def test_session_open_close_regular_est_and_edt() -> None:
    """Regular NYSE sessions are 09:30-16:00 America/New_York in UTC."""
    # Winter (EST, UTC-5): 2024-01-16 (day after MLK Day)
    open_est, close_est = session_open_close(date(2024, 1, 16))
    assert open_est == datetime(2024, 1, 16, 14, 30, tzinfo=UTC)
    assert close_est == datetime(2024, 1, 16, 21, 0, tzinfo=UTC)
    assert not is_early_close(date(2024, 1, 16))

    # Summer (EDT, UTC-4): 2024-06-10
    open_edt, close_edt = session_open_close("2024-06-10")
    assert open_edt == datetime(2024, 6, 10, 13, 30, tzinfo=UTC)
    assert close_edt == datetime(2024, 6, 10, 20, 0, tzinfo=UTC)
    assert not is_early_close("2024-06-10")


@pytest.mark.unit
def test_session_open_close_early_close() -> None:
    """Early-close sessions close at 13:00 America/New_York."""
    # Day after Thanksgiving (EST, UTC-5): closes 13:00 NY = 18:00 UTC
    open_bf, close_bf = session_open_close(date(2024, 11, 29))
    assert open_bf == datetime(2024, 11, 29, 14, 30, tzinfo=UTC)
    assert close_bf == datetime(2024, 11, 29, 18, 0, tzinfo=UTC)
    assert close_bf.astimezone(NY_TZ).hour == 13
    assert is_early_close(date(2024, 11, 29))

    # Day before Independence Day (EDT, UTC-4): closes 13:00 NY = 17:00 UTC
    open_j3, close_j3 = session_open_close(date(2024, 7, 3))
    assert open_j3 == datetime(2024, 7, 3, 13, 30, tzinfo=UTC)
    assert close_j3 == datetime(2024, 7, 3, 17, 0, tzinfo=UTC)
    assert is_early_close(date(2024, 7, 3))


@pytest.mark.unit
def test_session_open_close_holiday_and_weekend_raise() -> None:
    """Requesting session bounds on a holiday or weekend raises ValueError."""
    with pytest.raises(ValueError, match="not an XNYS trading day"):
        session_open_close(date(2024, 7, 4))  # Independence Day
    with pytest.raises(ValueError, match="not an XNYS trading day"):
        session_open_close(date(2024, 6, 15))  # Saturday
    assert not is_early_close(date(2024, 7, 4))


@pytest.mark.unit
def test_next_open_boundary_and_holiday_cases() -> None:
    """next_open respects 09:30 NY boundary, weekends, holidays, and DST transitions."""
    # Before open on a trading day (08:00 NY = 12:00 UTC in EDT) -> same day open
    assert next_open(datetime(2024, 6, 10, 12, 0, tzinfo=UTC)) == datetime(
        2024, 6, 10, 13, 30, tzinfo=UTC
    )

    # Exactly at open (09:30 NY = 13:30 UTC)
    at_open = datetime(2024, 6, 10, 13, 30, tzinfo=UTC)
    assert next_open(at_open, inclusive=True) == datetime(2024, 6, 10, 13, 30, tzinfo=UTC)
    assert next_open(at_open, inclusive=False) == datetime(2024, 6, 11, 13, 30, tzinfo=UTC)

    # One second after open -> next trading day open
    assert next_open(datetime(2024, 6, 10, 13, 30, 1, tzinfo=UTC)) == datetime(
        2024, 6, 11, 13, 30, tzinfo=UTC
    )

    # Close on Wednesday before Thanksgiving -> skips Thursday holiday to Friday open
    wed_close = datetime(2024, 11, 27, 21, 0, tzinfo=UTC)
    assert next_open(wed_close) == datetime(2024, 11, 29, 14, 30, tzinfo=UTC)

    # Across DST spring-forward weekend (2024-03-08 EST -> 2024-03-11 EDT)
    fri_est_close = datetime(2024, 3, 8, 21, 0, tzinfo=UTC)
    assert next_open(fri_est_close) == datetime(2024, 3, 11, 13, 30, tzinfo=UTC)

    # Late UTC on Sunday night (2024-06-10 02:00 UTC = Sunday 22:00 NY) -> Monday open
    assert next_open(datetime(2024, 6, 10, 2, 0, tzinfo=UTC)) == datetime(
        2024, 6, 10, 13, 30, tzinfo=UTC
    )


@pytest.mark.unit
def test_next_open_rejects_naive_datetime() -> None:
    """Naive datetimes are rejected to prevent timezone bugs."""
    with pytest.raises(ValueError, match="timezone-aware"):
        next_open(datetime(2024, 6, 10, 14, 0))


@pytest.mark.unit
def test_next_and_previous_trading_day_across_holiday() -> None:
    """next_trading_day and previous_trading_day skip holidays and weekends."""
    assert next_trading_day(date(2024, 11, 27)) == date(2024, 11, 29)
    assert previous_trading_day(date(2024, 11, 29)) == date(2024, 11, 27)
    assert next_trading_day(date(2024, 6, 14)) == date(2024, 6, 17)
    assert previous_trading_day(date(2024, 6, 17)) == date(2024, 6, 14)
