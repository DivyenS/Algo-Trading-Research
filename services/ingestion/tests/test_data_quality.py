"""Unit tests for all 6 data-quality checks using crafted bad and clean datasets."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from ingestion.data_quality import (
    check_duplicate_keys,
    check_extreme_returns_without_ca,
    check_invalid_ohlc,
    check_missing_sessions,
    check_stale_symbols,
    check_volume_spikes,
    evaluate_data_quality,
)


def _make_clean_bars(symbol: str, dates: list[date], *, base_price: float = 100.0) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(dates):
        p = base_price + i * 0.5
        rows.append(
            {
                "symbol": symbol,
                "ts": daily_bar_ts(d),
                "open": p,
                "high": p + 1.0,
                "low": p - 1.0,
                "close": p + 0.2,
                "volume": 1_000_000,
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_clean_data_passes_all_six_dq_checks() -> None:
    """Clean daily bars covering every trading day produce zero DQ findings."""
    sessions = trading_days(date(2024, 5, 1), date(2024, 6, 14))
    df = _make_clean_bars("AAPL", sessions)
    empty_ca = pd.DataFrame(columns=["symbol", "ex_date", "action_type"])

    findings = evaluate_data_quality(
        df,
        empty_ca,
        expected_symbols=["AAPL"],
        as_of_date=date(2024, 6, 14),
        start_date=date(2024, 5, 1),
    )
    assert findings == []


@pytest.mark.unit
def test_check_missing_sessions_flags_gap() -> None:
    """Missing XNYS trading day triggers missing_sessions finding."""
    sessions = trading_days(date(2024, 6, 3), date(2024, 6, 14))
    # Drop one middle trading session
    gapped = [d for i, d in enumerate(sessions) if i != 3]
    df = _make_clean_bars("AAPL", gapped)

    findings = check_missing_sessions(df, expected_dates=sessions)
    assert len(findings) == 1
    assert findings[0].check_name == "missing_sessions"
    assert findings[0].symbol == "AAPL"
    assert findings[0].details["missing_count"] == 1


@pytest.mark.unit
def test_check_duplicate_keys_flags_duplicates() -> None:
    """Duplicate (symbol, ts) rows trigger duplicate_keys error."""
    sessions = trading_days(date(2024, 6, 3), date(2024, 6, 7))
    df = _make_clean_bars("MSFT", sessions)
    df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    findings = check_duplicate_keys(df_dup)
    assert len(findings) == 1
    assert findings[0].check_name == "duplicate_keys"
    assert findings[0].severity == "error"
    assert findings[0].symbol == "MSFT"


@pytest.mark.unit
def test_check_invalid_ohlc_flags_non_positive_and_high_lt_low() -> None:
    """Non-positive price or high < low triggers invalid_ohlc error."""
    sessions = trading_days(date(2024, 6, 3), date(2024, 6, 7))
    df = _make_clean_bars("NVDA", sessions)
    df.loc[0, "low"] = -1.0  # non-positive
    df.loc[1, "high"] = df.loc[1, "low"] - 5.0  # high < low

    findings = check_invalid_ohlc(df)
    assert len(findings) == 1
    assert findings[0].check_name == "invalid_ohlc"
    assert findings[0].severity == "error"
    assert findings[0].details["bad_rows"] == 2


@pytest.mark.unit
def test_check_extreme_returns_flags_only_when_no_corporate_action() -> None:
    """|daily return| > 50% is flagged without a corporate action, and cleared with one."""
    sessions = [date(2024, 6, 7), date(2024, 6, 10)]
    df = _make_clean_bars("NVDA", sessions, base_price=1000.0)
    df.loc[1, "close"] = 100.0  # -90% raw drop (10:1 split)

    no_ca = pd.DataFrame(columns=["symbol", "ex_date", "action_type"])
    findings_no_ca = check_extreme_returns_without_ca(df, no_ca)
    assert len(findings_no_ca) == 1
    assert findings_no_ca[0].check_name == "extreme_return_no_ca"
    assert findings_no_ca[0].severity == "error"

    with_ca = pd.DataFrame(
        {"symbol": ["NVDA"], "ex_date": [date(2024, 6, 10)], "action_type": ["split"]}
    )
    findings_with_ca = check_extreme_returns_without_ca(df, with_ca)
    assert findings_with_ca == []


@pytest.mark.unit
def test_check_stale_symbols_flags_over_two_sessions_behind() -> None:
    """Symbols stale more than 2 XNYS trading sessions behind as_of_date trigger error."""
    # June 10, 11, 12, 13, 14 are 5 consecutive trading days
    df_fresh = _make_clean_bars("FRESH", [date(2024, 6, 13)])  # 1 session behind June 14 -> OK
    df_stale = _make_clean_bars("STALE", [date(2024, 6, 10)])  # 4 sessions behind June 14 -> error
    df = pd.concat([df_fresh, df_stale], ignore_index=True)

    findings = check_stale_symbols(
        df,
        expected_symbols=["FRESH", "STALE", "MISSING"],
        as_of_date=date(2024, 6, 14),
    )
    flagged = {f.symbol: f for f in findings}
    assert "FRESH" not in flagged
    assert "STALE" in flagged and flagged["STALE"].severity == "error"
    assert "MISSING" in flagged and flagged["MISSING"].severity == "error"


@pytest.mark.unit
def test_check_volume_spikes_flags_over_10x_past_20d_median() -> None:
    """Volume exceeding 10x its strictly past 20-day median triggers volume_spike warning."""
    sessions = trading_days(date(2024, 5, 1), date(2024, 6, 14))
    df = _make_clean_bars("SPY", sessions)
    df.loc[len(df) - 1, "volume"] = 15_000_000  # 15x median of 1,000,000

    findings = check_volume_spikes(df)
    assert len(findings) == 1
    assert findings[0].check_name == "volume_spike"
    assert findings[0].severity == "warning"
    assert findings[0].symbol == "SPY"
    assert findings[0].details["ratio"] == pytest.approx(15.0)
