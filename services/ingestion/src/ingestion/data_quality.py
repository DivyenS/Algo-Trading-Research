"""Data-quality checks run after each daily ingestion update."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Literal

import httpx
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from common.calendar import trading_days
from common.db import session_scope
from common.logging import get_logger
from common.models import Alert, DataQualityCheck
from common.time_utils import NY_TZ, ensure_utc, utc_now

logger = get_logger("ingestion.data_quality")


@dataclass(frozen=True, slots=True)
class DQFinding:
    """Single data-quality finding persisted to ``data_quality_checks``."""

    check_name: str
    symbol: str | None
    severity: Literal["info", "warning", "error"]
    details: dict[str, Any]


def _bar_ny_date_series(df: pd.DataFrame) -> pd.Series:  # type: ignore[type-arg]
    ts = pd.to_datetime(df["ts"], utc=True)
    return ts.dt.tz_convert(NY_TZ).dt.date


def check_missing_sessions(
    bars_df: pd.DataFrame,
    *,
    expected_dates: Sequence[date],
    error_threshold: int = 5,
) -> list[DQFinding]:
    """Check each symbol for missing XNYS trading sessions within its observed span."""
    if bars_df.empty or not expected_dates:
        return []

    expected_set = set(expected_dates)
    max_expected = max(expected_dates)
    findings: list[DQFinding] = []

    work = bars_df[["symbol", "ts"]].copy()
    work["session_date"] = _bar_ny_date_series(work)

    for sym, grp in work.groupby("symbol"):
        present = set(grp["session_date"])
        first_seen = min(present)
        required = {d for d in expected_set if first_seen <= d <= max_expected}
        missing = sorted(required - present)
        if missing:
            severity: Literal["warning", "error"] = (
                "error" if len(missing) > error_threshold else "warning"
            )
            findings.append(
                DQFinding(
                    check_name="missing_sessions",
                    symbol=str(sym),
                    severity=severity,
                    details={
                        "missing_count": len(missing),
                        "sample_dates": [d.isoformat() for d in missing[:10]],
                    },
                )
            )
    return findings


def check_duplicate_keys(bars_df: pd.DataFrame) -> list[DQFinding]:
    """Flag duplicate ``(symbol, ts)`` keys."""
    if bars_df.empty:
        return []

    dupes = bars_df[bars_df.duplicated(subset=["symbol", "ts"], keep=False)]
    if dupes.empty:
        return []

    findings: list[DQFinding] = []
    for sym, grp in dupes.groupby("symbol"):
        findings.append(
            DQFinding(
                check_name="duplicate_keys",
                symbol=str(sym),
                severity="error",
                details={"duplicate_rows": len(grp)},
            )
        )
    return findings


def check_invalid_ohlc(bars_df: pd.DataFrame) -> list[DQFinding]:
    """Flag non-positive prices, ``high < low``, OHLC envelope violations, or negative volume."""
    if bars_df.empty:
        return []

    bad_mask = (
        (bars_df["open"] <= 0)
        | (bars_df["high"] <= 0)
        | (bars_df["low"] <= 0)
        | (bars_df["close"] <= 0)
        | (bars_df["high"] < bars_df["low"])
        | (bars_df["high"] < bars_df["open"])
        | (bars_df["high"] < bars_df["close"])
        | (bars_df["low"] > bars_df["open"])
        | (bars_df["low"] > bars_df["close"])
        | (bars_df["volume"] < 0)
    )
    bad = bars_df[bad_mask]
    if bad.empty:
        return []

    findings: list[DQFinding] = []
    for sym, grp in bad.groupby("symbol"):
        findings.append(
            DQFinding(
                check_name="invalid_ohlc",
                symbol=str(sym),
                severity="error",
                details={
                    "bad_rows": len(grp),
                    "sample_ts": [str(t) for t in grp["ts"].head(5).tolist()],
                },
            )
        )
    return findings


def check_extreme_returns_without_ca(
    bars_df: pd.DataFrame,
    corporate_actions_df: pd.DataFrame,
    *,
    threshold: float = 0.50,
) -> list[DQFinding]:
    """Flag ``|daily return| > 50%`` when no corporate action exists on that ``(symbol, date)``."""
    if bars_df.empty:
        return []

    ca_keys: set[tuple[str, date]] = set()
    if not corporate_actions_df.empty:
        for row in corporate_actions_df.to_dict(orient="records"):
            sym = str(row["symbol"]).upper()
            ex_d = row["ex_date"]
            if isinstance(ex_d, pd.Timestamp):
                ex_d = ex_d.date()
            elif isinstance(ex_d, str):
                ex_d = date.fromisoformat(ex_d[:10])
            ca_keys.add((sym, ex_d))

    work = bars_df[["symbol", "ts", "close"]].sort_values(["symbol", "ts"]).copy()
    work["session_date"] = _bar_ny_date_series(work)
    work["ret"] = work.groupby("symbol")["close"].pct_change()

    extreme = work[work["ret"].abs() > threshold]
    findings: list[DQFinding] = []
    for row in extreme.to_dict(orient="records"):
        sym = str(row["symbol"]).upper()
        s_date: date = row["session_date"]
        if (sym, s_date) not in ca_keys:
            findings.append(
                DQFinding(
                    check_name="extreme_return_no_ca",
                    symbol=sym,
                    severity="error",
                    details={
                        "session_date": s_date.isoformat(),
                        "return": round(float(row["ret"]), 6),
                        "threshold": threshold,
                    },
                )
            )
    return findings


def check_stale_symbols(
    bars_df: pd.DataFrame,
    *,
    expected_symbols: Sequence[str],
    as_of_date: date,
    max_stale_sessions: int = 2,
) -> list[DQFinding]:
    """Flag active symbols whose latest bar is more than ``max_stale_sessions`` behind."""
    if not expected_symbols:
        return []

    recent_sessions = trading_days(as_of_date - timedelta(days=21), as_of_date)
    if not recent_sessions:
        return []

    latest_by_sym: dict[str, date] = {}
    if not bars_df.empty:
        work = bars_df[["symbol", "ts"]].copy()
        work["session_date"] = _bar_ny_date_series(work)
        for sym, grp in work.groupby("symbol"):
            latest_by_sym[str(sym).upper()] = max(grp["session_date"])

    latest_expected = recent_sessions[-1]
    findings: list[DQFinding] = []
    for raw_sym in expected_symbols:
        sym = raw_sym.strip().upper()
        last_seen = latest_by_sym.get(sym)
        if last_seen is None:
            findings.append(
                DQFinding(
                    check_name="stale_symbol",
                    symbol=sym,
                    severity="error",
                    details={"last_session": None, "as_of_date": latest_expected.isoformat()},
                )
            )
            continue

        # Count XNYS sessions strictly after last_seen up to latest_expected
        missed = [d for d in recent_sessions if d > last_seen]
        if len(missed) > max_stale_sessions:
            findings.append(
                DQFinding(
                    check_name="stale_symbol",
                    symbol=sym,
                    severity="error",
                    details={
                        "last_session": last_seen.isoformat(),
                        "as_of_date": latest_expected.isoformat(),
                        "stale_sessions": len(missed),
                    },
                )
            )
    return findings


def check_volume_spikes(
    bars_df: pd.DataFrame,
    *,
    window: int = 20,
    multiplier: float = 10.0,
) -> list[DQFinding]:
    """Flag sessions with ``volume > 10x`` its strictly past 20-day rolling median."""
    if bars_df.empty:
        return []

    work = bars_df[["symbol", "ts", "volume"]].sort_values(["symbol", "ts"]).copy()
    work["session_date"] = _bar_ny_date_series(work)
    work["med20"] = work.groupby("symbol")["volume"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=window).median()
    )

    spikes = work[(work["med20"] > 0) & (work["volume"] > multiplier * work["med20"])]
    findings: list[DQFinding] = []
    for row in spikes.to_dict(orient="records"):
        vol = float(row["volume"])
        med = float(row["med20"])
        findings.append(
            DQFinding(
                check_name="volume_spike",
                symbol=str(row["symbol"]).upper(),
                severity="warning",
                details={
                    "session_date": row["session_date"].isoformat(),
                    "volume": int(vol),
                    "median_20d": round(med, 2),
                    "ratio": round(vol / med, 2),
                },
            )
        )
    return findings


def evaluate_data_quality(
    bars_df: pd.DataFrame,
    corporate_actions_df: pd.DataFrame,
    *,
    expected_symbols: Sequence[str],
    as_of_date: date,
    start_date: date | None = None,
) -> list[DQFinding]:
    """Run all six data-quality checks and return combined findings."""
    lookback_start = start_date or (as_of_date - timedelta(days=45))
    expected_dates = trading_days(lookback_start, as_of_date)

    findings: list[DQFinding] = []
    findings.extend(check_missing_sessions(bars_df, expected_dates=expected_dates))
    findings.extend(check_duplicate_keys(bars_df))
    findings.extend(check_invalid_ohlc(bars_df))
    findings.extend(check_extreme_returns_without_ca(bars_df, corporate_actions_df))
    findings.extend(
        check_stale_symbols(bars_df, expected_symbols=expected_symbols, as_of_date=as_of_date)
    )
    findings.extend(check_volume_spikes(bars_df))
    return findings


def persist_dq_findings(
    session: Session,
    findings: Sequence[DQFinding],
    *,
    ts: datetime | None = None,
    alert_webhook_url: str = "",
) -> int:
    """Persist DQ findings to ``data_quality_checks`` and raise ``alerts`` for errors."""
    now = ensure_utc(ts) if ts is not None else utc_now()
    if not findings:
        session.add(
            DataQualityCheck(
                ts=now,
                check_name="daily_dq_summary",
                symbol=None,
                severity="info",
                details={"status": "all_checks_passed", "errors": 0, "warnings": 0},
            )
        )
        return 1

    error_messages: list[str] = []
    for f in findings:
        session.add(
            DataQualityCheck(
                ts=now,
                check_name=f.check_name,
                symbol=f.symbol,
                severity=f.severity,
                details=f.details,
            )
        )
        if f.severity == "error":
            msg = f"DQ error [{f.check_name}] symbol={f.symbol or '*'}: {f.details}"
            error_messages.append(msg)
            session.add(
                Alert(
                    ts=now,
                    source="ingestion.data_quality",
                    severity="error",
                    message=msg,
                    acknowledged=False,
                )
            )

    if error_messages and alert_webhook_url:
        try:
            httpx.post(
                alert_webhook_url,
                json={"content": "\n".join(error_messages[:10])},
                timeout=5.0,
            )
        except Exception as exc:
            logger.warning("dq_alert_webhook_failed", error=str(exc))

    return len(findings)


def run_data_quality_checks_from_db(
    session_factory: sessionmaker[Session],
    *,
    as_of_date: date,
    expected_symbols: Sequence[str],
    lookback_days: int = 60,
    alert_webhook_url: str = "",
) -> list[DQFinding]:
    """Query recent ``bars_daily`` and ``corporate_actions``, run DQ checks, and persist results."""
    start_d = as_of_date - timedelta(days=lookback_days)
    sym_list = [s.strip().upper() for s in expected_symbols]

    with session_scope(session_factory) as session:
        bar_rows = (
            session.execute(
                text(
                    "SELECT symbol, ts, open, high, low, close, volume "
                    "FROM bars_daily "
                    "WHERE symbol = ANY(:syms) AND ts >= :start_ts "
                    "ORDER BY symbol, ts"
                ),
                {"syms": sym_list, "start_ts": start_d.isoformat()},
            )
            .mappings()
            .all()
        )
        ca_rows = (
            session.execute(
                text(
                    "SELECT symbol, ex_date, action_type, ratio, cash_amount "
                    "FROM corporate_actions "
                    "WHERE symbol = ANY(:syms) AND ex_date >= :start_d"
                ),
                {"syms": sym_list, "start_d": start_d},
            )
            .mappings()
            .all()
        )

    bars_df = (
        pd.DataFrame(bar_rows)
        if bar_rows
        else pd.DataFrame(columns=["symbol", "ts", "open", "high", "low", "close", "volume"])
    )
    ca_df = (
        pd.DataFrame(ca_rows)
        if ca_rows
        else pd.DataFrame(columns=["symbol", "ex_date", "action_type", "ratio", "cash_amount"])
    )

    findings = evaluate_data_quality(
        bars_df,
        ca_df,
        expected_symbols=sym_list,
        as_of_date=as_of_date,
        start_date=start_d,
    )

    with session_scope(session_factory) as session:
        persist_dq_findings(session, findings, alert_webhook_url=alert_webhook_url)

    errors = sum(1 for f in findings if f.severity == "error")
    warnings = sum(1 for f in findings if f.severity == "warning")
    logger.info(
        "data_quality_run_complete",
        as_of_date=as_of_date.isoformat(),
        findings=len(findings),
        errors=errors,
        warnings=warnings,
    )
    return findings
