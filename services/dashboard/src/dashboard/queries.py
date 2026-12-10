"""Read-only PostgreSQL query layer for Streamlit Dashboard v1.

Every query runs over a SQLAlchemy engine authenticated as the ``readonly`` role.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from common.db import create_db_engine
from dashboard.settings import DashboardSettings

_RUNS_SUBPATH_RE = re.compile(r"runs[/\\]([0-9a-fA-F-]+)[/\\]([^/\\]+)$")


@dataclass(frozen=True, slots=True)
class BacktestDetail:
    """Loaded metadata, metrics, and equity series for one stored backtest run."""

    run_id: str
    strategy: str
    status: str
    start: pd.Timestamp
    end: pd.Timestamp
    git_hash: str
    feature_set_version: int
    seed: int
    created_at: pd.Timestamp
    params: dict[str, Any]
    cost_config: dict[str, Any]
    metrics: dict[str, Any]
    equity_df: pd.DataFrame
    trades_path: str | None


def create_readonly_engine(settings: DashboardSettings) -> Engine:
    """Create a SQLAlchemy engine connecting exclusively as the ``readonly`` DB role."""
    return create_db_engine(
        settings,
        user=settings.readonly_username,
        password=settings.readonly_password,
    )


def verify_db_role(engine: Engine) -> str:
    """Return ``current_user`` from PostgreSQL to verify least-privilege connectivity."""
    with engine.connect() as conn:
        val = conn.execute(text("SELECT current_user")).scalar_one()
    return str(val)


def resolve_trades_parquet_path(
    trades_path: str | None,
    *,
    reports_dir: Path | None = None,
) -> Path | None:
    """Resolve stored ``trades_path`` across host OS and Linux container mount points."""
    if not trades_path:
        return None
    direct = Path(trades_path)
    if direct.is_file():
        return direct

    # Handle Windows host path stored in DB when read inside Linux container (/app/reports/...)
    match = _RUNS_SUBPATH_RE.search(trades_path)
    if match is not None:
        run_id_part, filename = match.group(1), match.group(2)
        base = reports_dir or Path("reports")
        candidate = base / "runs" / run_id_part / filename
        if candidate.is_file():
            return candidate
        alt = Path("/app/reports") / "runs" / run_id_part / filename
        if alt.is_file():
            return alt
    return None


def load_trades_for_run(
    trades_path: str | None,
    *,
    reports_dir: Path | None = None,
) -> pd.DataFrame:
    """Load executed trades Parquet for a run if accessible on disk, else empty DataFrame."""
    resolved = resolve_trades_parquet_path(trades_path, reports_dir=reports_dir)
    if resolved is None:
        return pd.DataFrame()
    df = pd.read_parquet(resolved)
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def fetch_backtest_runs(engine: Engine, *, limit: int = 200) -> pd.DataFrame:
    """Fetch stored ``backtest_runs`` joined with ``backtest_results`` summary metrics."""
    query = text(
        """
        SELECT
            r.id::text AS run_id,
            r.strategy,
            r.status,
            r.start,
            r."end" AS end_ts,
            r.git_hash,
            r.feature_set_version,
            r.seed,
            r.created_at,
            r.params,
            res.metrics,
            res.trades_path
        FROM backtest_runs r
        LEFT JOIN backtest_results res ON res.run_id = r.id
        ORDER BY r.created_at DESC
        LIMIT :lim
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(query, {"lim": int(limit)}).mappings().all()

    cols = [
        "run_id",
        "strategy",
        "status",
        "start",
        "end",
        "git_hash",
        "feature_set_version",
        "seed",
        "created_at",
        "variant",
        "first_oos_date",
        "in_sample_tuned",
        "strategies_list",
        "params",
        "gross_cagr",
        "net_cagr",
        "net_vol",
        "net_sharpe",
        "net_sortino",
        "net_max_dd",
        "net_turnover",
        "avg_exposure",
        "beta_to_spy",
        "hit_rate",
        "n_trades",
        "dsr",
        "total_costs",
        "trades_path",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    for row in rows:
        params = dict(row["params"] or {}) if isinstance(row["params"], dict) else {}
        metrics = row["metrics"] if isinstance(row["metrics"], dict) else {}
        net = metrics.get("net", {}) if isinstance(metrics.get("net"), dict) else {}
        gross = metrics.get("gross", {}) if isinstance(metrics.get("gross"), dict) else {}
        costs = metrics.get("costs", {}) if isinstance(metrics.get("costs"), dict) else {}
        strats_raw = params.get("strategies")
        strats_str = (
            ",".join(str(s) for s in strats_raw)
            if isinstance(strats_raw, list) and strats_raw
            else ""
        )
        records.append(
            {
                "run_id": str(row["run_id"]),
                "strategy": str(row["strategy"]),
                "status": str(row["status"]),
                "start": pd.Timestamp(row["start"]),
                "end": pd.Timestamp(row["end_ts"]),
                "git_hash": str(row["git_hash"]),
                "feature_set_version": int(row["feature_set_version"]),
                "seed": int(row["seed"]),
                "created_at": pd.Timestamp(row["created_at"]),
                "variant": str(params.get("variant") or ""),
                "first_oos_date": str(params.get("first_oos_date") or ""),
                "in_sample_tuned": bool(params.get("in_sample_tuned", False)),
                "strategies_list": strats_str,
                "params": params,
                "gross_cagr": gross.get("cagr"),
                "net_cagr": net.get("cagr"),
                "net_vol": net.get("annualised_volatility"),
                "net_sharpe": net.get("sharpe"),
                "net_sortino": net.get("sortino"),
                "net_max_dd": net.get("max_drawdown"),
                "net_turnover": net.get("turnover"),
                "avg_exposure": net.get("avg_exposure"),
                "beta_to_spy": net.get("beta_to_spy"),
                "hit_rate": net.get("hit_rate"),
                "n_trades": net.get("n_trades"),
                "dsr": net.get("deflated_sharpe_ratio"),
                "total_costs": costs.get("total_costs"),
                "trades_path": row["trades_path"],
            }
        )
    return pd.DataFrame(records, columns=cols)


def select_latest_comparison_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Keep the latest completed run per distinct ``(strategy, variant, strategies_list)``."""
    if runs_df.empty:
        return runs_df.copy()
    completed = runs_df.loc[runs_df["status"] == "completed"].copy()
    if completed.empty:
        return completed
    for col in ("variant", "strategies_list"):
        if col not in completed.columns:
            completed[col] = ""
    return (
        completed.sort_values("created_at", ascending=False)
        .drop_duplicates(subset=["strategy", "variant", "strategies_list"], keep="first")
        .sort_values(["strategy", "variant", "strategies_list"])
        .reset_index(drop=True)
    )


def fetch_backtest_detail(engine: Engine, run_id: str) -> BacktestDetail | None:
    """Load full metrics, config, and equity/drawdown series for ``run_id``."""
    try:
        uid = uuid.UUID(str(run_id))
    except ValueError:
        return None

    query = text(
        """
        SELECT
            r.id::text AS run_id,
            r.strategy,
            r.status,
            r.start,
            r."end" AS end_ts,
            r.git_hash,
            r.feature_set_version,
            r.seed,
            r.created_at,
            r.params,
            r.cost_config,
            res.metrics,
            res.equity_curve,
            res.trades_path
        FROM backtest_runs r
        LEFT JOIN backtest_results res ON res.run_id = r.id
        WHERE r.id = :rid
        """
    )
    with engine.connect() as conn:
        row = conn.execute(query, {"rid": uid}).mappings().one_or_none()
    if row is None:
        return None

    eq_raw = row["equity_curve"] if isinstance(row["equity_curve"], dict) else {}
    ts_list = eq_raw.get("ts", [])
    if ts_list:
        eq_df = pd.DataFrame(
            {
                "ts": pd.to_datetime(ts_list, utc=True),
                "equity_net": eq_raw.get("equity_net", []),
                "equity_gross": eq_raw.get("equity_gross", []),
                "drawdown_net": eq_raw.get("drawdown_net", []),
                "gross_exposure": eq_raw.get("gross_exposure", []),
                "net_exposure": eq_raw.get("net_exposure", []),
            }
        ).set_index("ts")
    else:
        eq_df = pd.DataFrame(
            columns=["equity_net", "equity_gross", "drawdown_net", "gross_exposure", "net_exposure"]
        )

    return BacktestDetail(
        run_id=str(row["run_id"]),
        strategy=str(row["strategy"]),
        status=str(row["status"]),
        start=pd.Timestamp(row["start"]),
        end=pd.Timestamp(row["end_ts"]),
        git_hash=str(row["git_hash"]),
        feature_set_version=int(row["feature_set_version"]),
        seed=int(row["seed"]),
        created_at=pd.Timestamp(row["created_at"]),
        params=dict(row["params"] or {}),
        cost_config=dict(row["cost_config"] or {}),
        metrics=dict(row["metrics"] or {}),
        equity_df=eq_df,
        trades_path=str(row["trades_path"]) if row["trades_path"] else None,
    )


def fetch_market_data_overview(engine: Engine) -> dict[str, Any]:
    """Return high-level counts and date coverage across market data & feature tables."""
    with engine.connect() as conn:
        sec_cnt = conn.execute(
            text("SELECT count(*) FROM securities WHERE active = true")
        ).scalar_one()
        bars_row = (
            conn.execute(
                text(
                    "SELECT count(*) AS rows, count(DISTINCT symbol) AS symbols, "
                    "min(ts) AS min_ts, max(ts) AS max_ts FROM bars_daily"
                )
            )
            .mappings()
            .one()
        )
        ca_cnt = conn.execute(text("SELECT count(*) FROM corporate_actions")).scalar_one()
        feat_row = (
            conn.execute(
                text("SELECT count(*) AS rows, max(feature_set_version) AS max_ver FROM features")
            )
            .mappings()
            .one()
        )
    return {
        "active_securities": int(sec_cnt),
        "daily_bar_rows": int(bars_row["rows"]),
        "daily_bar_symbols": int(bars_row["symbols"]),
        "bars_min_ts": bars_row["min_ts"],
        "bars_max_ts": bars_row["max_ts"],
        "corporate_actions": int(ca_cnt),
        "feature_rows": int(feat_row["rows"]),
        "latest_feature_version": int(feat_row["max_ver"])
        if feat_row["max_ver"] is not None
        else 0,
    }


def fetch_data_quality_checks(engine: Engine, *, limit: int = 200) -> pd.DataFrame:
    """Fetch recent rows from ``data_quality_checks``."""
    query = text(
        """
        SELECT id, ts, check_name, symbol, severity, details
        FROM data_quality_checks
        ORDER BY ts DESC, id DESC
        LIMIT :lim
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(query, {"lim": int(limit)}).mappings().all()
    if not rows:
        return pd.DataFrame(columns=["id", "ts", "check_name", "symbol", "severity", "details"])
    df = pd.DataFrame([dict(r) for r in rows])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def fetch_service_heartbeats(engine: Engine) -> pd.DataFrame:
    """Fetch current rows from ``service_heartbeats``."""
    query = text(
        """
        SELECT service, ts, status, details
        FROM service_heartbeats
        ORDER BY service
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(query).mappings().all()
    if not rows:
        return pd.DataFrame(columns=["service", "ts", "status", "details"])
    df = pd.DataFrame([dict(r) for r in rows])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def fetch_alerts(engine: Engine, *, limit: int = 100) -> pd.DataFrame:
    """Fetch recent operational/DQ alerts from ``alerts``."""
    query = text(
        """
        SELECT id, ts, source, severity, message, acknowledged
        FROM alerts
        ORDER BY ts DESC, id DESC
        LIMIT :lim
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(query, {"lim": int(limit)}).mappings().all()
    if not rows:
        return pd.DataFrame(columns=["id", "ts", "source", "severity", "message", "acknowledged"])
    df = pd.DataFrame([dict(r) for r in rows])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def fetch_decision_log(engine: Engine, *, limit: int = 100) -> pd.DataFrame:
    """Fetch recent risk/decision audit records from ``decision_log``."""
    query = text(
        """
        SELECT id, ts, symbol, action, risk_checks, strategy_inputs
        FROM decision_log
        ORDER BY ts DESC, id DESC
        LIMIT :lim
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(query, {"lim": int(limit)}).mappings().all()
    if not rows:
        return pd.DataFrame(
            columns=["id", "ts", "symbol", "action", "risk_checks", "strategy_inputs"]
        )
    df = pd.DataFrame([dict(r) for r in rows])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df
