"""Unit & integration tests verifying Dashboard v1 reads via the ``readonly`` role."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from dashboard.queries import (
    create_readonly_engine,
    fetch_backtest_detail,
    fetch_backtest_runs,
    fetch_data_quality_checks,
    fetch_market_data_overview,
    fetch_service_heartbeats,
    resolve_trades_parquet_path,
    select_latest_comparison_runs,
    verify_db_role,
)
from dashboard.settings import DashboardSettings


@pytest.mark.unit
def test_readonly_engine_uses_readonly_user_not_postgres() -> None:
    settings = DashboardSettings(
        postgres_host="localhost",
        postgres_user="postgres",
        postgres_password="secret",
        db_readonly_password="ro-secret",
    )
    engine = create_readonly_engine(settings)
    try:
        assert engine.url.username == "readonly"
        assert engine.url.password == "ro-secret"
    finally:
        engine.dispose()


@pytest.mark.unit
def test_resolve_trades_parquet_path_cross_platform(tmp_path: Path) -> None:
    run_id = "14442e54-783c-42a2-8636-d7fc97eb2112"
    target = tmp_path / "runs" / run_id / "trades.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"stub")

    win_path = rf"C:\Users\someone\repo\reports\runs\{run_id}\trades.parquet"
    resolved = resolve_trades_parquet_path(win_path, reports_dir=tmp_path)
    assert resolved == target


@pytest.mark.unit
def test_select_latest_comparison_runs_preserves_variants_and_flags() -> None:
    """Side-by-side comparison must keep distinct portfolio variants and in_sample_tuned flags."""
    import pandas as pd

    rows = pd.DataFrame(
        [
            {
                "run_id": "1111",
                "strategy": "combined_portfolio",
                "status": "completed",
                "variant": "",
                "strategies_list": "a,b,c,d,e",
                "in_sample_tuned": False,
                "created_at": pd.Timestamp("2026-12-01T10:00:00Z"),
            },
            {
                "run_id": "2222",
                "strategy": "combined_portfolio",
                "status": "completed",
                "variant": "",
                "strategies_list": "a,b,c,d,e",
                "in_sample_tuned": False,
                "created_at": pd.Timestamp("2026-12-02T10:00:00Z"),
            },
            {
                "run_id": "3333",
                "strategy": "combined_portfolio_expanded",
                "status": "completed",
                "variant": "",
                "strategies_list": "a,b,c,d,e,lgbm_ranker,lazy_prices",
                "in_sample_tuned": False,
                "created_at": pd.Timestamp("2026-12-02T11:00:00Z"),
            },
            {
                "run_id": "4444",
                "strategy": "seq_triple_barrier",
                "status": "completed",
                "variant": "validation_2023_2024",
                "strategies_list": "",
                "in_sample_tuned": True,
                "created_at": pd.Timestamp("2026-12-02T12:00:00Z"),
            },
            {
                "run_id": "5555",
                "strategy": "lgbm_ranker",
                "status": "failed",
                "variant": "oof_walk_forward",
                "strategies_list": "",
                "in_sample_tuned": False,
                "created_at": pd.Timestamp("2026-12-02T13:00:00Z"),
            },
        ]
    )
    out = select_latest_comparison_runs(rows)
    assert set(out["run_id"]) == {"2222", "3333", "4444"}
    seq_row = out.loc[out["strategy"] == "seq_triple_barrier"].iloc[0]
    assert bool(seq_row["in_sample_tuned"]) is True


@pytest.mark.integration
def test_dashboard_queries_read_as_readonly_and_cannot_write() -> None:
    settings = DashboardSettings()
    engine = create_readonly_engine(settings)
    try:
        assert verify_db_role(engine) == "readonly"

        overview = fetch_market_data_overview(engine)
        assert "active_securities" in overview
        assert "daily_bar_rows" in overview

        runs_df = fetch_backtest_runs(engine, limit=25)
        if not runs_df.empty:
            first_id = str(runs_df.iloc[0]["run_id"])
            detail = fetch_backtest_detail(engine, first_id)
            assert detail is not None
            assert detail.run_id == first_id

        dq_df = fetch_data_quality_checks(engine, limit=20)
        assert list(dq_df.columns) == ["id", "ts", "check_name", "symbol", "severity", "details"]

        hb_df = fetch_service_heartbeats(engine)
        assert list(hb_df.columns) == ["service", "ts", "status", "details"]

        # Least-privilege enforcement: readonly must be denied write operations!
        with pytest.raises(ProgrammingError), engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO alerts (source, severity, message) "
                    "VALUES ('dashboard_test', 'info', 'must fail')"
                )
            )
    finally:
        engine.dispose()
