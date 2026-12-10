"""Integration test for DB persistence, artefact export, and reproducibility."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete, select

from common.db import create_db_engine, create_session_factory, session_scope
from common.models import BacktestResult, BacktestRun, BarDaily, Security
from common.repositories import BarRecord, SecurityRecord, upsert_bars, upsert_securities
from engine.backtest.runner import reproduce_backtest_run, run_and_persist_backtest
from engine.settings import EngineSettings

TEST_SYMBOL = "ZZBT1"


@pytest.mark.integration
def test_backtest_run_persist_artefacts_and_exact_reproducibility(tmp_path: Path) -> None:
    settings = EngineSettings()
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)

    dates = pd.date_range("2023-01-03 21:00", periods=30, freq="B", tz="UTC")
    closes = np.linspace(100.0, 118.0, len(dates)) + np.sin(np.arange(len(dates))) * 2.0
    bar_records = [
        BarRecord(
            symbol=TEST_SYMBOL,
            ts=ts.to_pydatetime(),
            open=float(c * 0.998),
            high=float(c * 1.01),
            low=float(c * 0.99),
            close=float(c),
            volume=250_000,
            vwap=float(c),
            trade_count=1200,
            source="test_m4_5",
        )
        for ts, c in zip(dates, closes, strict=True)
    ]

    run_id = None
    try:
        with session_scope(session_factory) as session:
            upsert_securities(
                session,
                [
                    SecurityRecord(
                        symbol=TEST_SYMBOL,
                        name="Synthetic Backtest Co",
                        sector="Technology",
                        industry="Test",
                        exchange="NYSE",
                        asset_type="stock",
                        active=True,
                    )
                ],
            )
            upsert_bars(session, bar_records, timeframe="1Day")

        persisted = run_and_persist_backtest(
            engine,
            "buy_and_hold",
            symbols=[TEST_SYMBOL],
            start=date(2023, 1, 1),
            end=date(2023, 3, 1),
            initial_equity=100_000.0,
            feature_set_version=1,
            seed=123,
            n_trials=3,
            reports_root=tmp_path,
            settings=settings,
        )
        run_id = persisted.run_id

        # Verify artefacts on disk
        assert persisted.equity_png_path.is_file()
        assert persisted.equity_png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert persisted.trades_path.is_file()
        assert persisted.round_trips_path.is_file()
        assert persisted.config_json_path.is_file()

        trades_pq = pd.read_parquet(persisted.trades_path)
        assert len(trades_pq) == len(persisted.output.trades_net)
        cfg_json = json.loads(persisted.config_json_path.read_text(encoding="utf-8"))
        assert cfg_json["run_id"] == str(run_id)
        assert cfg_json["seed"] == 123
        assert cfg_json["git_hash"] == persisted.git_hash

        # Verify DB rows in backtest_runs & backtest_results
        with session_scope(session_factory) as session:
            run_row = session.execute(
                select(BacktestRun).where(BacktestRun.id == run_id)
            ).scalar_one()
            res_row = session.execute(
                select(BacktestResult).where(BacktestResult.run_id == run_id)
            ).scalar_one()
            assert run_row.status == "completed"
            assert run_row.strategy == "buy_and_hold"
            assert run_row.seed == 123
            assert run_row.feature_set_version == 1
            assert run_row.git_hash == persisted.git_hash
            assert res_row.trades_path == str(persisted.trades_path)
            assert "net" in res_row.metrics and "gross" in res_row.metrics

        # Reproduce from DB config + git hash and assert bit-for-bit equality
        repro_out, repro_metrics, stored_metrics = reproduce_backtest_run(engine, run_id)
        np.testing.assert_allclose(
            repro_out.equity_net.to_numpy(),
            persisted.output.equity_net.to_numpy(),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            repro_out.equity_gross.to_numpy(),
            persisted.output.equity_gross.to_numpy(),
            atol=1e-12,
        )
        for section in ("net", "gross", "costs"):
            for key, stored_val in stored_metrics[section].items():
                repro_val = repro_metrics[section][key]
                if isinstance(stored_val, float):
                    assert math.isclose(repro_val, stored_val, rel_tol=1e-12, abs_tol=1e-12)
                else:
                    assert repro_val == stored_val
    finally:
        with session_scope(session_factory) as session:
            if run_id is not None:
                session.execute(delete(BacktestResult).where(BacktestResult.run_id == run_id))
                session.execute(delete(BacktestRun).where(BacktestRun.id == run_id))
            session.execute(delete(BarDaily).where(BarDaily.symbol == TEST_SYMBOL))
            session.execute(delete(Security).where(Security.symbol == TEST_SYMBOL))
        engine.dispose()
