"""Integration tests for universe seeding into PostgreSQL (isolated test symbols)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml
from sqlalchemy import text

from common.db import create_db_engine, create_session_factory, session_scope
from common.seed import seed_core_universe
from common.settings import BaseAppSettings


@pytest.mark.integration
def test_seed_core_universe_is_idempotent(tmp_path: Path) -> None:
    """Seeding a universe twice writes securities and core memberships without duplicates."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    test_universe = {
        "sectors": {
            "Technology": ["_TEST_S1", "_TEST_S2"],
            "Energy": ["_TEST_S3"],
        },
        "etfs": ["_TEST_ETF1"],
    }
    (cfg_dir / "universe.yaml").write_text(yaml.safe_dump(test_universe), encoding="utf-8")

    fake_sec = {
        "0": {"cik_str": 320193, "ticker": "_TEST_S1", "title": "Test One Inc."},
        "1": {"cik_str": 789019, "ticker": "_TEST_S2", "title": "Test Two Corp."},
    }
    cache_file = tmp_path / "company_tickers.json"
    cache_file.write_text(json.dumps(fake_sec), encoding="utf-8")

    settings = BaseAppSettings(
        _env_file=None,  # type: ignore[call-arg]
        postgres_host=os.environ.get("POSTGRES_HOST", "localhost"),
        postgres_port=int(os.environ.get("POSTGRES_PORT", "5432")),
        postgres_db=os.environ.get("POSTGRES_DB", "trading"),
        postgres_user=os.environ.get("POSTGRES_USER", "postgres"),
        postgres_password=os.environ.get("POSTGRES_PASSWORD", "change-me"),
    )
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    test_syms = ["_TEST_S1", "_TEST_S2", "_TEST_S3", "_TEST_ETF1"]
    try:
        with session_scope(factory) as session:
            summary1 = seed_core_universe(
                session, settings, config_dir=cfg_dir, cache_path=cache_file
            )
        with session_scope(factory) as session:
            summary2 = seed_core_universe(
                session, settings, config_dir=cfg_dir, cache_path=cache_file
            )

        assert summary1.stocks_seeded == 3
        assert summary1.etfs_seeded == 1
        assert summary1.stocks_with_cik == 2
        assert summary1.missing_cik_symbols == ("_TEST_S3",)
        assert summary2 == summary1

        with session_scope(factory) as session:
            rows = (
                session.execute(
                    text(
                        "SELECT symbol, asset_type, cik, name FROM securities "
                        "WHERE symbol = ANY(:syms) ORDER BY symbol"
                    ),
                    {"syms": test_syms},
                )
                .mappings()
                .all()
            )
            assert len(rows) == 4
            by_sym = {r["symbol"]: r for r in rows}
            assert by_sym["_TEST_S1"]["cik"] == "0000320193"
            assert by_sym["_TEST_S1"]["name"] == "Test One Inc."
            assert by_sym["_TEST_S3"]["cik"] is None
            assert by_sym["_TEST_ETF1"]["asset_type"] == "etf"

            mem_count = session.execute(
                text(
                    "SELECT count(*) FROM universe_membership "
                    "WHERE universe = 'core' AND symbol = ANY(:syms)"
                ),
                {"syms": test_syms},
            ).scalar_one()
            assert mem_count == 4
    finally:
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM universe_membership WHERE symbol = ANY(:syms)"),
                {"syms": test_syms},
            )
            conn.execute(
                text("DELETE FROM securities WHERE symbol = ANY(:syms)"),
                {"syms": test_syms},
            )
        engine.dispose()
