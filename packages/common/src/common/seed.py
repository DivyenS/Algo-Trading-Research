"""Seed ``securities`` and ``universe_membership`` from ``config/universe.yaml`` and SEC CIKs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy.orm import Session

from common.config import find_config_dir, load_yaml_config
from common.db import create_db_engine, create_session_factory, session_scope
from common.logging import configure_logging, get_logger
from common.repositories import (
    SecurityRecord,
    UniverseMembershipRecord,
    upsert_securities,
    upsert_universe_membership,
)
from common.settings import BaseAppSettings

SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
DEFAULT_CACHE_PATH = Path(".cache/sec/company_tickers.json")

logger = get_logger("common.seed")


@dataclass(frozen=True, slots=True)
class SeedSummary:
    """Result summary from seeding the core trading universe."""

    stocks_seeded: int
    etfs_seeded: int
    stocks_with_cik: int
    missing_cik_symbols: tuple[str, ...]


def format_cik(cik: int | str) -> str:
    """Format an integer or string CIK as a 10-digit zero-padded string."""
    digits = str(cik).strip()
    if not digits.isdigit():
        raise ValueError(f"Invalid CIK value: {cik!r}")
    return digits.zfill(10)


def parse_sec_company_tickers(raw: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Parse SEC ``company_tickers.json`` into ``{TICKER: (cik_10, company_title)}``."""
    mapping: dict[str, tuple[str, str]] = {}
    for entry in raw.values():
        if not isinstance(entry, dict):
            continue
        ticker = str(entry.get("ticker", "")).strip().upper()
        cik_raw = entry.get("cik_str")
        title = str(entry.get("title", "")).strip()
        if not ticker or cik_raw is None:
            continue
        mapping[ticker] = (format_cik(cik_raw), title)
    return mapping


def load_sec_company_tickers(
    *,
    user_agent: str,
    cache_path: Path = DEFAULT_CACHE_PATH,
    force_refresh: bool = False,
    http_client: httpx.Client | None = None,
) -> dict[str, tuple[str, str]]:
    """Load SEC ticker-to-CIK mapping, downloading once and caching to disk.

    Respects SEC EDGAR rules by always sending ``SEC_USER_AGENT`` in the
    ``User-Agent`` header.
    """
    if cache_path.exists() and not force_refresh:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        logger.info("sec_tickers_loaded_from_cache", cache_path=str(cache_path), count=len(raw))
        return parse_sec_company_tickers(raw)

    ua = user_agent.strip()
    if not ua:
        raise ValueError("SEC_USER_AGENT must be set (e.g. 'Firstname Lastname email@example.com')")

    headers = {
        "User-Agent": ua,
        "Accept": "application/json",
        "Accept-Encoding": "gzip, deflate",
    }

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=30.0)
    try:
        resp = client.get(SEC_COMPANY_TICKERS_URL, headers=headers)
        resp.raise_for_status()
        raw_text = resp.text
        raw = resp.json()
    finally:
        if owns_client:
            client.close()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(raw_text, encoding="utf-8")
    logger.info("sec_tickers_downloaded_and_cached", cache_path=str(cache_path), count=len(raw))
    return parse_sec_company_tickers(raw)


def _lookup_cik(
    symbol: str, sec_tickers: dict[str, tuple[str, str]]
) -> tuple[str | None, str | None]:
    sym = symbol.upper()
    if sym in sec_tickers:
        return sec_tickers[sym]
    alt = sym.replace(".", "-") if "." in sym else sym.replace("-", ".")
    if alt in sec_tickers:
        return sec_tickers[alt]
    return None, None


def build_core_universe_records(
    universe_cfg: dict[str, Any],
    sec_tickers: dict[str, tuple[str, str]],
    *,
    start_date: date,
) -> tuple[list[SecurityRecord], list[UniverseMembershipRecord], list[str]]:
    """Build typed ``SecurityRecord`` and ``UniverseMembershipRecord`` lists from YAML config."""
    securities: list[SecurityRecord] = []
    memberships: list[UniverseMembershipRecord] = []
    missing_cik: list[str] = []

    sectors: dict[str, list[str]] = universe_cfg.get("sectors", {})
    for sector, symbols in sectors.items():
        for raw_sym in symbols:
            sym = raw_sym.strip().upper()
            cik, title = _lookup_cik(sym, sec_tickers)
            if cik is None:
                missing_cik.append(sym)
                logger.warning(
                    "stock_missing_sec_cik",
                    symbol=sym,
                    sector=sector,
                    reason="ticker_not_found_in_sec_company_tickers",
                )
            securities.append(
                SecurityRecord(
                    symbol=sym,
                    name=title or sym,
                    sector=sector,
                    asset_type="stock",
                    cik=cik,
                    active=True,
                )
            )
            memberships.append(
                UniverseMembershipRecord(
                    symbol=sym,
                    start_date=start_date,
                    end_date=None,
                    universe="core",
                )
            )

    etfs: list[str] = universe_cfg.get("etfs", [])
    for raw_etf in etfs:
        sym = raw_etf.strip().upper()
        securities.append(
            SecurityRecord(
                symbol=sym,
                name=sym,
                sector=None,
                asset_type="etf",
                cik=None,
                active=True,
            )
        )
        memberships.append(
            UniverseMembershipRecord(
                symbol=sym,
                start_date=start_date,
                end_date=None,
                universe="core",
            )
        )

    return securities, memberships, missing_cik


def seed_core_universe(
    session: Session,
    settings: BaseAppSettings,
    *,
    config_dir: Path | None = None,
    cache_path: Path = DEFAULT_CACHE_PATH,
    force_refresh: bool = False,
    http_client: httpx.Client | None = None,
) -> SeedSummary:
    """Load ``config/universe.yaml`` + SEC CIKs and idempotently seed the DB."""
    cfg_dir = config_dir or find_config_dir()
    universe_cfg = load_yaml_config("universe.yaml", config_dir=cfg_dir)
    sec_tickers = load_sec_company_tickers(
        user_agent=settings.sec_user_agent,
        cache_path=cache_path,
        force_refresh=force_refresh,
        http_client=http_client,
    )

    securities, memberships, missing_cik = build_core_universe_records(
        universe_cfg,
        sec_tickers,
        start_date=settings.history_start,
    )

    upsert_securities(session, securities)
    upsert_universe_membership(session, memberships)

    stocks_seeded = sum(1 for s in securities if s.asset_type == "stock")
    etfs_seeded = sum(1 for s in securities if s.asset_type == "etf")
    stocks_with_cik = sum(1 for s in securities if s.asset_type == "stock" and s.cik is not None)

    summary = SeedSummary(
        stocks_seeded=stocks_seeded,
        etfs_seeded=etfs_seeded,
        stocks_with_cik=stocks_with_cik,
        missing_cik_symbols=tuple(missing_cik),
    )
    logger.info(
        "core_universe_seeded",
        stocks_seeded=summary.stocks_seeded,
        etfs_seeded=summary.etfs_seeded,
        stocks_with_cik=summary.stocks_with_cik,
        missing_cik_count=len(summary.missing_cik_symbols),
    )
    return summary


def main() -> None:
    """CLI entrypoint: ``python -m common.seed``."""
    settings = BaseAppSettings()
    configure_logging("seed", settings.log_level)
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    try:
        with session_scope(factory) as session:
            summary = seed_core_universe(session, settings)
        print(
            f"Seeded {summary.stocks_seeded} stocks ({summary.stocks_with_cik} with CIK) "
            f"and {summary.etfs_seeded} ETFs. "
            f"Missing CIKs: {list(summary.missing_cik_symbols)}"
        )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
