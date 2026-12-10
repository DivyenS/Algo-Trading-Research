"""Feature matrix computation and fast idempotent persistence to the ``features`` table."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from common.config import load_yaml_config
from common.logging import get_logger
from common.time_utils import ensure_utc
from features.feature_set import build_feature_set, feature_frame_hash

logger = get_logger("engine.feature_store")
_SAFE_COL_RE = re.compile(r"^[A-Za-z0-9_]+$")


@dataclass(frozen=True, slots=True)
class FeatureBuildSummary:
    """Summary of a ``build_and_store_features`` execution."""

    version: int
    symbols_count: int
    rows_stored: int
    feature_count: int
    frame_hash: str
    compute_seconds: float
    persist_seconds: float
    total_seconds: float
    universe: str = "core"


def load_db_sector_maps(engine: Engine) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(sector_map, sector_etf_map)`` built from the DB ``securities`` table.

    Maps every stock to its stored ``securities.sector`` (defaulting to ``"Unknown"``),
    paired with the corresponding sector ETF from ``config/sic_sectors.yaml`` (or
    ``config/universe.yaml``). ETFs map to sector ``"ETF"`` and ETF ``"SPY"``.
    """
    sic_cfg = load_yaml_config("sic_sectors.yaml")
    sector_etfs: dict[str, str] = {
        str(k): str(v).strip().upper() for k, v in (sic_cfg.get("sector_etfs") or {}).items()
    }
    if not sector_etfs:
        uni_cfg = load_yaml_config("universe.yaml")
        sector_etfs = {
            str(k): str(v).strip().upper() for k, v in (uni_cfg.get("sector_etfs") or {}).items()
        }

    default_sector = str(sic_cfg.get("default_sector", "Unknown"))
    sector_map: dict[str, str] = {}
    sector_etf_map: dict[str, str] = {}

    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT symbol, sector, asset_type FROM securities ORDER BY symbol")
        ).all()

    for sym_raw, sec_raw, asset_type_raw in rows:
        sym = str(sym_raw).strip().upper()
        asset_type = str(asset_type_raw or "stock").strip().lower()
        if asset_type == "etf":
            sector_map[sym] = "ETF"
            sector_etf_map[sym] = "SPY"
            continue
        sec = str(sec_raw).strip() if sec_raw else default_sector
        if not sec:
            sec = default_sector
        sector_map[sym] = sec
        etf = sector_etfs.get(sec)
        if etf:
            sector_etf_map[sym] = etf

    return sector_map, sector_etf_map


def load_universe_sector_maps() -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(sector_map, sector_etf_map)`` built from ``config/universe.yaml``."""
    cfg = load_yaml_config("universe.yaml")
    sector_etfs: dict[str, str] = cfg.get("sector_etfs", {})
    sector_map: dict[str, str] = {}
    sector_etf_map: dict[str, str] = {}

    for sector, symbols in cfg.get("sectors", {}).items():
        etf = sector_etfs.get(sector)
        for raw_sym in symbols:
            sym = raw_sym.strip().upper()
            sector_map[sym] = sector
            if etf:
                sector_etf_map[sym] = etf.strip().upper()

    for raw_etf in cfg.get("etfs", []):
        etf_sym = raw_etf.strip().upper()
        sector_map.setdefault(etf_sym, "ETF")
        sector_etf_map.setdefault(etf_sym, "SPY")

    return sector_map, sector_etf_map


def load_core_symbols() -> list[str]:
    """Return sorted core-53 stock symbols plus core ETFs from ``config/universe.yaml``."""
    cfg = load_yaml_config("universe.yaml")
    stocks = [
        str(sym).strip().upper()
        for syms in (cfg.get("sectors") or {}).values()
        for sym in syms
        if str(sym).strip()
    ]
    etfs = [str(sym).strip().upper() for sym in (cfg.get("etfs") or []) if str(sym).strip()]
    return sorted(set(stocks) | set(etfs))


def load_adjusted_bars(
    engine: Engine,
    *,
    symbols: Sequence[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Load split- and dividend-adjusted daily bars from ``bars_daily_adj``."""
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if symbols:
        clauses.append("symbol = ANY(:symbols)")
        params["symbols"] = [s.strip().upper() for s in symbols]
    if start is not None:
        clauses.append("ts >= :start_ts")
        params["start_ts"] = ensure_utc(start)
    if end is not None:
        clauses.append("ts <= :end_ts")
        params["end_ts"] = ensure_utc(end)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = text(
        f"SELECT symbol, ts, open, high, low, close, volume, vwap "
        f"FROM bars_daily_adj {where_sql} ORDER BY symbol, ts"
    )
    df = pd.read_sql(query, engine, params=params)
    if df.empty:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"])
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "volume", "vwap"], index=empty_idx
        )
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.set_index(["symbol", "ts"]).sort_index()


def _serialize_feature_row(col_names: tuple[str, ...], row_vals: Sequence[float]) -> str:
    payload = {
        col: float(val) for col, val in zip(col_names, row_vals, strict=True) if math.isfinite(val)
    }
    return json.dumps(payload, separators=(",", ":"))


def store_feature_frame(
    engine: Engine,
    feats: pd.DataFrame,
    *,
    version: int,
    universe: str = "core",
    batch_size: int = 5000,
) -> int:
    """Idempotently persist a ``(symbol, ts)`` feature matrix into ``features`` via COPY staging.

    Uses a transaction-scoped temporary table populated with PostgreSQL ``COPY`` followed by
    ``INSERT ... ON CONFLICT (symbol, ts, feature_set_version, universe) DO UPDATE`` for fast
    bulk upserts while keeping ``core`` and ``sp500_pit`` universes isolated.
    """
    if feats.empty:
        return 0

    ordered = feats.sort_index()
    col_names = tuple(str(c) for c in ordered.columns)
    symbols_arr = ordered.index.get_level_values("symbol").tolist()
    ts_arr = [pd.Timestamp(t).to_pydatetime() for t in ordered.index.get_level_values("ts")]
    values_matrix = ordered.to_numpy(dtype="float64")
    total_rows = len(ordered)
    uni_str = str(universe).strip()
    if not uni_str:
        raise ValueError("universe must be a non-empty string")

    raw_conn = engine.raw_connection()
    try:
        cur: Any = raw_conn.cursor()
        try:
            cur.execute(
                """
                CREATE TEMP TABLE _tmp_features_stage (
                    symbol TEXT NOT NULL,
                    ts TIMESTAMPTZ NOT NULL,
                    feature_set_version INTEGER NOT NULL,
                    universe TEXT NOT NULL,
                    values JSONB NOT NULL
                ) ON COMMIT DROP;
                """
            )
            copy_sql = (
                "COPY _tmp_features_stage "
                "(symbol, ts, feature_set_version, universe, values) FROM STDIN"
            )
            with cur.copy(copy_sql) as copy:
                for start_i in range(0, total_rows, batch_size):
                    end_i = min(start_i + batch_size, total_rows)
                    for idx in range(start_i, end_i):
                        json_str = _serialize_feature_row(col_names, values_matrix[idx].tolist())
                        copy.write_row(
                            (str(symbols_arr[idx]), ts_arr[idx], int(version), uni_str, json_str)
                        )

            cur.execute(
                """
                INSERT INTO features (symbol, ts, feature_set_version, universe, values)
                SELECT symbol, ts, feature_set_version, universe, values
                FROM _tmp_features_stage
                ON CONFLICT (symbol, ts, feature_set_version, universe)
                DO UPDATE SET values = EXCLUDED.values;
                """
            )
        finally:
            cur.close()
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()

    return total_rows


def load_stored_features(
    engine: Engine,
    *,
    version: int = 1,
    universe: str = "core",
    symbols: Sequence[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load stored JSONB features for ``(version, universe)`` into a ``(symbol, ts)`` DataFrame.

    When ``columns`` is supplied, projects only those keys directly inside PostgreSQL for
    low-memory, sub-second reads.
    """
    clauses = ["feature_set_version = :ver", "universe = :universe"]
    params: dict[str, Any] = {"ver": int(version), "universe": str(universe).strip()}
    if symbols:
        clauses.append("symbol = ANY(:symbols)")
        params["symbols"] = [s.strip().upper() for s in symbols]
    if start is not None:
        clauses.append("ts >= :start_ts")
        params["start_ts"] = ensure_utc(start)
    if end is not None:
        clauses.append("ts <= :end_ts")
        params["end_ts"] = ensure_utc(end)

    where_sql = " AND ".join(clauses)

    if columns is not None:
        col_list = list(dict.fromkeys(str(c) for c in columns))
        if not col_list:
            empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"])
            return pd.DataFrame(index=empty_idx)
        for c in col_list:
            if not _SAFE_COL_RE.match(c):
                raise ValueError(f"Invalid feature column name: {c!r}")
        select_exprs = ", ".join(f"(values->>'{c}')::double precision AS \"{c}\"" for c in col_list)
        query = text(
            f"SELECT symbol, ts, {select_exprs} FROM features WHERE {where_sql} ORDER BY symbol, ts"
        )
        df = pd.read_sql(query, engine, params=params)
        if df.empty:
            empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"])
            return pd.DataFrame(columns=col_list, index=empty_idx, dtype="float64")
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        out = df.set_index(["symbol", "ts"]).sort_index()
        return out.astype("float64")

    query = text(f"SELECT symbol, ts, values FROM features WHERE {where_sql} ORDER BY symbol, ts")
    with engine.connect() as conn:
        rows = conn.execute(query, params).all()

    if not rows:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"])
        return pd.DataFrame(index=empty_idx)

    idx = pd.MultiIndex.from_tuples(
        [(str(r[0]), ensure_utc(r[1])) for r in rows],
        names=["symbol", "ts"],
    )
    df = pd.DataFrame([r[2] for r in rows], index=idx, dtype="float64")
    return df.sort_index().reindex(sorted(df.columns), axis=1)


def build_and_store_features(
    engine: Engine,
    *,
    version: int = 1,
    universe: str = "core",
    symbols: Sequence[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    membership_mask: pd.Series | None = None,
    use_db_sectors: bool = False,
) -> FeatureBuildSummary:
    """Load adjusted bars, build ``version`` feature matrix, and upsert into ``features``."""
    t_total_start = time.perf_counter()
    if use_db_sectors:
        sector_map, sector_etf_map = load_db_sector_maps(engine)
    else:
        sector_map, sector_etf_map = load_universe_sector_maps()
    bars = load_adjusted_bars(engine, symbols=symbols, start=start, end=end)

    t_comp_start = time.perf_counter()
    feats = build_feature_set(
        bars,
        version=version,
        sector_map=sector_map,
        sector_etf_map=sector_etf_map,
        membership_mask=membership_mask,
    )
    compute_s = time.perf_counter() - t_comp_start
    f_hash = feature_frame_hash(feats)

    t_store_start = time.perf_counter()
    rows_stored = store_feature_frame(engine, feats, version=version, universe=universe)
    persist_s = time.perf_counter() - t_store_start
    total_s = time.perf_counter() - t_total_start

    sym_count = int(feats.index.get_level_values("symbol").nunique()) if not feats.empty else 0
    summary = FeatureBuildSummary(
        version=version,
        symbols_count=sym_count,
        rows_stored=rows_stored,
        feature_count=int(feats.shape[1]),
        frame_hash=f_hash,
        compute_seconds=round(compute_s, 3),
        persist_seconds=round(persist_s, 3),
        total_seconds=round(total_s, 3),
        universe=universe,
    )
    logger.info(
        "feature_set_built_and_stored",
        version=summary.version,
        universe=summary.universe,
        symbols=summary.symbols_count,
        rows=summary.rows_stored,
        features=summary.feature_count,
        hash=summary.frame_hash[:16],
        compute_s=summary.compute_seconds,
        persist_s=summary.persist_seconds,
        total_s=summary.total_seconds,
    )
    return summary
