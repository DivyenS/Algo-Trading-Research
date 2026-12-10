"""Typed, idempotent PostgreSQL upsert helpers (INSERT ... ON CONFLICT)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from common.models import (
    BarDaily,
    BarMinute,
    BookPosition,
    CorporateAction,
    Document,
    Embedding,
    FeatureRow,
    LLMCall,
    LLMExtraction,
    MetaScore,
    PortfolioSnapshot,
    Regime,
    Security,
    ServiceHeartbeat,
    Signal,
    SystemState,
    UniverseMembership,
)
from common.time_utils import ensure_utc, utc_now


def _norm_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if not cleaned:
        raise ValueError("Symbol must be a non-empty string")
    return cleaned


def _deduplicate[T](rows: Sequence[T], key_fn: Callable[[T], tuple[Any, ...]]) -> list[T]:
    deduped: dict[tuple[Any, ...], T] = {}
    for row in rows:
        deduped[key_fn(row)] = row
    return list(deduped.values())


def _chunked[T](items: Sequence[T], chunk_size: int) -> list[Sequence[T]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


# ---------------------------------------------------------------------------
# Typed input records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SecurityRecord:
    """Typed record for ``securities`` upserts."""

    symbol: str
    asset_type: Literal["stock", "etf"]
    name: str = ""
    sector: str | None = None
    industry: str | None = None
    exchange: str | None = None
    cik: str | None = None
    active: bool = True


@dataclass(frozen=True, slots=True)
class UniverseMembershipRecord:
    """Typed record for ``universe_membership`` upserts."""

    symbol: str
    start_date: date
    universe: Literal["core", "sp500"]
    end_date: date | None = None


@dataclass(frozen=True, slots=True)
class CorporateActionRecord:
    """Typed record for ``corporate_actions`` upserts."""

    symbol: str
    ex_date: date
    action_type: Literal["split", "dividend"]
    ratio: float | None = None
    cash_amount: float | None = None


@dataclass(frozen=True, slots=True)
class BarRecord:
    """Typed OHLCV bar record for ``bars_daily`` and ``bars_minute``."""

    symbol: str
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    vwap: float | None = None
    trade_count: int | None = None
    source: str = "alpaca"
    ingested_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class FeatureRecord:
    """Typed record for ``features`` upserts."""

    symbol: str
    ts: datetime
    feature_set_version: int
    values: dict[str, Any]
    universe: str = "core"


@dataclass(frozen=True, slots=True)
class SignalRecord:
    """Typed record for ``signals`` upserts."""

    strategy: str
    strategy_version: str
    symbol: str
    ts: datetime
    side: Literal[-1, 0, 1]
    strength: float
    meta: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class MetaScoreRecord:
    """Typed record for ``meta_scores`` upserts."""

    signal_id: int
    model_version: str
    prob: float
    bet_size: float


@dataclass(frozen=True, slots=True)
class RegimeRecord:
    """Typed record for ``regimes`` upserts."""

    ts: datetime
    model_version: str
    probs: dict[str, float]
    state: int


@dataclass(frozen=True, slots=True)
class BookPositionRecord:
    """Typed record for ``book_positions`` upserts ('model' or 'actual' book)."""

    as_of: datetime
    symbol: str
    qty: float
    avg_price: float
    market_value: float
    book: Literal["model", "actual"]


@dataclass(frozen=True, slots=True)
class PortfolioSnapshotRecord:
    """Typed record for ``portfolio_snapshots`` upserts."""

    ts: datetime
    equity: float
    cash: float
    gross_exposure: float
    net_exposure: float
    drawdown: float
    book: Literal["backtest", "model", "actual"]


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """Typed record for ``documents`` upserts."""

    source: Literal["sec", "news"]
    doc_type: Literal["8-K", "10-K", "10-Q", "news"]
    available_at: datetime
    text: str
    text_hash: str
    symbol: str | None = None
    cik: str | None = None
    accession_no: str | None = None
    url: str | None = None
    title: str | None = None
    section: str | None = None
    parent_id: int | None = None


@dataclass(frozen=True, slots=True)
class LLMExtractionRecord:
    """Typed record for ``llm_extractions`` upserts."""

    document_id: int
    schema_name: str
    prompt_version: str
    model: str
    output: dict[str, Any]
    valid: bool
    error: str | None = None
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class EmbeddingRecord:
    """Typed record for ``embeddings`` upserts."""

    document_id: int
    model: str
    embedding: list[float]


@dataclass(frozen=True, slots=True)
class LLMCallRecord:
    """Typed record for ``llm_calls`` cache upserts."""

    cache_key: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    response: dict[str, Any]


@dataclass(frozen=True, slots=True)
class HeartbeatRecord:
    """Typed record for ``service_heartbeats`` upserts."""

    service: str
    status: str
    ts: datetime | None = None
    details: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Upsert functions
# ---------------------------------------------------------------------------


def upsert_securities(
    session: Session, rows: Sequence[SecurityRecord], *, chunk_size: int = 500
) -> int:
    """Idempotently upsert rows into ``securities`` keyed on ``symbol``."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (_norm_symbol(r.symbol),))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "symbol": _norm_symbol(r.symbol),
                "name": r.name,
                "sector": r.sector,
                "industry": r.industry,
                "exchange": r.exchange,
                "asset_type": r.asset_type,
                "cik": r.cik,
                "active": r.active,
            }
            for r in batch
        ]
        stmt = pg_insert(Security).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Security.symbol],
            set_={
                "name": stmt.excluded.name,
                "sector": stmt.excluded.sector,
                "industry": stmt.excluded.industry,
                "exchange": stmt.excluded.exchange,
                "asset_type": stmt.excluded.asset_type,
                "cik": func.coalesce(stmt.excluded.cik, Security.cik),
                "active": stmt.excluded.active,
            },
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_universe_membership(
    session: Session, rows: Sequence[UniverseMembershipRecord], *, chunk_size: int = 500
) -> int:
    """Idempotently upsert rows into ``universe_membership``."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (_norm_symbol(r.symbol), r.start_date, r.universe))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "symbol": _norm_symbol(r.symbol),
                "start_date": r.start_date,
                "end_date": r.end_date,
                "universe": r.universe,
            }
            for r in batch
        ]
        stmt = pg_insert(UniverseMembership).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[
                UniverseMembership.symbol,
                UniverseMembership.start_date,
                UniverseMembership.universe,
            ],
            set_={"end_date": stmt.excluded.end_date},
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_corporate_actions(
    session: Session, rows: Sequence[CorporateActionRecord], *, chunk_size: int = 500
) -> int:
    """Idempotently upsert rows into ``corporate_actions``."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (_norm_symbol(r.symbol), r.ex_date, r.action_type))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "symbol": _norm_symbol(r.symbol),
                "ex_date": r.ex_date,
                "action_type": r.action_type,
                "ratio": r.ratio,
                "cash_amount": r.cash_amount,
            }
            for r in batch
        ]
        stmt = pg_insert(CorporateAction).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[
                CorporateAction.symbol,
                CorporateAction.ex_date,
                CorporateAction.action_type,
            ],
            set_={
                "ratio": stmt.excluded.ratio,
                "cash_amount": stmt.excluded.cash_amount,
            },
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_bars(
    session: Session,
    rows: Sequence[BarRecord],
    *,
    timeframe: Literal["1Day", "1Min"] = "1Day",
    chunk_size: int = 1000,
) -> int:
    """Idempotently upsert OHLCV bars into ``bars_daily`` or ``bars_minute``."""
    if timeframe == "1Day":
        model: type[BarDaily] | type[BarMinute] = BarDaily
    elif timeframe == "1Min":
        model = BarMinute
    else:
        raise ValueError(f"Unsupported timeframe: {timeframe!r} (expected '1Day' or '1Min')")

    if not rows:
        return 0

    now = utc_now()
    unique = _deduplicate(rows, lambda r: (_norm_symbol(r.symbol), ensure_utc(r.ts)))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "symbol": _norm_symbol(r.symbol),
                "ts": ensure_utc(r.ts),
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "volume": int(r.volume),
                "vwap": float(r.vwap) if r.vwap is not None else None,
                "trade_count": int(r.trade_count) if r.trade_count is not None else None,
                "source": r.source,
                "ingested_at": ensure_utc(r.ingested_at) if r.ingested_at is not None else now,
            }
            for r in batch
        ]
        stmt = pg_insert(model).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[model.symbol, model.ts],
            set_={
                "open": stmt.excluded.open,
                "high": stmt.excluded.high,
                "low": stmt.excluded.low,
                "close": stmt.excluded.close,
                "volume": stmt.excluded.volume,
                "vwap": stmt.excluded.vwap,
                "trade_count": stmt.excluded.trade_count,
                "source": stmt.excluded.source,
                "ingested_at": stmt.excluded.ingested_at,
            },
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_features(
    session: Session, rows: Sequence[FeatureRecord], *, chunk_size: int = 500
) -> int:
    """Idempotently upsert feature vectors into ``features``."""
    if not rows:
        return 0
    unique = _deduplicate(
        rows,
        lambda r: (_norm_symbol(r.symbol), ensure_utc(r.ts), r.feature_set_version, r.universe),
    )
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "symbol": _norm_symbol(r.symbol),
                "ts": ensure_utc(r.ts),
                "feature_set_version": int(r.feature_set_version),
                "universe": r.universe,
                "values": r.values,
            }
            for r in batch
        ]
        stmt = pg_insert(FeatureRow).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[
                FeatureRow.symbol,
                FeatureRow.ts,
                FeatureRow.feature_set_version,
                FeatureRow.universe,
            ],
            set_={"values": stmt.excluded["values"]},
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_signals(
    session: Session, rows: Sequence[SignalRecord], *, chunk_size: int = 1000
) -> int:
    """Idempotently upsert primary strategy signals into ``signals``."""
    if not rows:
        return 0
    unique = _deduplicate(
        rows,
        lambda r: (r.strategy, r.strategy_version, _norm_symbol(r.symbol), ensure_utc(r.ts)),
    )
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "strategy": r.strategy,
                "strategy_version": r.strategy_version,
                "symbol": _norm_symbol(r.symbol),
                "ts": ensure_utc(r.ts),
                "side": int(r.side),
                "strength": float(r.strength),
                "meta": r.meta if r.meta is not None else {},
            }
            for r in batch
        ]
        stmt = pg_insert(Signal).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[
                Signal.strategy,
                Signal.strategy_version,
                Signal.symbol,
                Signal.ts,
            ],
            set_={
                "side": stmt.excluded.side,
                "strength": stmt.excluded.strength,
                "meta": stmt.excluded.meta,
            },
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_meta_scores(
    session: Session, rows: Sequence[MetaScoreRecord], *, chunk_size: int = 500
) -> int:
    """Idempotently upsert meta-model scores into ``meta_scores``."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (r.signal_id, r.model_version))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "signal_id": int(r.signal_id),
                "model_version": r.model_version,
                "prob": float(r.prob),
                "bet_size": float(r.bet_size),
            }
            for r in batch
        ]
        stmt = pg_insert(MetaScore).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[MetaScore.signal_id, MetaScore.model_version],
            set_={
                "prob": stmt.excluded.prob,
                "bet_size": stmt.excluded.bet_size,
            },
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_regimes(session: Session, rows: Sequence[RegimeRecord], *, chunk_size: int = 500) -> int:
    """Idempotently upsert filtered HMM regime probabilities into ``regimes``."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (ensure_utc(r.ts), r.model_version))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "ts": ensure_utc(r.ts),
                "model_version": r.model_version,
                "probs": r.probs,
                "state": int(r.state),
            }
            for r in batch
        ]
        stmt = pg_insert(Regime).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Regime.ts, Regime.model_version],
            set_={"probs": stmt.excluded.probs, "state": stmt.excluded.state},
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_book_positions(
    session: Session, rows: Sequence[BookPositionRecord], *, chunk_size: int = 500
) -> int:
    """Idempotently upsert model-book or actual-book positions into ``book_positions``."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (ensure_utc(r.as_of), _norm_symbol(r.symbol), r.book))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "as_of": ensure_utc(r.as_of),
                "symbol": _norm_symbol(r.symbol),
                "qty": float(r.qty),
                "avg_price": float(r.avg_price),
                "market_value": float(r.market_value),
                "book": r.book,
            }
            for r in batch
        ]
        stmt = pg_insert(BookPosition).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[BookPosition.as_of, BookPosition.symbol, BookPosition.book],
            set_={
                "qty": stmt.excluded.qty,
                "avg_price": stmt.excluded.avg_price,
                "market_value": stmt.excluded.market_value,
            },
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_portfolio_snapshots(
    session: Session, rows: Sequence[PortfolioSnapshotRecord], *, chunk_size: int = 500
) -> int:
    """Idempotently upsert portfolio equity/exposure snapshots."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (ensure_utc(r.ts), r.book))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "ts": ensure_utc(r.ts),
                "equity": float(r.equity),
                "cash": float(r.cash),
                "gross_exposure": float(r.gross_exposure),
                "net_exposure": float(r.net_exposure),
                "drawdown": float(r.drawdown),
                "book": r.book,
            }
            for r in batch
        ]
        stmt = pg_insert(PortfolioSnapshot).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[PortfolioSnapshot.ts, PortfolioSnapshot.book],
            set_={
                "equity": stmt.excluded.equity,
                "cash": stmt.excluded.cash,
                "gross_exposure": stmt.excluded.gross_exposure,
                "net_exposure": stmt.excluded.net_exposure,
                "drawdown": stmt.excluded.drawdown,
            },
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_system_state(
    session: Session, key: str, value: dict[str, Any], *, updated_at: datetime | None = None
) -> int:
    """Idempotently store a persistent key-value state entry (e.g. ``entries_paused``)."""
    ts = ensure_utc(updated_at) if updated_at is not None else utc_now()
    stmt = pg_insert(SystemState).values(key=key, value=value, updated_at=ts)
    stmt = stmt.on_conflict_do_update(
        index_elements=[SystemState.key],
        set_={"value": stmt.excluded.value, "updated_at": stmt.excluded.updated_at},
    )
    session.execute(stmt)
    return 1


def upsert_documents(
    session: Session, rows: Sequence[DocumentRecord], *, chunk_size: int = 200
) -> int:
    """Idempotently upsert SEC/news documents keyed on ``text_hash``."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (r.text_hash,))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "source": r.source,
                "doc_type": r.doc_type,
                "symbol": _norm_symbol(r.symbol) if r.symbol else None,
                "cik": r.cik,
                "accession_no": r.accession_no,
                "url": r.url,
                "title": r.title,
                "available_at": ensure_utc(r.available_at),
                "text": r.text,
                "text_hash": r.text_hash,
                "section": r.section,
                "parent_id": r.parent_id,
            }
            for r in batch
        ]
        stmt = pg_insert(Document).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Document.text_hash],
            set_={
                "url": func.coalesce(stmt.excluded.url, Document.url),
                "title": func.coalesce(stmt.excluded.title, Document.title),
            },
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_llm_extractions(
    session: Session, rows: Sequence[LLMExtractionRecord], *, chunk_size: int = 200
) -> int:
    """Idempotently upsert structured LLM extractions."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (r.document_id, r.schema_name, r.prompt_version, r.model))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "document_id": int(r.document_id),
                "schema_name": r.schema_name,
                "prompt_version": r.prompt_version,
                "model": r.model,
                "output": r.output,
                "valid": bool(r.valid),
                "error": r.error,
                "confidence": float(r.confidence) if r.confidence is not None else None,
            }
            for r in batch
        ]
        stmt = pg_insert(LLMExtraction).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[
                LLMExtraction.document_id,
                LLMExtraction.schema_name,
                LLMExtraction.prompt_version,
                LLMExtraction.model,
            ],
            set_={
                "output": stmt.excluded.output,
                "valid": stmt.excluded.valid,
                "error": stmt.excluded.error,
                "confidence": stmt.excluded.confidence,
            },
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_embeddings(
    session: Session, rows: Sequence[EmbeddingRecord], *, chunk_size: int = 100
) -> int:
    """Idempotently upsert document embeddings keyed on ``(document_id, model)``."""
    if not rows:
        return 0
    unique = _deduplicate(rows, lambda r: (r.document_id, r.model))
    total = 0
    for batch in _chunked(unique, chunk_size):
        payload = [
            {
                "document_id": int(r.document_id),
                "model": r.model,
                "embedding": r.embedding,
            }
            for r in batch
        ]
        stmt = pg_insert(Embedding).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Embedding.document_id, Embedding.model],
            set_={"embedding": stmt.excluded.embedding},
        )
        session.execute(stmt)
        total += len(payload)
    return total


def upsert_llm_call(session: Session, row: LLMCallRecord) -> int:
    """Idempotently record an LLM API call cache entry keyed on ``cache_key``."""
    stmt = pg_insert(LLMCall).values(
        cache_key=row.cache_key,
        model=row.model,
        prompt_version=row.prompt_version,
        input_tokens=int(row.input_tokens),
        output_tokens=int(row.output_tokens),
        cost_usd=float(row.cost_usd),
        latency_ms=int(row.latency_ms),
        response=row.response,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=[LLMCall.cache_key],
        set_={
            "input_tokens": stmt.excluded.input_tokens,
            "output_tokens": stmt.excluded.output_tokens,
            "cost_usd": stmt.excluded.cost_usd,
            "latency_ms": stmt.excluded.latency_ms,
            "response": stmt.excluded.response,
        },
    )
    session.execute(stmt)
    return 1


def upsert_heartbeat(session: Session, row: HeartbeatRecord) -> int:
    """Idempotently update a service's heartbeat timestamp and status."""
    ts = ensure_utc(row.ts) if row.ts is not None else utc_now()
    stmt = pg_insert(ServiceHeartbeat).values(
        service=row.service,
        ts=ts,
        status=row.status,
        details=row.details if row.details is not None else {},
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=[ServiceHeartbeat.service],
        set_={
            "ts": stmt.excluded.ts,
            "status": stmt.excluded.status,
            "details": stmt.excluded.details,
        },
    )
    session.execute(stmt)
    return 1


def get_max_bar_ts(
    session: Session,
    symbol: str,
    *,
    timeframe: Literal["1Day", "1Min"] = "1Day",
) -> datetime | None:
    """Return the latest stored UTC bar timestamp for ``symbol``, or None if empty."""
    model: type[BarDaily] | type[BarMinute] = BarDaily if timeframe == "1Day" else BarMinute
    stmt = select(func.max(model.ts)).where(model.symbol == _norm_symbol(symbol))
    return session.execute(stmt).scalar_one_or_none()
