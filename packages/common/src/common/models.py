"""SQLAlchemy 2.0 table definitions."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all trading platform database tables."""


# ---------------------------------------------------------------------------
# §4.1 Reference
# ---------------------------------------------------------------------------


class Security(Base):
    """Security master table (stocks and ETFs)."""

    __tablename__ = "securities"
    __table_args__ = (
        CheckConstraint("asset_type IN ('stock', 'etf')", name="ck_securities_asset_type"),
    )

    symbol: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    sector: Mapped[str | None] = mapped_column(Text, nullable=True)
    industry: Mapped[str | None] = mapped_column(Text, nullable=True)
    exchange: Mapped[str | None] = mapped_column(Text, nullable=True)
    asset_type: Mapped[str] = mapped_column(Text, nullable=False)
    cik: Mapped[str | None] = mapped_column(Text, nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="true")
    added_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class UniverseMembership(Base):
    """Historical point-in-time membership in a named universe ('core' or 'sp500')."""

    __tablename__ = "universe_membership"
    __table_args__ = (
        CheckConstraint("universe IN ('core', 'sp500')", name="ck_universe_membership_universe"),
    )

    symbol: Mapped[str] = mapped_column(
        Text, ForeignKey("securities.symbol", ondelete="CASCADE"), primary_key=True
    )
    start_date: Mapped[date] = mapped_column(Date, primary_key=True)
    end_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    universe: Mapped[str] = mapped_column(Text, primary_key=True)


class CorporateAction(Base):
    """Stock splits and cash dividends used by ``bars_daily_adj``."""

    __tablename__ = "corporate_actions"
    __table_args__ = (
        CheckConstraint(
            "action_type IN ('split', 'dividend')", name="ck_corporate_actions_action_type"
        ),
        UniqueConstraint("symbol", "ex_date", "action_type", name="uq_corporate_actions_natural"),
        Index("ix_corporate_actions_symbol_ex_date", "symbol", "ex_date"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    ex_date: Mapped[date] = mapped_column(Date, nullable=False)
    action_type: Mapped[str] = mapped_column(Text, nullable=False)
    ratio: Mapped[float | None] = mapped_column(Double, nullable=True)
    cash_amount: Mapped[float | None] = mapped_column(Double, nullable=True)


# ---------------------------------------------------------------------------
# §4.2 Market data
# ---------------------------------------------------------------------------


class BarDaily(Base):
    """Unadjusted daily OHLCV bars (TimescaleDB hypertable on ``ts``)."""

    __tablename__ = "bars_daily"

    symbol: Mapped[str] = mapped_column(Text, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    open: Mapped[float] = mapped_column(Double, nullable=False)
    high: Mapped[float] = mapped_column(Double, nullable=False)
    low: Mapped[float] = mapped_column(Double, nullable=False)
    close: Mapped[float] = mapped_column(Double, nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False)
    vwap: Mapped[float | None] = mapped_column(Double, nullable=True)
    trade_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    source: Mapped[str] = mapped_column(Text, nullable=False, server_default="alpaca")
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class BarMinute(Base):
    """Unadjusted 1-minute OHLCV bars (TimescaleDB hypertable on ``ts``)."""

    __tablename__ = "bars_minute"

    symbol: Mapped[str] = mapped_column(Text, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    open: Mapped[float] = mapped_column(Double, nullable=False)
    high: Mapped[float] = mapped_column(Double, nullable=False)
    low: Mapped[float] = mapped_column(Double, nullable=False)
    close: Mapped[float] = mapped_column(Double, nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False)
    vwap: Mapped[float | None] = mapped_column(Double, nullable=True)
    trade_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    source: Mapped[str] = mapped_column(Text, nullable=False, server_default="alpaca")
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


# ---------------------------------------------------------------------------
# §4.3 Research and trading
# ---------------------------------------------------------------------------


class FeatureRow(Base):
    """Versioned point-in-time feature vectors (TimescaleDB hypertable on ``ts``)."""

    __tablename__ = "features"

    symbol: Mapped[str] = mapped_column(Text, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    feature_set_version: Mapped[int] = mapped_column(Integer, primary_key=True)
    universe: Mapped[str] = mapped_column(Text, primary_key=True, server_default="core")
    values: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)


class Signal(Base):
    """Primary strategy signals (TimescaleDB hypertable on ``ts``)."""

    __tablename__ = "signals"
    __table_args__ = (
        CheckConstraint("side IN (-1, 0, 1)", name="ck_signals_side"),
        UniqueConstraint("strategy", "strategy_version", "symbol", "ts", name="uq_signals_natural"),
        Index("ix_signals_id", "id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    strategy: Mapped[str] = mapped_column(Text, nullable=False)
    strategy_version: Mapped[str] = mapped_column(Text, nullable=False)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    side: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    strength: Mapped[float] = mapped_column(Double, nullable=False)
    meta: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")


class MetaScore(Base):
    """Meta-labelling probability and bet size scores linked to ``signals.id``."""

    __tablename__ = "meta_scores"
    __table_args__ = (
        CheckConstraint("prob >= 0.0 AND prob <= 1.0", name="ck_meta_scores_prob"),
        UniqueConstraint("signal_id", "model_version", name="uq_meta_scores_signal_model"),
        Index("ix_meta_scores_signal_id", "signal_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    signal_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    prob: Mapped[float] = mapped_column(Double, nullable=False)
    bet_size: Mapped[float] = mapped_column(Double, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Regime(Base):
    """Filtered HMM market regime probabilities and state."""

    __tablename__ = "regimes"

    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    model_version: Mapped[str] = mapped_column(Text, primary_key=True)
    probs: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    state: Mapped[int] = mapped_column(Integer, nullable=False)


class BacktestRun(Base):
    """Reproducible backtest run metadata."""

    __tablename__ = "backtest_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    strategy: Mapped[str] = mapped_column(Text, nullable=False)
    params: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    cost_config: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end: Mapped[datetime] = mapped_column("end", DateTime(timezone=True), nullable=False)
    git_hash: Mapped[str] = mapped_column(Text, nullable=False)
    feature_set_version: Mapped[int] = mapped_column(Integer, nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False, server_default="42")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")


class BacktestResult(Base):
    """Aggregated backtest metrics and artefact paths."""

    __tablename__ = "backtest_results"

    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("backtest_runs.id", ondelete="CASCADE"), primary_key=True
    )
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    equity_curve: Mapped[dict[str, Any] | list[Any] | None] = mapped_column(JSONB, nullable=True)
    trades_path: Mapped[str | None] = mapped_column(Text, nullable=True)


class Recommendation(Base):
    """Daily trade recommendations (recommendations only - never executed by a broker)."""

    __tablename__ = "recommendations"
    __table_args__ = (
        CheckConstraint(
            "action IN ('buy', 'sell', 'hold', 'exit')", name="ck_recommendations_action"
        ),
        CheckConstraint("shares >= 0", name="ck_recommendations_shares"),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_recommendations_confidence",
        ),
        CheckConstraint(
            "status IN ('pending', 'notified', 'followed', 'skipped', 'expired')",
            name="ck_recommendations_status",
        ),
        Index("ix_recommendations_ts_symbol", "ts", "symbol"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    shares: Mapped[float] = mapped_column(Double, nullable=False)
    amount_usd: Mapped[float] = mapped_column(Double, nullable=False)
    amount_gbp: Mapped[float] = mapped_column(Double, nullable=False)
    equity_pct: Mapped[float] = mapped_column(Double, nullable=False)
    stop_price: Mapped[float | None] = mapped_column(Double, nullable=True)
    target_price: Mapped[float | None] = mapped_column(Double, nullable=True)
    max_hold_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Double, nullable=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    strategy: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class JournalTrade(Base):
    """Manual trade journal entries recorded manually for the actual book."""

    __tablename__ = "journal_trades"
    __table_args__ = (
        CheckConstraint("side IN ('buy', 'sell')", name="ck_journal_trades_side"),
        CheckConstraint("shares > 0", name="ck_journal_trades_shares"),
        CheckConstraint("price > 0", name="ck_journal_trades_price"),
        Index("ix_journal_trades_symbol_executed_at", "symbol", "executed_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    recommendation_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("recommendations.id", ondelete="SET NULL"), nullable=True
    )
    executed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    side: Mapped[str] = mapped_column(Text, nullable=False)
    shares: Mapped[float] = mapped_column(Double, nullable=False)
    price: Mapped[float] = mapped_column(Double, nullable=False)
    currency: Mapped[str] = mapped_column(Text, nullable=False, server_default="USD")
    fees: Mapped[float] = mapped_column(Double, nullable=False, server_default="0")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class BookPosition(Base):
    """Point-in-time positions for the 'model' book or 'actual' book."""

    __tablename__ = "book_positions"
    __table_args__ = (
        CheckConstraint("book IN ('model', 'actual')", name="ck_book_positions_book"),
    )

    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol: Mapped[str] = mapped_column(Text, primary_key=True)
    book: Mapped[str] = mapped_column(Text, primary_key=True)
    qty: Mapped[float] = mapped_column(Double, nullable=False)
    avg_price: Mapped[float] = mapped_column(Double, nullable=False)
    market_value: Mapped[float] = mapped_column(Double, nullable=False)


class PortfolioSnapshot(Base):
    """Portfolio equity and exposure snapshots (TimescaleDB hypertable on ``ts``)."""

    __tablename__ = "portfolio_snapshots"
    __table_args__ = (
        CheckConstraint(
            "book IN ('backtest', 'model', 'actual')", name="ck_portfolio_snapshots_book"
        ),
    )

    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    book: Mapped[str] = mapped_column(Text, primary_key=True)
    equity: Mapped[float] = mapped_column(Double, nullable=False)
    cash: Mapped[float] = mapped_column(Double, nullable=False)
    gross_exposure: Mapped[float] = mapped_column(Double, nullable=False)
    net_exposure: Mapped[float] = mapped_column(Double, nullable=False)
    drawdown: Mapped[float] = mapped_column(Double, nullable=False)


class DecisionLog(Base):
    """Audit trail of recommendation decisions, risk checks, and LLM references."""

    __tablename__ = "decision_log"
    __table_args__ = (Index("ix_decision_log_symbol_ts", "symbol", "ts"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    strategy_inputs: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default="{}"
    )
    meta_prob: Mapped[float | None] = mapped_column(Double, nullable=True)
    regime: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    risk_checks: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    llm_refs: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, server_default="[]")
    recommendation_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("recommendations.id", ondelete="SET NULL"), nullable=True
    )


class SystemState(Base):
    """Persistent key-value operational state (e.g. ``entries_paused`` pause switch)."""

    __tablename__ = "system_state"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


# ---------------------------------------------------------------------------
# §4.4 LLM
# ---------------------------------------------------------------------------


class Document(Base):
    """SEC filings, filing sections, and news articles with strict ``available_at``."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("source IN ('sec', 'news')", name="ck_documents_source"),
        CheckConstraint(
            "doc_type IN ('8-K', '10-K', '10-Q', 'news')", name="ck_documents_doc_type"
        ),
        Index("ix_documents_symbol_available_at", "symbol", "available_at"),
        Index("ix_documents_source_type_available_at", "source", "doc_type", "available_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    doc_type: Mapped[str] = mapped_column(Text, nullable=False)
    symbol: Mapped[str | None] = mapped_column(Text, nullable=True)
    cik: Mapped[str | None] = mapped_column(Text, nullable=True)
    accession_no: Mapped[str | None] = mapped_column(Text, nullable=True)
    url: Mapped[str | None] = mapped_column(Text, nullable=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    text_hash: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    section: Mapped[str | None] = mapped_column(Text, nullable=True)
    parent_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=True
    )


class LLMExtraction(Base):
    """Structured Pydantic extractions cached by document, schema, prompt version, and model."""

    __tablename__ = "llm_extractions"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "schema_name",
            "prompt_version",
            "model",
            name="uq_llm_extractions_natural",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    schema_name: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_version: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    output: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    valid: Mapped[bool] = mapped_column(Boolean, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Double, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Embedding(Base):
    """Document vector embeddings indexed with pgvector HNSW (cosine ops)."""

    __tablename__ = "embeddings"

    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(Text, primary_key=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(1536), nullable=False)


class LLMCall(Base):
    """Cache and spend ledger for all LLM API calls."""

    __tablename__ = "llm_calls"

    cache_key: Mapped[str] = mapped_column(Text, primary_key=True)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_version: Mapped[str] = mapped_column(Text, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    cost_usd: Mapped[float] = mapped_column(Double, nullable=False, server_default="0")
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    response: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


# ---------------------------------------------------------------------------
# §4.5 Ops
# ---------------------------------------------------------------------------


class DataQualityCheck(Base):
    """Data-quality check results emitted by ingestion jobs."""

    __tablename__ = "data_quality_checks"
    __table_args__ = (
        CheckConstraint(
            "severity IN ('info', 'warning', 'error')", name="ck_data_quality_checks_severity"
        ),
        Index("ix_data_quality_checks_ts", "ts"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    check_name: Mapped[str] = mapped_column(Text, nullable=False)
    symbol: Mapped[str | None] = mapped_column(Text, nullable=True)
    severity: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")


class ServiceHeartbeat(Base):
    """Latest liveness heartbeat per service."""

    __tablename__ = "service_heartbeats"

    service: Mapped[str] = mapped_column(Text, primary_key=True)
    ts: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    status: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")


class Alert(Base):
    """Operational and monitoring alerts."""

    __tablename__ = "alerts"
    __table_args__ = (
        CheckConstraint(
            "severity IN ('info', 'warning', 'error', 'critical')", name="ck_alerts_severity"
        ),
        Index("ix_alerts_ts", "ts"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    source: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[str] = mapped_column(Text, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
