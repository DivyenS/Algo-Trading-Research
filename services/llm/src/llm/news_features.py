"""Point-in-time news & earnings features.

Uses ONLY documents with ``available_at <= ts`` so every feature is guaranteed
look-ahead-free for both live ``GET /features/news?symbol=&ts=`` and variant (c).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sqlalchemy import Engine, select

from common.db import create_session_factory, session_scope
from common.models import Document, LLMExtraction
from common.time_utils import ensure_utc
from llm.baselines import extract_news_baseline, loughran_mcdonald_sentiment

EVENT_TYPE_TO_ID: dict[str, int] = {
    "none": 0,
    "earnings": 1,
    "guidance": 2,
    "m_and_a": 3,
    "regulatory": 4,
    "legal": 5,
    "product": 6,
    "management": 7,
    "analyst_rating": 8,
    "macro": 9,
    "other": 10,
}


class NewsFeaturesResponse(BaseModel):
    """Point-in-time news features returned by ``GET /features/news?symbol=&ts=``."""

    symbol: str
    ts: datetime
    mean_sentiment_3d: float
    news_count_3d: int
    news_count_20d: int
    latest_event_type: str
    latest_event_type_id: int
    days_since_last_earnings: float
    is_new_information_ratio: float
    latest_earnings_tone: float


def compute_news_features_point_in_time(
    docs_df: pd.DataFrame,
    *,
    symbol: str,
    ts: datetime,
) -> NewsFeaturesResponse:
    """Compute news features at ``(symbol, ts)`` using ``available_at <= ts``."""
    sym = symbol.strip().upper()
    as_of = ensure_utc(ts)

    if docs_df.empty:
        return NewsFeaturesResponse(
            symbol=sym,
            ts=as_of,
            mean_sentiment_3d=0.0,
            news_count_3d=0,
            news_count_20d=0,
            latest_event_type="none",
            latest_event_type_id=0,
            days_since_last_earnings=365.0,
            is_new_information_ratio=0.0,
            latest_earnings_tone=0.0,
        )

    df = docs_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["available_at"] = pd.to_datetime(df["available_at"], utc=True)

    # STRICT POINT-IN-TIME FILTER: available_at <= ts
    sub = df.loc[(df["symbol"] == sym) & (df["available_at"] <= pd.Timestamp(as_of))]
    if sub.empty:
        return NewsFeaturesResponse(
            symbol=sym,
            ts=as_of,
            mean_sentiment_3d=0.0,
            news_count_3d=0,
            news_count_20d=0,
            latest_event_type="none",
            latest_event_type_id=0,
            days_since_last_earnings=365.0,
            is_new_information_ratio=0.0,
            latest_earnings_tone=0.0,
        )

    sub = sub.sort_values("available_at")
    ts_3d = pd.Timestamp(as_of - timedelta(days=3))
    ts_20d = pd.Timestamp(as_of - timedelta(days=20))

    news_rows = sub.loc[sub["doc_type"] == "news"]
    news_3d = news_rows.loc[news_rows["available_at"] > ts_3d]
    news_20d = news_rows.loc[news_rows["available_at"] > ts_20d]

    count_3d = len(news_3d)
    count_20d = len(news_20d)

    if count_3d > 0 and "sentiment" in news_3d.columns:
        vals_3d = news_3d["sentiment"].dropna().to_numpy(dtype=np.float64)
        mean_sent_3d = float(np.mean(vals_3d)) if len(vals_3d) > 0 else 0.0
    else:
        mean_sent_3d = 0.0

    if count_20d > 0 and "event_type" in news_20d.columns:
        latest_et = str(news_20d.iloc[-1]["event_type"] or "other").lower()
    elif not news_rows.empty and "event_type" in news_rows.columns:
        latest_et = str(news_rows.iloc[-1]["event_type"] or "other").lower()
    else:
        latest_et = "none"
    latest_et_id = EVENT_TYPE_TO_ID.get(latest_et, EVENT_TYPE_TO_ID["other"])

    if count_20d > 0 and "is_new_information" in news_20d.columns:
        new_flags = news_20d["is_new_information"].dropna().astype(bool).to_numpy()
        new_info_ratio = float(np.mean(new_flags)) if len(new_flags) > 0 else 0.0
    else:
        new_info_ratio = 0.0

    # Earnings documents: SEC 8-K OR news classified as 'earnings'
    is_earn_mask = sub["doc_type"] == "8-K"
    if "event_type" in sub.columns:
        is_earn_mask = is_earn_mask | (sub["event_type"].astype(str).str.lower() == "earnings")
    earn_rows = sub.loc[is_earn_mask]

    if not earn_rows.empty:
        last_earn = earn_rows.iloc[-1]
        last_earn_ts = pd.Timestamp(last_earn["available_at"]).to_pydatetime()
        days_since = min(365.0, max(0.0, (as_of - last_earn_ts).total_seconds() / 86400.0))
        raw_tone = (
            last_earn.get("tone") if "tone" in earn_rows.columns else last_earn.get("sentiment")
        )
        latest_earn_tone = float(raw_tone) if raw_tone is not None and pd.notna(raw_tone) else 0.0
    else:
        days_since = 365.0
        latest_earn_tone = 0.0

    return NewsFeaturesResponse(
        symbol=sym,
        ts=as_of,
        mean_sentiment_3d=round(mean_sent_3d, 6),
        news_count_3d=count_3d,
        news_count_20d=count_20d,
        latest_event_type=latest_et,
        latest_event_type_id=latest_et_id,
        days_since_last_earnings=round(days_since, 4),
        is_new_information_ratio=round(new_info_ratio, 6),
        latest_earnings_tone=round(latest_earn_tone, 6),
    )


def query_news_features_from_db(
    engine: Engine,
    *,
    symbol: str,
    ts: datetime,
) -> NewsFeaturesResponse:
    """Query Postgres ``documents`` + ``llm_extractions`` with ``available_at <= ts``."""
    sym = symbol.strip().upper()
    as_of = ensure_utc(ts)
    lookback_start = as_of - timedelta(days=366)
    sf = create_session_factory(engine)

    with session_scope(sf) as session:
        docs = session.scalars(
            select(Document)
            .where(
                Document.symbol == sym,
                Document.available_at <= as_of,
                Document.available_at >= lookback_start,
                Document.doc_type.in_(["news", "8-K"]),
            )
            .order_by(Document.available_at)
        ).all()

        if not docs:
            return compute_news_features_point_in_time(pd.DataFrame(), symbol=sym, ts=as_of)

        doc_ids = [int(d.id) for d in docs]
        ext_rows = session.scalars(
            select(LLMExtraction).where(
                LLMExtraction.document_id.in_(doc_ids),
                LLMExtraction.valid.is_(True),
            )
        ).all()
        ext_by_doc: dict[int, dict[str, Any]] = {}
        for ext in ext_rows:
            # Prefer LLM extractions over baseline if both exist for the same doc
            prev = ext_by_doc.get(int(ext.document_id))
            if prev is None or "loughran_mcdonald" in str(prev.get("_model", "")):
                ext_by_doc[int(ext.document_id)] = {
                    **dict(ext.output or {}),
                    "_model": ext.model,
                    "_schema": ext.schema_name,
                }

        records: list[dict[str, Any]] = []
        for d in docs:
            ext_out = ext_by_doc.get(int(d.id))
            if d.doc_type == "news":
                if ext_out is not None and ext_out.get("_schema") == "NewsEvent":
                    sent = float(ext_out.get("sentiment", 0.0))
                    ev_type = str(ext_out.get("event_type", "other"))
                    is_new = bool(ext_out.get("is_new_information", True))
                else:
                    base = extract_news_baseline(d.text, symbol=sym)
                    sent = base.sentiment
                    ev_type = base.event_type
                    is_new = base.is_new_information
                records.append(
                    {
                        "symbol": sym,
                        "doc_type": "news",
                        "available_at": ensure_utc(d.available_at),
                        "sentiment": sent,
                        "tone": sent,
                        "event_type": ev_type,
                        "is_new_information": is_new,
                    }
                )
            else:
                if ext_out is not None and ext_out.get("_schema") == "EarningsRelease":
                    tone = float(ext_out.get("tone", 0.0))
                else:
                    tone = loughran_mcdonald_sentiment(d.text).score
                records.append(
                    {
                        "symbol": sym,
                        "doc_type": "8-K",
                        "available_at": ensure_utc(d.available_at),
                        "sentiment": tone,
                        "tone": tone,
                        "event_type": "earnings",
                        "is_new_information": True,
                    }
                )

    return compute_news_features_point_in_time(pd.DataFrame(records), symbol=sym, ts=as_of)
