"""Lazy Prices strategy: YoY 10-K Item 1A & Item 7 similarity (embedding + TF-IDF baseline).

Implements Cohen, Malloy & Nguyen (2020) "Lazy Prices":
- Computes cosine similarity between each company's current 10-K Item 1A / Item 7 sections and
  its prior annual 10-K using BOTH document embeddings and a causal pair-wise TF-IDF
  cosine baseline.
- Monthly portfolio at XNYS month-end: long the most-similar quintile (non-changers), avoid
  (or optionally short) the least-similar quintile (big changers).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sqlalchemy import Engine, select

from common.config import load_yaml_config
from common.db import create_session_factory, session_scope
from common.models import Document, Embedding
from common.time_utils import ensure_utc, to_ny
from engine.strategies._helpers import (
    is_month_end_trading_day,
    load_etf_symbols,
    normalize_bars_multiindex,
    pivot_bars_ohlc,
)
from engine.strategies.base import register_strategy, validate_signals_frame

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def load_lazy_prices_config() -> dict[str, Any]:
    """Load ``lazy_prices`` parameters from ``config/strategies.yaml``."""
    cfg = load_yaml_config("strategies.yaml")
    return dict(cfg.get("lazy_prices") or {})


def _local_hash_vec(text: str, dim: int = 1536) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float64)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    counts: dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    for i in range(len(tokens) - 1):
        bg = f"{tokens[i]}_{tokens[i + 1]}"
        counts[bg] = counts.get(bg, 0) + 1
    for feat, cnt in counts.items():
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign * (1.0 + math.log(float(cnt)))
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    return vec


def _vec_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def tfidf_pair_cosine(prior_text: str, current_text: str) -> float:
    """Causal TF-IDF cosine similarity fitted ONLY on ``[prior_text, current_text]``."""
    if not prior_text.strip() or not current_text.strip():
        return 0.0
    vec = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=20000
    )
    try:
        mat = vec.fit_transform([prior_text, current_text])
    except ValueError:
        return 0.0
    sim = float((mat[0] @ mat[1].T).toarray()[0, 0])
    return float(np.clip(sim, 0.0, 1.0))


def compute_lazy_prices_similarities(
    filings_df: pd.DataFrame,
    *,
    embeddings_map: Mapping[int, Sequence[float]] | None = None,
    min_days_between_annual: int = 180,
    sections: Sequence[str] = ("item_1a", "item_7"),
) -> pd.DataFrame:
    """Compute YoY 10-K section cosine similarities (embedding & TF-IDF baseline).

    Input ``filings_df`` requires columns ``[document_id, symbol, available_at, section, text]``.
    Causal: each filing is compared ONLY against the immediately preceding annual 10-K
    of the same symbol and section with ``available_at_prev < available_at``.
    """
    out_cols = [
        "symbol",
        "available_at",
        "prior_available_at",
        "current_doc_id",
        "prior_doc_id",
        "embedding_similarity",
        "tfidf_similarity",
        "sections_compared",
    ]
    if filings_df.empty:
        return pd.DataFrame(columns=out_cols)

    allowed_sec = {s.lower() for s in sections}
    df = filings_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["section"] = df["section"].astype(str).str.strip().str.lower()
    df["available_at"] = pd.to_datetime(df["available_at"], utc=True)
    df = df.loc[df["section"].isin(allowed_sec)].sort_values(["symbol", "section", "available_at"])
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    sec_pairs: list[dict[str, Any]] = []
    for (sym, sec), grp in df.groupby(["symbol", "section"], sort=True):
        rows = list(grp.itertuples(index=False))
        prev_row: Any = None
        for cur in rows:
            if prev_row is None:
                prev_row = cur
                continue
            gap_days = (cur.available_at - prev_row.available_at).total_seconds() / 86400.0
            if gap_days < float(min_days_between_annual):
                # Skip rapid amendments/duplicates; retain latest for next year's comparison
                prev_row = cur
                continue

            cur_id = int(getattr(cur, "document_id", 0))
            prev_id = int(getattr(prev_row, "document_id", 0))
            if embeddings_map and cur_id in embeddings_map and prev_id in embeddings_map:
                v_cur = np.asarray(embeddings_map[cur_id], dtype=np.float64)
                v_prev = np.asarray(embeddings_map[prev_id], dtype=np.float64)
            else:
                v_cur = _local_hash_vec(str(cur.text))
                v_prev = _local_hash_vec(str(prev_row.text))

            emb_sim = _vec_cosine(v_prev, v_cur)
            tf_sim = tfidf_pair_cosine(str(prev_row.text), str(cur.text))
            sec_pairs.append(
                {
                    "symbol": str(sym),
                    "section": str(sec),
                    "available_at": cur.available_at,
                    "prior_available_at": prev_row.available_at,
                    "current_doc_id": cur_id,
                    "prior_doc_id": prev_id,
                    "embedding_similarity": emb_sim,
                    "tfidf_similarity": tf_sim,
                }
            )
            prev_row = cur

    if not sec_pairs:
        return pd.DataFrame(columns=out_cols)

    pair_df = pd.DataFrame(sec_pairs)
    agg = (
        pair_df.groupby(["symbol", "available_at"], as_index=False)
        .agg(
            prior_available_at=("prior_available_at", "min"),
            current_doc_id=("current_doc_id", "min"),
            prior_doc_id=("prior_doc_id", "min"),
            embedding_similarity=("embedding_similarity", "mean"),
            tfidf_similarity=("tfidf_similarity", "mean"),
            sections_compared=("section", "count"),
        )
        .sort_values(["available_at", "symbol"])
        .reset_index(drop=True)
    )
    return agg[out_cols]


def load_10k_sections_from_db(
    engine: Engine,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    embedding_model: str | None = None,
) -> tuple[pd.DataFrame, dict[int, list[float]]]:
    """Load 10-K ``item_1a`` & ``item_7`` child documents and optional embeddings from DB."""
    sf = create_session_factory(engine)
    with session_scope(sf) as session:
        stmt = (
            select(
                Document.id,
                Document.symbol,
                Document.available_at,
                Document.section,
                Document.text,
            )
            .where(
                Document.source == "sec",
                Document.doc_type == "10-K",
                Document.section.in_(["item_1a", "item_7"]),
                Document.symbol.is_not(None),
            )
            .order_by(Document.symbol, Document.available_at)
        )
        if start is not None:
            stmt = stmt.where(Document.available_at >= ensure_utc(start))
        if end is not None:
            stmt = stmt.where(Document.available_at <= ensure_utc(end))
        rows = session.execute(stmt).all()

        doc_ids = [int(r.id) for r in rows]
        emb_map: dict[int, list[float]] = {}
        if doc_ids:
            emb_stmt = select(Embedding.document_id, Embedding.embedding).where(
                Embedding.document_id.in_(doc_ids)
            )
            if embedding_model:
                emb_stmt = emb_stmt.where(Embedding.model == embedding_model)
            for did, vec in session.execute(emb_stmt).all():
                emb_map[int(did)] = [float(x) for x in vec]

    if not rows:
        return (
            pd.DataFrame(columns=["document_id", "symbol", "available_at", "section", "text"]),
            {},
        )
    df = pd.DataFrame(
        [
            {
                "document_id": int(r.id),
                "symbol": str(r.symbol).strip().upper(),
                "available_at": ensure_utc(r.available_at),
                "section": str(r.section).lower(),
                "text": str(r.text),
            }
            for r in rows
        ]
    )
    df["available_at"] = pd.to_datetime(df["available_at"], utc=True)
    return df, emb_map


class LazyPricesStrategy:
    """Monthly 10-K YoY similarity strategy: long non-changers (top quintile)."""

    def __init__(
        self,
        *,
        similarities_df: pd.DataFrame | None = None,
        score_column: Literal["embedding_similarity", "tfidf_similarity"] = "embedding_similarity",
        top_quintile: float | None = None,
        bottom_quintile: float | None = None,
        allow_short: bool | None = None,
        max_filing_age_days: int | None = None,
        min_cross_section: int = 5,
        trade_etfs: bool = False,
        strategy_name: str = "lazy_prices",
        membership_by_date: Callable[[date], frozenset[str]] | None = None,
    ) -> None:
        cfg = load_lazy_prices_config()
        self._sim_df = similarities_df.copy() if similarities_df is not None else None
        self.score_column = score_column
        self.top_quintile = float(
            top_quintile if top_quintile is not None else cfg.get("top_quintile", 0.20)
        )
        self.bottom_quintile = float(
            bottom_quintile if bottom_quintile is not None else cfg.get("bottom_quintile", 0.20)
        )
        self.allow_short = bool(
            allow_short if allow_short is not None else cfg.get("allow_short", False)
        )
        self.max_filing_age_days = int(
            max_filing_age_days
            if max_filing_age_days is not None
            else cfg.get("max_filing_age_days", 400)
        )
        self.min_cross_section = int(min_cross_section)
        self.trade_etfs = bool(trade_etfs)
        self._strategy_name = str(strategy_name)
        self._etfs = load_etf_symbols()
        self.membership_by_date = membership_by_date

    @property
    def name(self) -> str:
        return self._strategy_name

    @property
    def version(self) -> str:
        return "1.0"

    @property
    def timeframe(self) -> Literal["1Day", "1Min"]:
        return "1Day"

    @property
    def rebalance_mode(self) -> Literal["always", "entry_exit"]:
        return "always"

    def required_features(self) -> list[str]:
        return []

    def _compute_target_weights(self, bars: pd.DataFrame) -> pd.DataFrame:
        if bars.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"), dtype="float64")

        norm_bars = normalize_bars_multiindex(bars)
        _, _, _, close_wide = pivot_bars_ohlc(norm_bars)
        timestamps = pd.DatetimeIndex(close_wide.index)
        all_syms = sorted(str(s).strip().upper() for s in close_wide.columns)
        zero_wide = pd.DataFrame(0.0, index=timestamps, columns=all_syms, dtype="float64")
        if self._sim_df is None or self._sim_df.empty or len(timestamps) == 0:
            return zero_wide

        symbols = [s for s in all_syms if self.trade_etfs or s not in self._etfs]
        sym_set = set(symbols)
        if not sym_set:
            return zero_wide

        sim = self._sim_df.copy()
        sim["symbol"] = sim["symbol"].astype(str).str.strip().str.upper()
        sim["available_at"] = pd.to_datetime(sim["available_at"], utc=True)
        sim[self.score_column] = sim[self.score_column].astype("float64")
        sim = sim.loc[sim["symbol"].isin(sym_set)].sort_values("available_at")
        if sim.empty:
            return zero_wide

        rebal_mask = np.asarray([is_month_end_trading_day(ts) for ts in timestamps], dtype=bool)
        max_age = pd.Timedelta(days=self.max_filing_age_days)
        sym_to_col = {s: idx for idx, s in enumerate(all_syms)}
        weights = np.zeros((len(timestamps), len(all_syms)), dtype=np.float64)

        cur_weights: dict[str, float] = {}
        for t_idx, ts in enumerate(timestamps):
            allowed_members: frozenset[str] | None = (
                self.membership_by_date(to_ny(pd.Timestamp(ts).to_pydatetime()).date())
                if self.membership_by_date is not None
                else None
            )
            if rebal_mask[t_idx]:
                eligible = sim.loc[
                    (sim["available_at"] <= ts) & ((ts - sim["available_at"]) <= max_age)
                ]
                latest = eligible.groupby("symbol", as_index=False).last()
                valid_syms = {
                    s
                    for s in latest["symbol"].tolist()
                    if pd.notna(close_wide.loc[ts, s])
                    and (allowed_members is None or s in allowed_members)
                }
                latest = latest.loc[latest["symbol"].isin(valid_syms)]

                cur_weights = {}
                if len(latest) >= self.min_cross_section:
                    ranked = latest.sort_values(
                        [self.score_column, "symbol"], ascending=[False, True]
                    )
                    k_long = max(1, math.floor(len(ranked) * self.top_quintile))
                    longs = ranked.head(k_long)["symbol"].tolist()
                    w_long = 1.0 / float(len(longs))
                    for sym in longs:
                        cur_weights[sym] = w_long

                    if self.allow_short:
                        k_short = max(1, math.floor(len(ranked) * self.bottom_quintile))
                        shorts = [
                            s
                            for s in ranked.tail(k_short)["symbol"].tolist()
                            if s not in cur_weights
                        ]
                        if shorts:
                            w_short = -1.0 / float(len(shorts))
                            for sym in shorts:
                                cur_weights[sym] = w_short
            elif allowed_members is not None and cur_weights:
                # Exit removed/delisted names between monthly rebalances
                removed = [s for s in cur_weights if s not in allowed_members]
                for s in removed:
                    cur_weights.pop(s, None)

            for sym, w_val in cur_weights.items():
                if abs(w_val) > 1e-12:
                    weights[t_idx, sym_to_col[sym]] = w_val

        return pd.DataFrame(weights, index=timestamps, columns=all_syms, dtype="float64")

    def target_weights(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Return signed wide ``(ts x symbol)`` target weights for backtesting & combining."""
        del feats
        return self._compute_target_weights(bars)

    def rebalance_mask(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.Series[bool]:
        """Rebalance on bars where target Lazy Prices holdings change."""
        del feats
        w = self._compute_target_weights(bars)
        if w.empty:
            return pd.Series(dtype="bool", index=w.index, name="rebalance")
        mask = w.ne(w.shift(1).fillna(0.0)).any(axis=1)
        return mask.astype("bool").rename("rebalance")

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Generate monthly Lazy Prices signals using only filings with ``available_at <= t``."""
        del feats
        w_df = self._compute_target_weights(bars)
        if w_df.empty:
            return validate_signals_frame(
                pd.DataFrame(columns=["symbol", "ts", "side", "strength"])
            )
        w_arr = w_df.to_numpy(dtype=np.float64)
        timestamps = w_df.index
        symbols = list(w_df.columns)
        rows: list[dict[str, Any]] = []
        for t_idx in range(len(timestamps)):
            nz = np.flatnonzero(np.abs(w_arr[t_idx]) > 1e-12)
            for j in nz:
                w_val = float(w_arr[t_idx, j])
                rows.append(
                    {
                        "symbol": symbols[j],
                        "ts": timestamps[t_idx],
                        "side": 1 if w_val > 0 else -1,
                        "strength": abs(w_val),
                    }
                )
        return validate_signals_frame(
            pd.DataFrame(rows, columns=["symbol", "ts", "side", "strength"])
        )


register_strategy(LazyPricesStrategy(), overwrite=True)
