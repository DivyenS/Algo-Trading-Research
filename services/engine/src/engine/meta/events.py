"""Primary entry event generation and causal meta-feature builder.

Every meta-feature computed for an event at timestamp ``ts`` uses ONLY information observable
at or before ``ts`` (including forward-only HMM regime probabilities and completed
prior trades whose barrier expiry ``t1 < ts``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from common.db import create_session_factory, session_scope
from common.models import Document, LLMExtraction
from common.time_utils import ensure_utc
from engine.ml.hmm_regime import build_regime_observations
from engine.strategies._helpers import load_etf_symbols, normalize_bars_multiindex, pivot_bars_ohlc

META_INDICATOR_COLUMNS: tuple[str, ...] = (
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "mom_12_1",
    "rsi_2",
    "rsi_14",
    "adx_14",
    "bb_pct_b_20_2",
    "donchian_pos_20",
    "atr_pct_14",
    "rvol_20",
    "rvol_ratio_20_60",
    "vol_zscore_20",
    "close_vs_sma_50",
    "close_vs_sma_200",
    "sma_50_vs_200",
)

DEFAULT_PRIMARY_STRATEGIES: tuple[str, ...] = (
    "trend_ma_adx",
    "xs_momentum",
    "bb_rsi2_meanrev",
    "donchian_turtle",
    "pairs_kalman",
    "lgbm_ranker",
    "seq_triple_barrier",
)

MAX_REGIME_STATES: int = 4


def extract_entry_events_from_weights(
    strategy_name: str,
    target_weights: pd.DataFrame,
    *,
    strategy_version: str = "1.0",
    rebalance_mask: pd.Series[bool] | None = None,
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Extract primary entry events from a wide ``(ts x symbol)`` signed weight matrix.

    An entry event is emitted at ``(symbol, ts)`` whenever:
    - the strategy transitions from flat/opposite side into a non-zero position, OR
    - ``rebalance_mask`` is True at ``ts`` and the symbol holds a non-zero target weight.
    """
    if target_weights.empty:
        return pd.DataFrame(
            columns=[
                "ts",
                "symbol",
                "strategy",
                "strategy_version",
                "side",
                "strength",
                "base_weight",
            ]
        )

    w_df = target_weights.sort_index().astype("float64")
    timestamps = pd.DatetimeIndex(pd.to_datetime(w_df.index, utc=True))
    symbols = [str(c).strip().upper() for c in w_df.columns]
    w_arr = w_df.to_numpy(dtype=np.float64)
    n_bars, n_syms = w_arr.shape

    rebal_arr = (
        rebalance_mask.reindex(timestamps, fill_value=False).to_numpy(dtype=bool)
        if rebalance_mask is not None
        else np.zeros(n_bars, dtype=bool)
    )

    rows: list[dict[str, Any]] = []
    prev_sign = np.zeros(n_syms, dtype=np.int8)

    for t in range(n_bars):
        row = w_arr[t]
        cur_sign = np.where(row > eps, 1, np.where(row < -eps, -1, 0)).astype(np.int8)
        is_entry = (cur_sign != 0) & ((cur_sign != prev_sign) | bool(rebal_arr[t]))
        entry_idxs = np.flatnonzero(is_entry)
        if len(entry_idxs) > 0:
            ts_val = timestamps[t]
            for j in entry_idxs:
                bw = float(row[j])
                rows.append(
                    {
                        "ts": ts_val,
                        "symbol": symbols[j],
                        "strategy": strategy_name,
                        "strategy_version": strategy_version,
                        "side": int(cur_sign[j]),
                        "strength": min(1.0, abs(bw)),
                        "base_weight": bw,
                    }
                )
        prev_sign = cur_sign

    if not rows:
        return pd.DataFrame(
            columns=[
                "ts",
                "symbol",
                "strategy",
                "strategy_version",
                "side",
                "strength",
                "base_weight",
            ]
        )

    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["side"] = df["side"].astype("int8")
    df["strength"] = df["strength"].astype("float64")
    df["base_weight"] = df["base_weight"].astype("float64")
    return df.sort_values(["ts", "strategy", "symbol"]).reset_index(drop=True)


def collect_primary_events(
    strategy_weights: Mapping[str, pd.DataFrame],
    *,
    rebalance_masks: Mapping[str, pd.Series[bool] | None] | None = None,
    strategy_versions: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Collect and unify entry events across all primary strategies into one events table."""
    masks = rebalance_masks or {}
    versions = strategy_versions or {}
    parts: list[pd.DataFrame] = []
    for name in sorted(strategy_weights.keys()):
        w_df = strategy_weights[name]
        ev = extract_entry_events_from_weights(
            name,
            w_df,
            strategy_version=versions.get(name, "1.0"),
            rebalance_mask=masks.get(name),
        )
        if not ev.empty:
            parts.append(ev)

    if not parts:
        return pd.DataFrame(
            columns=[
                "ts",
                "symbol",
                "strategy",
                "strategy_version",
                "side",
                "strength",
                "base_weight",
            ]
        )
    merged = pd.concat(parts, ignore_index=True)
    return merged.sort_values(["ts", "strategy", "symbol"]).reset_index(drop=True)


def build_market_context_frame(
    bars: pd.DataFrame,
    *,
    regimes_df: pd.DataFrame | None = None,
    benchmark_symbol: str = "SPY",
    exclude_breadth_symbols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build causal daily market context frame indexed by UTC ``ts``.

    Columns:
    - ``prob_state_0 .. prob_state_3`` (from forward-only ``hmm_regime`` if provided)
    - ``spy_rvol_20_pct_252``: trailing 252-day percentile rank of SPY 20d volatility
    - ``spy_above_sma200``: ``1.0`` iff SPY ``close > SMA(200)``, else ``0.0``
    - ``breadth_above_sma50``: fraction of stocks with ``close > SMA(50)``
    """
    norm = normalize_bars_multiindex(bars)
    _, _, _, close_w = pivot_bars_ohlc(norm)
    close_w = close_w.sort_index()
    timestamps = pd.DatetimeIndex(close_w.index)
    bench = benchmark_symbol.strip().upper()

    if bench in close_w.columns:
        spy_c = close_w[bench].astype("float64")
        spy_ret = spy_c.pct_change()
        spy_rvol = spy_ret.rolling(20, min_periods=20).std(ddof=1) * math.sqrt(252.0)
        # Causal trailing 252-day percentile rank of current day's rvol
        rvol_arr = spy_rvol.to_numpy(dtype=np.float64)
        pct_arr = np.full(len(rvol_arr), 0.5, dtype=np.float64)
        for t in range(len(rvol_arr)):
            cur = rvol_arr[t]
            if not np.isfinite(cur):
                continue
            lo = max(0, t - 251)
            window = rvol_arr[lo : t + 1]
            valid = window[np.isfinite(window)]
            if len(valid) >= 20:
                pct_arr[t] = float(np.mean(valid <= cur))
        spy_sma200 = spy_c.rolling(200, min_periods=200).mean()
        spy_above = np.where(spy_sma200.notna(), (spy_c > spy_sma200).astype(np.float64), 0.5)
    else:
        pct_arr = np.full(len(timestamps), 0.5, dtype=np.float64)
        spy_above = np.full(len(timestamps), 0.5, dtype=np.float64)

    excl = (
        list(exclude_breadth_symbols)
        if exclude_breadth_symbols is not None
        else sorted(load_etf_symbols())
    )
    if bench in close_w.columns:
        obs = build_regime_observations(bars, benchmark_symbol=bench, exclude_symbols=excl)
        breadth = obs["breadth_above_sma50"].reindex(timestamps).fillna(0.5).astype("float64")
    else:
        breadth = pd.Series(0.5, index=timestamps, dtype="float64")

    ctx = pd.DataFrame(
        {
            "spy_rvol_20_pct_252": pct_arr,
            "spy_above_sma200": spy_above,
            "breadth_above_sma50": breadth.to_numpy(dtype=np.float64),
        },
        index=timestamps,
        dtype="float64",
    )
    ctx.index.name = "ts"

    # Merge forward-only HMM regime probabilities on exact timestamp (or ffill <= ts)
    for k in range(MAX_REGIME_STATES):
        ctx[f"prob_state_{k}"] = 1.0 / float(MAX_REGIME_STATES)

    if regimes_df is not None and not regimes_df.empty:
        reg = regimes_df.copy()
        reg.index = pd.to_datetime(reg.index, utc=True)
        reg = reg.sort_index()
        aligned = reg.reindex(timestamps, method="ffill")
        prob_cols = [c for c in aligned.columns if c.startswith("prob_state_")]
        if prob_cols:
            for k in range(MAX_REGIME_STATES):
                col = f"prob_state_{k}"
                if col in aligned.columns:
                    ctx[col] = aligned[col].fillna(0.0).astype("float64")
                else:
                    ctx[col] = 0.0
    return ctx


def _compute_causal_strategy_history_features(
    events: pd.DataFrame,
    *,
    completed_outcomes: pd.DataFrame | None = None,
    hit_rate_window: int = 20,
    min_completed_trades: int = 5,
) -> pd.DataFrame:
    """Compute causal ``days_since_last_signal`` and ``strategy_rolling_20_hit_rate``.

    Look-ahead rule:
    ``strategy_rolling_20_hit_rate`` at event timestamp ``ts`` uses ONLY historical events of
    the same strategy whose barrier expiry timestamp ``t1 < ts`` strictly!
    """
    n_ev = len(events)
    days_since = np.full(n_ev, 252.0, dtype=np.float64)
    hit_rate = np.full(n_ev, 0.5, dtype=np.float64)

    ts_arr = pd.to_datetime(events["ts"], utc=True).to_numpy()
    strat_arr = events["strategy"].astype(str).to_numpy()

    # Days_since_last_signal per strategy (strictly < ts; simultaneous events share prior ts)
    for strat in np.unique(strat_arr):
        idxs = np.flatnonzero(strat_arr == strat)
        order = idxs[np.argsort(ts_arr[idxs], kind="mergesort")]
        prev_distinct_ts: pd.Timestamp | None = None
        cur_batch_ts: pd.Timestamp | None = None
        for idx in order:
            cur_ts = pd.Timestamp(ts_arr[idx])
            if cur_batch_ts is None or cur_ts != cur_batch_ts:
                if cur_batch_ts is not None:
                    prev_distinct_ts = cur_batch_ts
                cur_batch_ts = cur_ts
            if prev_distinct_ts is not None:
                delta_days = float((cur_ts - prev_distinct_ts).total_seconds() / 86400.0)
                days_since[idx] = min(252.0, max(0.0, delta_days))

    # Strategy_rolling_20_hit_rate using completed trades with t1 < ts
    if completed_outcomes is not None and not completed_outcomes.empty:
        req_cols = {"strategy", "t1", "label"}
        if req_cols.issubset(completed_outcomes.columns):
            comp = completed_outcomes.loc[:, ["strategy", "t1", "label"]].dropna().copy()
            comp["t1"] = pd.to_datetime(comp["t1"], utc=True)
            for strat in np.unique(strat_arr):
                sub = comp.loc[comp["strategy"] == strat].sort_values("t1")
                if sub.empty:
                    continue
                t1_ns = pd.DatetimeIndex(sub["t1"]).as_unit("ns").asi8
                labels = sub["label"].to_numpy(dtype=np.float64)
                ev_ts_ns = (
                    pd.DatetimeIndex(pd.to_datetime(events["ts"], utc=True)).as_unit("ns").asi8
                )
                idxs = np.flatnonzero(strat_arr == strat)
                for idx in idxs:
                    cur_ns = int(ev_ts_ns[idx])
                    # T1 < ts -> searchsorted(..., side="left")
                    pos = int(np.searchsorted(t1_ns, cur_ns, side="left"))
                    if pos >= min_completed_trades:
                        lo = max(0, pos - hit_rate_window)
                        hit_rate[idx] = float(np.mean(labels[lo:pos]))

    return pd.DataFrame(
        {
            "days_since_last_signal": days_since,
            "strategy_rolling_20_hit_rate": hit_rate,
        },
        index=events.index,
        dtype="float64",
    )


def build_meta_feature_matrix(
    events: pd.DataFrame,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    *,
    regimes_df: pd.DataFrame | None = None,
    completed_outcomes: pd.DataFrame | None = None,
    strategy_names: Sequence[str] = DEFAULT_PRIMARY_STRATEGIES,
    llm_news_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble the complete strictly-causal meta-feature matrix aligned to ``events.index``.

    Includes:
    1. Event-time symbol indicators from ``FEATURE_SET_VERSION=1`` + signal side & strength
    2. Forward-only HMM regime probabilities (``prob_state_0..3``), SPY 252d vol percentile,
       ``spy_above_sma200``, and market breadth ``breadth_above_sma50``
    3. Cross-strategy agreement/opposition counts at ``(symbol, ts)``, causal
       ``days_since_last_signal``, and completed ``strategy_rolling_20_hit_rate``
    4. One-hot strategy identity columns (``strat_<name>``)
    5. LLM news features (if provided)
    """
    ordered_strats = sorted({str(s) for s in strategy_names})
    if events.empty:
        base_cols = (
            list(META_INDICATOR_COLUMNS)
            + [
                "signal_side",
                "signal_strength",
                "prob_state_0",
                "prob_state_1",
                "prob_state_2",
                "prob_state_3",
                "spy_rvol_20_pct_252",
                "spy_above_sma200",
                "breadth_above_sma50",
                "n_strategies_agreeing",
                "n_strategies_opposing",
                "days_since_last_signal",
                "strategy_rolling_20_hit_rate",
            ]
            + [f"strat_{s}" for s in ordered_strats]
        )
        return pd.DataFrame(columns=base_cols, index=events.index, dtype="float64")

    ev = events.copy()
    ev["symbol"] = ev["symbol"].astype(str).str.strip().str.upper()
    ev["ts"] = pd.to_datetime(ev["ts"], utc=True)

    # Symbol-level indicators at exact (symbol, ts)
    pair_idx = pd.MultiIndex.from_arrays(
        [ev["symbol"].tolist(), ev["ts"].tolist()], names=["symbol", "ts"]
    )
    ind_df = features.reindex(columns=list(META_INDICATOR_COLUMNS)).reindex(pair_idx)
    ind_df.index = ev.index
    ind_df = ind_df.astype("float64")
    ind_df["signal_side"] = ev["side"].astype("float64")
    ind_df["signal_strength"] = ev["strength"].astype("float64")

    # Causal market context + forward-only HMM regime probabilities
    ctx = build_market_context_frame(bars, regimes_df=regimes_df)
    ctx_aligned = ctx.reindex(ev["ts"].tolist())
    ctx_aligned.index = ev.index

    # Cross-strategy agreement & opposition counts at exact (symbol, ts)
    agree_counts: dict[tuple[str, pd.Timestamp, int], int] = {}
    for sym, ts_v, side_v, _strat in zip(
        ev["symbol"].tolist(),
        ev["ts"].tolist(),
        ev["side"].astype(int).tolist(),
        ev["strategy"].astype(str).tolist(),
        strict=True,
    ):
        key = (sym, pd.Timestamp(ts_v), side_v)
        agree_counts[key] = agree_counts.get(key, 0) + 1

    n_agree = [
        float(agree_counts.get((sym, pd.Timestamp(ts_v), side_v), 1))
        for sym, ts_v, side_v in zip(
            ev["symbol"].tolist(),
            ev["ts"].tolist(),
            ev["side"].astype(int).tolist(),
            strict=True,
        )
    ]
    n_oppose = [
        float(agree_counts.get((sym, pd.Timestamp(ts_v), -side_v), 0))
        for sym, ts_v, side_v in zip(
            ev["symbol"].tolist(),
            ev["ts"].tolist(),
            ev["side"].astype(int).tolist(),
            strict=True,
        )
    ]

    hist_df = _compute_causal_strategy_history_features(ev, completed_outcomes=completed_outcomes)

    cross_df = pd.DataFrame(
        {
            "n_strategies_agreeing": n_agree,
            "n_strategies_opposing": n_oppose,
        },
        index=ev.index,
        dtype="float64",
    )

    # One-hot strategy identity
    onehot_data = {
        f"strat_{s}": (ev["strategy"].astype(str) == s).astype("float64").to_numpy()
        for s in ordered_strats
    }
    onehot_df = pd.DataFrame(onehot_data, index=ev.index, dtype="float64")

    parts = [ind_df, ctx_aligned, cross_df, hist_df, onehot_df]

    # LLM news features block
    if llm_news_features is not None and not llm_news_features.empty:
        news_aligned = llm_news_features.reindex(pair_idx).astype("float64")
        news_aligned.index = ev.index
        parts.append(news_aligned)

    meta_x = pd.concat(parts, axis=1).astype("float64")
    return meta_x.replace([np.inf, -np.inf], np.nan).fillna(0.0)


LLM_NEWS_META_COLUMNS: tuple[str, ...] = (
    "llm_mean_sentiment_3d",
    "llm_news_count_3d",
    "llm_news_count_20d",
    "llm_latest_event_type_id",
    "llm_days_since_last_earnings",
    "llm_is_new_info_ratio",
    "llm_latest_earnings_tone",
)

_META_EVENT_TYPE_ID: dict[str, int] = {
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


def build_causal_llm_news_features_frame(
    docs_df: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Build causal document/news features for unique ``(symbol, ts)`` pairs.

    Uses ONLY documents with ``available_at <= ts`` (binary-searched on nanosecond timestamps).
    Returns a float64 DataFrame indexed by MultiIndex ``(symbol, ts)``.
    """
    unique_pairs = (
        events[["symbol", "ts"]]
        .drop_duplicates()
        .assign(
            symbol=lambda d: d["symbol"].astype(str).str.strip().str.upper(),
            ts=lambda d: pd.to_datetime(d["ts"], utc=True),
        )
        .reset_index(drop=True)
    )
    pair_idx = pd.MultiIndex.from_arrays(
        [unique_pairs["symbol"].tolist(), unique_pairs["ts"].tolist()], names=["symbol", "ts"]
    )
    n_pairs = len(unique_pairs)
    out = pd.DataFrame(
        {
            "llm_mean_sentiment_3d": np.zeros(n_pairs, dtype=np.float64),
            "llm_news_count_3d": np.zeros(n_pairs, dtype=np.float64),
            "llm_news_count_20d": np.zeros(n_pairs, dtype=np.float64),
            "llm_latest_event_type_id": np.zeros(n_pairs, dtype=np.float64),
            "llm_days_since_last_earnings": np.full(n_pairs, 365.0, dtype=np.float64),
            "llm_is_new_info_ratio": np.zeros(n_pairs, dtype=np.float64),
            "llm_latest_earnings_tone": np.zeros(n_pairs, dtype=np.float64),
        },
        index=pair_idx,
        dtype="float64",
    )
    if docs_df.empty or unique_pairs.empty:
        return out

    df = docs_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["available_at"] = pd.to_datetime(df["available_at"], utc=True)

    ns_3d = 3 * 86400 * 1_000_000_000
    ns_20d = 20 * 86400 * 1_000_000_000
    ns_day = 86400.0 * 1_000_000_000.0

    # Group docs by symbol once for fast O(log N) causal lookups
    pair_syms = unique_pairs["symbol"].to_numpy()
    pair_ns = pd.DatetimeIndex(unique_pairs["ts"]).as_unit("ns").asi8

    for sym, grp in df.groupby("symbol", sort=False):
        sym_str = str(sym)
        target_idxs = np.flatnonzero(pair_syms == sym_str)
        if len(target_idxs) == 0:
            continue

        news_g = grp.loc[grp["doc_type"] == "news"].sort_values("available_at")
        earn_g = grp.loc[
            (grp["doc_type"] == "8-K") | (grp["event_type"].astype(str).str.lower() == "earnings")
        ].sort_values("available_at")

        n_ns = (
            pd.DatetimeIndex(news_g["available_at"]).as_unit("ns").asi8
            if not news_g.empty
            else np.empty(0, dtype=np.int64)
        )
        n_sent = (
            news_g["sentiment"].astype("float64").fillna(0.0).to_numpy()
            if not news_g.empty
            else np.empty(0, dtype=np.float64)
        )
        n_ev_id = (
            news_g["event_type"]
            .astype(str)
            .str.lower()
            .map(lambda x: float(_META_EVENT_TYPE_ID.get(x, 10)))
            .to_numpy(dtype=np.float64)
            if not news_g.empty
            else np.empty(0, dtype=np.float64)
        )
        n_new = (
            news_g["is_new_information"].fillna(True).astype(bool).to_numpy(dtype=np.float64)
            if not news_g.empty
            else np.empty(0, dtype=np.float64)
        )

        e_ns = (
            pd.DatetimeIndex(earn_g["available_at"]).as_unit("ns").asi8
            if not earn_g.empty
            else np.empty(0, dtype=np.int64)
        )
        e_tone = (
            earn_g["tone"].astype("float64").fillna(0.0).to_numpy()
            if not earn_g.empty
            else np.empty(0, dtype=np.float64)
        )

        for raw_idx in target_idxs:
            idx = int(raw_idx)
            cur_ns = int(pair_ns[idx])
            if len(n_ns) > 0:
                hi = int(np.searchsorted(n_ns, cur_ns, side="right"))
                if hi > 0:
                    lo3 = int(np.searchsorted(n_ns, cur_ns - ns_3d, side="right"))
                    lo20 = int(np.searchsorted(n_ns, cur_ns - ns_20d, side="right"))
                    cnt3 = hi - lo3
                    cnt20 = hi - lo20
                    out.iat[idx, 1] = float(cnt3)
                    out.iat[idx, 2] = float(cnt20)
                    if cnt3 > 0:
                        out.iat[idx, 0] = float(np.mean(n_sent[lo3:hi]))
                    if cnt20 > 0:
                        out.iat[idx, 3] = float(n_ev_id[hi - 1])
                        out.iat[idx, 5] = float(np.mean(n_new[lo20:hi]))
                    else:
                        out.iat[idx, 3] = float(n_ev_id[hi - 1])

            if len(e_ns) > 0:
                e_hi = int(np.searchsorted(e_ns, cur_ns, side="right"))
                if e_hi > 0:
                    delta_d = min(365.0, max(0.0, (cur_ns - int(e_ns[e_hi - 1])) / ns_day))
                    out.iat[idx, 4] = delta_d
                    out.iat[idx, 6] = float(e_tone[e_hi - 1])

    return out


def load_causal_llm_news_features_from_db(
    engine: Engine,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Load stored ``documents`` + valid ``llm_extractions`` and compute meta-features."""
    if events.empty:
        return pd.DataFrame(columns=list(LLM_NEWS_META_COLUMNS), dtype="float64")
    max_ts = pd.Timestamp(pd.to_datetime(events["ts"], utc=True).max()).to_pydatetime()
    sf = create_session_factory(engine)
    with session_scope(sf) as session:
        docs = session.scalars(
            select(Document)
            .where(
                Document.available_at <= ensure_utc(max_ts),
                Document.doc_type.in_(["news", "8-K"]),
                Document.symbol.is_not(None),
            )
            .order_by(Document.available_at)
        ).all()
        if not docs:
            return pd.DataFrame(columns=list(LLM_NEWS_META_COLUMNS), dtype="float64")
        doc_ids = [int(d.id) for d in docs]
        exts = session.scalars(
            select(LLMExtraction).where(
                LLMExtraction.document_id.in_(doc_ids),
                LLMExtraction.valid.is_(True),
            )
        ).all()
        ext_map: dict[int, dict[str, Any]] = {}
        for ext in exts:
            prev = ext_map.get(int(ext.document_id))
            if prev is None or "loughran_mcdonald" in str(prev.get("_model", "")):
                ext_map[int(ext.document_id)] = {**dict(ext.output or {}), "_model": ext.model}

        rows: list[dict[str, Any]] = []
        for d in docs:
            ex = ext_map.get(int(d.id)) or {}
            if d.doc_type == "8-K":
                tone = float(ex.get("tone", 0.0))
                rows.append(
                    {
                        "symbol": str(d.symbol).upper(),
                        "doc_type": "8-K",
                        "available_at": ensure_utc(d.available_at),
                        "sentiment": tone,
                        "tone": tone,
                        "event_type": "earnings",
                        "is_new_information": True,
                    }
                )
            else:
                sent = float(ex.get("sentiment", 0.0))
                rows.append(
                    {
                        "symbol": str(d.symbol).upper(),
                        "doc_type": "news",
                        "available_at": ensure_utc(d.available_at),
                        "sentiment": sent,
                        "tone": sent,
                        "event_type": str(ex.get("event_type", "other")),
                        "is_new_information": bool(ex.get("is_new_information", True)),
                    }
                )
    return build_causal_llm_news_features_frame(pd.DataFrame(rows), events)
