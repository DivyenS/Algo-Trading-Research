"""Live engine inference service for ``POST /meta/score``."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

import pandas as pd
from sqlalchemy import Engine

from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import Signal
from common.repositories import MetaScoreRecord, upsert_meta_scores
from engine.feature_store import load_adjusted_bars, load_universe_sector_maps
from engine.meta.events import DEFAULT_PRIMARY_STRATEGIES, build_meta_feature_matrix
from engine.meta.model import MetaLabellerPyfuncModel, _load_stored_regimes_df
from engine.meta.sizing import meta_bet_sizes_array
from features.feature_set import build_feature_set

logger = get_logger("engine.meta.service")


def score_signals_in_db(
    engine: Engine,
    signal_ids: Sequence[int],
    *,
    meta_model: Any,
    model_version: str,
    feature_set_version: int = 1,
    p_min: float = 0.55,
    bet_step: float = 0.1,
) -> list[dict[str, Any]]:
    """Score existing ``signals`` rows with ``meta_model`` and persist to ``meta_scores``.

    Point-in-time: loads bars up to ``max(signal.ts)`` (with 320-day lookback
    for SMA200/252d rolling context), computes causal meta-features, scores with the
    loaded MLflow ``meta_labeller@production`` model, and idempotently upserts ``meta_scores``.
    """
    unique_ids = sorted({int(sid) for sid in signal_ids})
    if not unique_ids:
        return []

    factory = create_session_factory(engine)
    with session_scope(factory) as session:
        sig_rows = (
            session.query(Signal)
            .filter(Signal.id.in_(unique_ids))
            .order_by(Signal.ts, Signal.id)
            .all()
        )
        if not sig_rows:
            return []

        ev_records = [
            {
                "signal_id": int(s.id),
                "ts": pd.Timestamp(s.ts),
                "symbol": str(s.symbol).strip().upper(),
                "strategy": str(s.strategy),
                "strategy_version": str(s.strategy_version),
                "side": int(s.side),
                "strength": float(s.strength),
            }
            for s in sig_rows
        ]

    events_df = pd.DataFrame(ev_records)
    events_df["ts"] = pd.to_datetime(events_df["ts"], utc=True)
    min_ts = pd.Timestamp(events_df["ts"].min()).to_pydatetime()
    max_ts = pd.Timestamp(events_df["ts"].max()).to_pydatetime()

    # Load sufficient trailing history (400 calendar days -> ~275 trading days) strictly <= max_ts
    bars = load_adjusted_bars(
        engine,
        start=min_ts - timedelta(days=400),
        end=max_ts,
    )
    sector_map, sector_etf_map = load_universe_sector_maps()
    features = build_feature_set(
        bars,
        version=feature_set_version,
        sector_map=sector_map,
        sector_etf_map=sector_etf_map,
    )
    regimes_df = _load_stored_regimes_df(engine)
    if not regimes_df.empty:
        regimes_df = regimes_df.loc[regimes_df.index <= pd.Timestamp(max_ts)]

    # Determine registered strategy names from unwrapped model if available
    unwrapped = (
        meta_model.unwrap_python_model()
        if hasattr(meta_model, "unwrap_python_model")
        else meta_model
    )
    strat_names = (
        list(unwrapped.strategy_names)
        if isinstance(unwrapped, MetaLabellerPyfuncModel)
        else list(DEFAULT_PRIMARY_STRATEGIES)
    )
    meta_x = build_meta_feature_matrix(
        events_df,
        bars,
        features,
        regimes_df=regimes_df,
        completed_outcomes=None,
        strategy_names=strat_names,
    )

    if isinstance(unwrapped, MetaLabellerPyfuncModel):
        preds_df = unwrapped.predict_proba_calibrated(meta_x)
    elif hasattr(meta_model, "predict"):
        raw_out = meta_model.predict(meta_x)
        if isinstance(raw_out, pd.DataFrame) and {"prob", "bet_size"}.issubset(raw_out.columns):
            preds_df = raw_out
        else:
            probs = pd.Series(raw_out, index=meta_x.index, dtype="float64").clip(0.0, 1.0)
            preds_df = pd.DataFrame(
                {
                    "prob": probs,
                    "bet_size": meta_bet_sizes_array(
                        probs.to_numpy(dtype=float), p_min=p_min, step=bet_step
                    ),
                },
                index=meta_x.index,
            )
    else:
        raise TypeError(f"Unsupported meta_model type: {type(meta_model)!r}")

    records: list[MetaScoreRecord] = []
    results: list[dict[str, Any]] = []
    prob_list = preds_df["prob"].astype(float).tolist()
    bet_list = preds_df["bet_size"].astype(float).tolist()
    for pos, (_, row) in enumerate(events_df.iterrows()):
        prob_val = float(prob_list[pos])
        bet_val = float(bet_list[pos])
        sid = int(row["signal_id"])
        records.append(
            MetaScoreRecord(
                signal_id=sid,
                model_version=model_version,
                prob=prob_val,
                bet_size=bet_val,
            )
        )
        results.append(
            {
                "signal_id": sid,
                "symbol": str(row["symbol"]),
                "strategy": str(row["strategy"]),
                "ts": pd.Timestamp(row["ts"]).isoformat(),
                "side": int(row["side"]),
                "prob": prob_val,
                "bet_size": bet_val,
                "model_version": model_version,
            }
        )

    with session_scope(factory) as session:
        upsert_meta_scores(session, records)

    logger.info(
        "meta_signals_scored",
        n_signals=len(results),
        model_version=model_version,
    )
    return results
