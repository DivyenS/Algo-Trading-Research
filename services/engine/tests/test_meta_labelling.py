"""Unit and look-ahead tests for meta-labelling pipeline."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from engine.meta.events import (
    build_causal_llm_news_features_frame,
    build_meta_feature_matrix,
    collect_primary_events,
    extract_entry_events_from_weights,
)
from engine.meta.model import (
    MetaLabellerPyfuncModel,
    _fit_lgbm_and_isotonic,
    apply_meta_filter_and_sizing,
    run_purged_meta_cv,
)
from features.cv import sample_uniqueness_weights
from features.feature_set import build_feature_set
from features.labels import triple_barrier


def _make_panel(n_days: int = 240) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = trading_days(date(2022, 1, 3), date(2024, 6, 28))[:n_days]
    ts = pd.DatetimeIndex([daily_bar_ts(d) for d in days])
    rng = np.random.default_rng(101)
    rows = []
    for sym, drift in (("SPY", 0.0005), ("AAA", 0.0008), ("BBB", -0.0002), ("CCC", 0.0004)):
        px = 100.0 * np.cumprod(1.0 + rng.normal(drift, 0.014, size=len(ts)))
        for t, c in zip(ts, px, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "ts": t,
                    "open": float(c),
                    "high": float(c) * 1.01,
                    "low": float(c) * 0.99,
                    "close": float(c),
                    "volume": 300_000,
                }
            )
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()
    feats = build_feature_set(bars, version=1)
    return bars, feats


@pytest.mark.unit
def test_meta_feature_matrix_strictly_causal_hit_rate_and_context() -> None:
    """Verify rolling 20-trade hit rate never uses events whose t1 >= ts (no look-ahead)."""
    bars, feats = _make_panel(120)
    ts_all = sorted(bars.index.get_level_values("ts").unique())

    # Strategy emits entries at d30, d35, d40, d45, d50, d55, d60
    # Suppose first 5 entries complete BEFORE d60 (t1 < d60) with label=1,
    # while a 6th entry at d55 completes AFTER d60 (t1 = d65) with label=0!
    ev_rows = [
        {"ts": ts_all[30], "symbol": "AAA", "strategy": "s1", "side": 1, "strength": 0.8},
        {"ts": ts_all[35], "symbol": "BBB", "strategy": "s1", "side": 1, "strength": 0.7},
        {"ts": ts_all[40], "symbol": "AAA", "strategy": "s1", "side": 1, "strength": 0.9},
        {"ts": ts_all[45], "symbol": "CCC", "strategy": "s1", "side": 1, "strength": 0.6},
        {"ts": ts_all[50], "symbol": "AAA", "strategy": "s1", "side": 1, "strength": 0.8},
        {"ts": ts_all[55], "symbol": "BBB", "strategy": "s1", "side": 1, "strength": 0.5},
        {"ts": ts_all[60], "symbol": "AAA", "strategy": "s1", "side": 1, "strength": 0.9},
        # Second strategy agrees on AAA at d60!
        {"ts": ts_all[60], "symbol": "AAA", "strategy": "s2", "side": 1, "strength": 0.5},
    ]
    events = pd.DataFrame(ev_rows)
    completed = pd.DataFrame(
        [
            {"strategy": "s1", "t1": ts_all[34], "label": 1},
            {"strategy": "s1", "t1": ts_all[39], "label": 1},
            {"strategy": "s1", "t1": ts_all[44], "label": 1},
            {"strategy": "s1", "t1": ts_all[49], "label": 1},
            {"strategy": "s1", "t1": ts_all[54], "label": 1},
            # Completes AFTER d60 -> must not be visible at d60!
            {"strategy": "s1", "t1": ts_all[65], "label": 0},
        ]
    )

    meta_x = build_meta_feature_matrix(
        events,
        bars,
        feats,
        completed_outcomes=completed,
        strategy_names=("s1", "s2"),
    )
    # At d60 for s1 (row 6): 5 completed trades with t1 < d60, all label=1 -> hit_rate=1.0!
    assert meta_x.loc[6, "strategy_rolling_20_hit_rate"] == 1.0
    # Cross-strategy agreement at (AAA, d60): both s1 and s2 agree -> 2.0
    assert meta_x.loc[6, "n_strategies_agreeing"] == 2.0
    assert meta_x.loc[6, "n_strategies_opposing"] == 0.0
    # One-hot strategy columns
    assert meta_x.loc[6, "strat_s1"] == 1.0
    assert meta_x.loc[6, "strat_s2"] == 0.0

    # Look-ahead truncation check on bars & features at d60
    cut_ts = ts_all[60]
    trunc_bars = bars.loc[bars.index.get_level_values("ts") <= cut_ts]
    trunc_feats = feats.loc[feats.index.get_level_values("ts") <= cut_ts]
    trunc_comp = completed.loc[completed["t1"] < cut_ts]
    meta_x_trunc = build_meta_feature_matrix(
        events,
        trunc_bars,
        trunc_feats,
        completed_outcomes=trunc_comp,
        strategy_names=("s1", "s2"),
    )
    pd.testing.assert_frame_equal(meta_x, meta_x_trunc, check_exact=False, atol=1e-12)


@pytest.mark.unit
def test_meta_cv_pyfunc_and_filter_sizing_end_to_end() -> None:
    bars, feats = _make_panel(220)
    ts_all = pd.DatetimeIndex(sorted(bars.index.get_level_values("ts").unique()))

    # Synthetic primary weights: periodic 5-day long entries on AAA, BBB, CCC
    w1 = pd.DataFrame(0.0, index=ts_all, columns=["AAA", "BBB", "CCC"], dtype="float64")
    for idx in range(30, 200, 5):
        w1.iloc[idx : idx + 3, idx % 3] = 0.25

    ev1 = extract_entry_events_from_weights("strat_a", w1)
    assert len(ev1) > 25

    events = collect_primary_events({"strat_a": w1})
    tb = triple_barrier(
        events, bars["close"], pt_mult=1.5, sl_mult=1.0, max_holding=8
    ).reset_index()
    labeled = events.merge(tb[["symbol", "ts", "t1", "label"]], on=["symbol", "ts"], how="inner")
    assert len(labeled) >= 25

    u_w = sample_uniqueness_weights(labeled["ts"], labeled["t1"], normalize=True)
    meta_x = build_meta_feature_matrix(
        labeled,
        bars,
        feats,
        completed_outcomes=labeled[["strategy", "t1", "label"]],
        strategy_names=("strat_a",),
    )
    y = labeled["label"].to_numpy(dtype=np.int32)

    cv = run_purged_meta_cv(
        meta_x,
        y,
        labeled["ts"],
        labeled["t1"],
        sample_weight=u_w,
        n_splits=3,
        embargo_days=3,
        params={"n_estimators": 15, "num_leaves": 7, "min_child_samples": 5},
        seed=42,
    )
    assert np.isfinite(cv.oof_prob_cal).all()
    assert 0.0 <= cv.brier_cal <= 1.0

    # Fit final model + PyFunc prediction
    t0_ns = pd.DatetimeIndex(labeled["ts"]).as_unit("ns").asi8
    t1_ns = np.maximum(pd.DatetimeIndex(labeled["t1"]).as_unit("ns").asi8, t0_ns)
    clf, iso, _ = _fit_lgbm_and_isotonic(
        meta_x.to_numpy(dtype=np.float64),
        y,
        u_w,
        t0_ns,
        t1_ns,
        params={"n_estimators": 15, "num_leaves": 7, "min_child_samples": 5},
        seed=42,
    )
    py_model = MetaLabellerPyfuncModel(
        clf,
        calibrator=iso,
        feature_names=list(meta_x.columns),
        strategy_names=("strat_a",),
        p_min=0.55,
    )
    preds = py_model.predict(None, meta_x)
    assert list(preds.columns) == ["prob_raw", "prob", "bet_size"]
    assert ((preds["prob"] >= 0.0) & (preds["prob"] <= 1.0)).all()

    # Apply meta filter & sizing to primary weights: skipped events must become 0.0!
    labeled["prob"] = np.where(np.arange(len(labeled)) % 2 == 0, 0.85, 0.40)
    w_meta = apply_meta_filter_and_sizing(w1, labeled, p_min=0.55, step=0.1)
    assert w_meta.shape == w1.shape
    # Total gross exposure with half skipped & half scaled <= primary gross exposure
    assert float(w_meta.abs().sum().sum()) < float(w1.abs().sum().sum())
    assert float(w_meta.abs().sum().sum()) > 0.0


@pytest.mark.integration
def test_meta_score_endpoint_writes_meta_scores_to_db() -> None:
    """POST /meta/score scores real DB signals and idempotently writes meta_scores."""
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from common.db import create_db_engine
    from engine.app import create_app
    from engine.ml.registry import ModelRegistryLoader
    from engine.settings import EngineSettings

    cfg = EngineSettings(mlflow_tracking_uri="http://localhost:5000")
    db_eng = create_db_engine(cfg)
    try:
        with db_eng.connect() as conn:
            sig_ids = [
                int(r[0])
                for r in conn.execute(
                    text("SELECT id FROM signals ORDER BY ts DESC, id DESC LIMIT 5")
                ).all()
            ]
        if not sig_ids:
            pytest.skip("No signals stored in DB yet")

        loader = ModelRegistryLoader(
            tracking_uri=cfg.mlflow_tracking_uri,
            running_feature_set_version=cfg.feature_set_version,
        )
        try:
            loader.load_model("meta_labeller")
        except Exception:
            pytest.skip("meta_labeller@production not registered in MLflow yet")

        app = create_app(
            settings=cfg,
            model_loader=loader,
            load_models_on_startup=False,
        )
        with TestClient(app) as client:
            resp = client.post("/meta/score", json={"signal_ids": sig_ids})
            assert resp.status_code == 200
            body = resp.json()
            assert len(body["scores"]) == len(sig_ids)
            for item in body["scores"]:
                assert 0.0 <= item["prob"] <= 1.0
                assert 0.0 <= item["bet_size"] <= 1.0

            # Verify rows exist in meta_scores and second call is idempotent
            with db_eng.connect() as conn:
                cnt_before = int(
                    conn.execute(
                        text("SELECT count(*) FROM meta_scores WHERE signal_id = ANY(:ids)"),
                        {"ids": sig_ids},
                    ).scalar_one()
                )
            assert cnt_before >= len(sig_ids)

            resp2 = client.post("/meta/score", json={"signal_ids": sig_ids})
            assert resp2.status_code == 200
            with db_eng.connect() as conn:
                cnt_after = int(
                    conn.execute(
                        text("SELECT count(*) FROM meta_scores WHERE signal_id = ANY(:ids)"),
                        {"ids": sig_ids},
                    ).scalar_one()
                )
            assert cnt_after == cnt_before
    finally:
        db_eng.dispose()


@pytest.mark.unit
def test_causal_llm_news_meta_features_zero_lookahead() -> None:
    """Variant (c): future documents strictly after event ts leave meta features unchanged."""
    ev_ts = pd.Timestamp("2024-05-10T20:00:00Z")
    events = pd.DataFrame([{"symbol": "AAPL", "ts": ev_ts}])
    past_docs = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "doc_type": "8-K",
                "available_at": pd.Timestamp("2024-05-02T20:31:00Z"),
                "sentiment": 0.65,
                "tone": 0.65,
                "event_type": "earnings",
                "is_new_information": True,
            },
            {
                "symbol": "AAPL",
                "doc_type": "news",
                "available_at": pd.Timestamp("2024-05-09T14:00:00Z"),
                "sentiment": 0.50,
                "tone": 0.50,
                "event_type": "product",
                "is_new_information": True,
            },
        ]
    )
    future_docs = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "doc_type": "news",
                "available_at": pd.Timestamp("2024-05-10T20:00:01Z"),
                "sentiment": -1.0,
                "tone": -1.0,
                "event_type": "legal",
                "is_new_information": False,
            },
            {
                "symbol": "AAPL",
                "doc_type": "8-K",
                "available_at": pd.Timestamp("2024-05-12T20:00:00Z"),
                "sentiment": -0.9,
                "tone": -0.9,
                "event_type": "earnings",
                "is_new_information": True,
            },
        ]
    )

    f1 = build_causal_llm_news_features_frame(past_docs, events)
    f2 = build_causal_llm_news_features_frame(
        pd.concat([past_docs, future_docs], ignore_index=True), events
    )
    pd.testing.assert_frame_equal(f1, f2)
    assert float(f1["llm_news_count_3d"].iloc[0]) == 1.0
    assert float(f1["llm_mean_sentiment_3d"].iloc[0]) == pytest.approx(0.50, abs=1e-6)
    assert float(f1["llm_latest_earnings_tone"].iloc[0]) == pytest.approx(0.65, abs=1e-6)
