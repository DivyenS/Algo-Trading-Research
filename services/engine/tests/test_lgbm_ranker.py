"""Unit and look-ahead tests for lgbm_ranker."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from engine.ml.lgbm_ranker import (
    LGBMRankerPyfuncModel,
    LGBMRankerStrategy,
    compute_daily_ic_metrics,
    compute_decile_spread,
    discretise_ranks_to_relevance,
    fit_lgbm_ranker,
    is_week_end_trading_day,
    rank_normalise_features_daily,
    run_purged_walk_forward_cv,
)
from features.feature_set import build_feature_set
from features.labels import forward_vol_adjusted_return_rank


def _make_synthetic_panel(
    n_days: int = 340, n_stocks: int = 14
) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = trading_days(date(2022, 1, 3), date(2024, 6, 28))[:n_days]
    ts = pd.DatetimeIndex([daily_bar_ts(d) for d in days])
    rng = np.random.default_rng(42)

    rows = []
    symbols = [f"STK{i:02d}" for i in range(n_stocks)] + ["SPY"]
    for idx, sym in enumerate(symbols):
        drift = 0.0002 + 0.00015 * ((idx % 5) - 2)
        vol = 0.012 + 0.002 * (idx % 3)
        rets = rng.normal(drift, vol, size=len(ts))
        close = 100.0 * np.cumprod(1.0 + rets)
        for t, c in zip(ts, close, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "ts": t,
                    "open": float(c) * 0.999,
                    "high": float(c) * 1.01,
                    "low": float(c) * 0.99,
                    "close": float(c),
                    "volume": 500_000,
                }
            )
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()
    feats = build_feature_set(bars, version=1)
    return bars, feats


@pytest.mark.unit
def test_rank_normalise_features_daily_is_strictly_point_in_time() -> None:
    bars, feats = _make_synthetic_panel(n_days=90, n_stocks=6)
    del bars
    full_ranked = rank_normalise_features_daily(feats)
    ts_all = sorted(feats.index.get_level_values("ts").unique())
    cut = ts_all[50]

    trunc_feats = feats.loc[feats.index.get_level_values("ts") <= cut]
    trunc_ranked = rank_normalise_features_daily(trunc_feats)
    pd.testing.assert_frame_equal(
        full_ranked.loc[trunc_ranked.index],
        trunc_ranked,
        check_exact=False,
        atol=1e-12,
    )


@pytest.mark.unit
def test_lgbm_ranker_cv_and_strategy_zero_lookahead() -> None:
    """Verify purged walk-forward CV runs end-to-end and inference strategy has no look-ahead."""
    bars, feats = _make_synthetic_panel(n_days=340, n_stocks=14)
    cv_res = run_purged_walk_forward_cv(
        bars,
        feats,
        n_splits=3,
        min_train_days=220,
        purge_days=5,
        embargo_days=5,
        ranker_params={"n_estimators": 20, "num_leaves": 7, "min_child_samples": 10},
        regression_params={"n_estimators": 20, "num_leaves": 7, "min_child_samples": 10},
        exclude_symbols=["SPY"],
        seed=42,
    )
    assert len(cv_res.fold_metrics) == 3
    assert not cv_res.oof_ranker_scores.empty
    assert not cv_res.oof_regression_scores.empty
    assert cv_res.ranker_ic["n_days"] > 30
    assert cv_res.regression_ic["n_days"] > 30

    # Fit compact final model and wrap in PyFunc + Strategy
    x_ranked = rank_normalise_features_daily(feats)
    y_rank = forward_vol_adjusted_return_rank(bars, horizon=5, vol_window=20).dropna()
    y_rel = discretise_ranks_to_relevance(y_rank, n_bins=10)
    common = x_ranked.index.intersection(y_rel.index)
    model = fit_lgbm_ranker(
        x_ranked.loc[common],
        y_rel.loc[common],
        params={"n_estimators": 15, "num_leaves": 7, "min_child_samples": 10},
        seed=42,
    )
    py_model = LGBMRankerPyfuncModel(model, list(x_ranked.columns), feature_set_version=1, top_n=5)
    strat = LGBMRankerStrategy(
        model=py_model,
        feature_names=tuple(x_ranked.columns),
        top_n=5,
        etf_symbols=frozenset({"SPY"}),
    )

    full_w = strat.target_weights(bars, feats)
    rebal = strat.rebalance_mask(bars, feats)
    assert bool(rebal.any())
    # SPY must never receive weight
    assert (full_w["SPY"] == 0.0).all()

    # On active week-end rebalance dates after vol warm-up, exactly top_n=5 stocks hold ~1.0 weight
    active_rebal = full_w.loc[rebal & (full_w.sum(axis=1) > 0.0)]
    assert not active_rebal.empty
    for _, row in active_rebal.iterrows():
        assert int((row > 0.0).sum()) == 5
        assert math.isclose(float(row.sum()), 1.0, rel_tol=1e-9)

    # Look-ahead truncation check across 3 dates
    all_ts = list(full_w.index)
    for cut_idx in (260, 290, 315):
        cut_ts = all_ts[cut_idx]
        b_tr = bars.loc[bars.index.get_level_values("ts") <= cut_ts]
        f_tr = feats.loc[feats.index.get_level_values("ts") <= cut_ts]
        w_tr = strat.target_weights(b_tr, f_tr)
        pd.testing.assert_frame_equal(
            full_w.loc[:cut_ts],
            w_tr.reindex(columns=full_w.columns, fill_value=0.0),
            check_exact=False,
            atol=1e-12,
        )


@pytest.mark.unit
def test_ic_and_decile_spread_and_week_end_helper() -> None:
    # Friday 2024-03-29 was Good Friday (holiday), so Thursday 2024-03-28 is week-end trading day!
    assert is_week_end_trading_day(daily_bar_ts(date(2024, 3, 28))) is True
    assert is_week_end_trading_day(daily_bar_ts(date(2024, 3, 27))) is False

    dates = pd.date_range("2024-01-02 21:00", periods=5, freq="B", tz="UTC")
    syms = [f"S{i}" for i in range(10)]
    idx = pd.MultiIndex.from_product([syms, dates], names=["symbol", "ts"])
    vals = np.tile(np.arange(1, 11, dtype=float), len(dates)).reshape(len(dates), 10).T.ravel()
    scores = pd.Series(vals, index=idx, dtype="float64")
    ic = compute_daily_ic_metrics(scores, scores)
    assert math.isclose(ic["mean_ic"], 1.0, rel_tol=1e-9)
    spread = compute_decile_spread(scores, scores * 0.01, n_quantiles=10)
    assert len(spread) == 10
    assert float(spread.iloc[-1]["mean_fwd_ret"]) > float(spread.iloc[0]["mean_fwd_ret"])
