"""Unit tests for PIT membership, RiskLayer Unknown cap, and lgbm_ranker PIT CV."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from engine.backtest.runner import _risk_rebalance_trigger
from engine.ml.lgbm_ranker import LGBMRankerOOFStrategy, run_purged_walk_forward_cv
from engine.portfolio.runner import apply_risk_layer_with_stats
from engine.risk.layer import RiskConfig, RiskLayer
from engine.strategies.bb_rsi2_meanrev import BbRsi2MeanRevStrategy
from engine.strategies.donchian_turtle import DonchianTurtleStrategy
from engine.strategies.lazy_prices import LazyPricesStrategy
from engine.strategies.trend_ma_adx import TrendMaAdxStrategy
from features.feature_set import build_feature_set


def _make_trend_bars(symbols: list[str], start: date, end: date, *, seed: int = 7) -> pd.DataFrame:
    days = trading_days(start, end)
    ts = pd.DatetimeIndex([daily_bar_ts(d) for d in days])
    rng = np.random.default_rng(seed)
    rows = []
    for idx_s, sym in enumerate(symbols):
        drift = 0.0018 + 0.0002 * idx_s
        rets = rng.normal(drift, 0.012, size=len(ts))
        close = 100.0 * np.cumprod(1.0 + rets)
        # Inject one sharp 2-day pullback for RSI(2) triggers on day 230
        if len(close) > 235:
            close[229] = close[228] * 0.94
            close[230] = close[229] * 0.94
        for t_val, c in zip(ts, close, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "ts": t_val,
                    "open": float(c * 0.999),
                    "high": float(c * 1.008),
                    "low": float(c * 0.992),
                    "close": float(c),
                    "volume": 1_000_000,
                }
            )
    return pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()


@pytest.mark.unit
def test_rule_strategies_enforce_pit_membership_entry_and_exit() -> None:
    """Rule strategies must never open non-members and must exit removed constituents."""
    bars = _make_trend_bars(["MEM", "REMOVED", "LATE"], date(2022, 1, 3), date(2023, 6, 30))
    feats = pd.DataFrame(index=bars.index)
    cut_remove = date(2023, 3, 15)
    cut_add = date(2023, 4, 15)

    def pit_members(d: date) -> frozenset[str]:
        active = {"MEM"}
        if d < cut_remove:
            active.add("REMOVED")
        if d >= cut_add:
            active.add("LATE")
        return frozenset(active)

    strategies = [
        TrendMaAdxStrategy(membership_by_date=pit_members),
        BbRsi2MeanRevStrategy(membership_by_date=pit_members),
        DonchianTurtleStrategy(membership_by_date=pit_members),
    ]

    for strat in strategies:
        w = strat.target_weights(bars, feats)
        ts_dates = pd.Series(w.index.tz_convert("America/New_York").date, index=w.index)
        # LATE must have 0 weight before cut_add
        assert (w.loc[ts_dates < cut_add, "LATE"].abs() <= 1e-12).all(), strat.name
        # REMOVED must have 0 weight on/after cut_remove (forced exit on index removal)
        assert (w.loc[ts_dates >= cut_remove, "REMOVED"].abs() <= 1e-12).all(), strat.name


@pytest.mark.unit
def test_risk_layer_caps_unknown_sector_at_30_percent_and_tracks_stats() -> None:
    """Unmapped tickers grouped into 'Unknown' must still obey the 30% max sector weight cap."""
    cfg = RiskConfig(
        max_symbol_weight=0.10,
        max_sector_weight=0.30,
        max_gross_exposure=1.50,
        max_net_exposure=1.00,
    )
    rl = RiskLayer(cfg, sector_map={"KNOWN1": "Technology", "KNOWN2": "Financials"})

    # 6 unmapped stocks each requesting 0.10 -> 0.60 total in "Unknown" -> clamps to 0.30!
    idx = pd.date_range("2024-01-02 21:00", periods=3, freq="B", tz="UTC")
    raw = pd.DataFrame(
        {
            "UNK1": [0.10, 0.05, 0.10],
            "UNK2": [0.10, 0.05, 0.10],
            "UNK3": [0.10, 0.05, 0.10],
            "UNK4": [0.10, 0.05, 0.10],
            "UNK5": [0.10, 0.05, 0.10],
            "UNK6": [0.10, 0.05, 0.10],
            "KNOWN1": [0.10, 0.10, 0.10],
        },
        index=idx,
    )
    capped, adj_mask, stats = apply_risk_layer_with_stats(raw, rl)

    unk_cols = ["UNK1", "UNK2", "UNK3", "UNK4", "UNK5", "UNK6"]
    # Day 0 and Day 2 exceed 0.30 -> clamped to 0.30 exactly; Day 1 sums to 0.30 -> untouched
    assert capped.loc[idx[0], unk_cols].sum() == pytest.approx(0.30, abs=1e-9)
    assert capped.loc[idx[1], unk_cols].sum() == pytest.approx(0.30, abs=1e-9)
    assert capped.loc[idx[2], unk_cols].sum() == pytest.approx(0.30, abs=1e-9)
    assert bool(adj_mask.loc[idx[0]]) is True
    assert bool(adj_mask.loc[idx[1]]) is False
    assert bool(adj_mask.loc[idx[2]]) is True
    assert stats["days_caps_bind"] == 2
    assert stats["pct_days_max_sector_weight"] == pytest.approx(2.0 / 3.0 * 100.0, abs=0.05)


@pytest.mark.unit
def test_lazy_prices_and_lgbm_oof_respect_pit_membership_and_top_quantile() -> None:
    """LazyPricesStrategy and LGBMRankerOOFStrategy restrict selection to active members at t."""
    bars = _make_trend_bars(
        ["S1", "S2", "S3", "S4", "S5", "S6", "OUT"],
        date(2023, 1, 3),
        date(2023, 6, 30),
        seed=11,
    )
    ts_all = sorted(bars.index.get_level_values("ts").unique())
    mid_d = date(2023, 4, 15)

    def pit_members(d: date) -> frozenset[str]:
        if d < mid_d:
            return frozenset({"S1", "S2", "S3", "S4", "S5", "S6"})
        return frozenset({"S1", "S2", "S3", "S4", "S5", "OUT"})

    # LazyPrices: OUT has highest similarity (0.99), but cannot be held before mid_d
    sim_rows = []
    avail_ts = datetime(2023, 1, 15, 22, 0, tzinfo=UTC)
    for sym, sc in [
        ("S1", 0.50),
        ("S2", 0.55),
        ("S3", 0.60),
        ("S4", 0.65),
        ("S5", 0.70),
        ("S6", 0.85),
        ("OUT", 0.99),
    ]:
        sim_rows.append(
            {
                "symbol": sym,
                "available_at": avail_ts,
                "embedding_similarity": sc,
                "tfidf_similarity": sc,
            }
        )
    lp = LazyPricesStrategy(
        similarities_df=pd.DataFrame(sim_rows),
        top_quintile=0.20,
        min_cross_section=5,
        membership_by_date=pit_members,
    )
    w_lp = lp.target_weights(bars, pd.DataFrame(index=bars.index))
    ts_dates = pd.Series(w_lp.index.tz_convert("America/New_York").date, index=w_lp.index)
    assert (w_lp.loc[ts_dates < mid_d, "OUT"] == 0.0).all()
    assert (w_lp.loc[ts_dates >= mid_d, "S6"] == 0.0).all()
    assert float(w_lp.iloc[-1]["OUT"]) > 0.0

    # LGBMRankerOOFStrategy with top_quantile=0.20 (~1 of 6) & PIT membership
    score_idx = pd.MultiIndex.from_product(
        [["S1", "S2", "S3", "S4", "S5", "S6", "OUT"], ts_all], names=["symbol", "ts"]
    )
    score_vals = []
    for sym, _ in score_idx:
        score_vals.append({"OUT": 10.0, "S6": 8.0}.get(sym, 1.0))
    oof_s = pd.Series(score_vals, index=score_idx, dtype="float64")

    lgbm_strat = LGBMRankerOOFStrategy(
        oof_scores=oof_s,
        top_quantile=0.20,
        membership_by_date=pit_members,
    )
    w_lgbm = lgbm_strat.target_weights(bars, pd.DataFrame(index=bars.index))
    assert (w_lgbm.loc[ts_dates < mid_d, "OUT"] == 0.0).all()
    assert (w_lgbm.loc[ts_dates >= mid_d, "S6"] == 0.0).all()
    assert float(w_lgbm.iloc[-1]["OUT"]) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.unit
def test_lgbm_cv_membership_mask_excludes_non_members_from_oof() -> None:
    """run_purged_walk_forward_cv must only train/score on active members at each timestamp."""
    syms = [f"S{i}" for i in range(1, 13)] + ["EXCL"]
    bars = _make_trend_bars(syms, date(2022, 1, 3), date(2023, 8, 31), seed=21)
    sym_lvl = bars.index.get_level_values("symbol")
    mask = pd.Series(sym_lvl != "EXCL", index=bars.index, dtype=bool)
    feats = build_feature_set(bars, version=1, membership_mask=mask)

    cv = run_purged_walk_forward_cv(
        bars,
        feats,
        n_splits=2,
        horizon=5,
        vol_window=20,
        purge_days=5,
        embargo_days=5,
        min_train_days=120,
        ranker_params={"n_estimators": 10, "num_leaves": 7, "min_child_samples": 5},
        regression_params={"n_estimators": 10, "num_leaves": 7, "min_child_samples": 5},
        membership_mask=mask,
        seed=42,
    )
    oof_syms = set(cv.oof_ranker_scores.index.get_level_values("symbol").unique())
    assert "EXCL" not in oof_syms
    assert len(oof_syms) >= 10


@pytest.mark.unit
def test_risk_rebalance_trigger_ignores_unchanged_static_caps() -> None:
    """RiskLayer must not force daily rebalances when approved held weights are unchanged."""
    idx = pd.date_range("2024-01-02 21:00", periods=4, freq="B", tz="UTC")
    # Day 0: sector capped to 0.15 each; Day 1: identical capped weights -> NO trigger!
    # Day 2: drawdown halves held weights to 0.075 -> must trigger!
    # Day 3: still halved at 0.075 -> NO trigger!
    capped = pd.DataFrame(
        {"AAA": [0.15, 0.15, 0.075, 0.075], "BBB": [0.15, 0.15, 0.075, 0.075]},
        index=idx,
    )
    adj_mask = pd.Series([True, True, True, True], index=idx, dtype=bool)
    trig = _risk_rebalance_trigger(capped, adj_mask)
    assert trig.tolist() == [False, False, True, False]
