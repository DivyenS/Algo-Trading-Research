"""Unit and look-ahead tests for Gaussian HMM regime detector."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from engine.ml.hmm_regime import (
    build_regime_observations,
    compute_regime_weight_series,
    fit_gaussian_hmm,
    learn_regime_strategy_weights,
    select_gaussian_hmm_by_bic,
)
from engine.portfolio.combiner import combine_strategies


def _make_regime_bars(n_days: int = 360) -> pd.DataFrame:
    days = trading_days(date(2021, 1, 4), date(2024, 12, 31))[:n_days]
    ts = pd.DatetimeIndex([daily_bar_ts(d) for d in days])
    rng = np.random.default_rng(77)

    # 3 distinct synthetic regimes: calm bull (0..120), choppy (120..240), stress bear (240..360)
    spy_rets = np.concatenate(
        [
            rng.normal(0.0010, 0.006, size=120),
            rng.normal(0.0000, 0.014, size=120),
            rng.normal(-0.0018, 0.028, size=n_days - 240),
        ]
    )
    rows = []
    for sym, beta in (("SPY", 1.0), ("AAA", 1.1), ("BBB", 0.9), ("CCC", 1.2), ("DDD", 0.8)):
        idio = rng.normal(0.0, 0.005, size=n_days) if sym != "SPY" else np.zeros(n_days)
        px = 100.0 * np.cumprod(1.0 + beta * spy_rets + idio)
        for t, c in zip(ts, px, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "ts": t,
                    "open": float(c),
                    "high": float(c) * 1.01,
                    "low": float(c) * 0.99,
                    "close": float(c),
                    "volume": 500_000,
                }
            )
    return pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()


@pytest.mark.unit
def test_hmm_filtered_probabilities_have_zero_lookahead() -> None:
    """Truncating bars at any date t yields identical filtered regime probs up to t."""
    bars = _make_regime_bars(360)
    obs_full = build_regime_observations(bars, exclude_symbols=["SPY"])
    assert list(obs_full.columns) == ["spy_ret_1d", "spy_rvol_20", "breadth_above_sma50"]
    assert len(obs_full) >= 300

    # Fit on first half (training window)
    train_obs = obs_full.iloc[:200]
    hmm = fit_gaussian_hmm(train_obs, n_states=3, seed=42)
    probs_full = hmm.filter_probabilities(obs_full)

    # Probabilities sum to 1.0 on every date
    prob_cols = [f"prob_state_{k}" for k in range(3)]
    row_sums = probs_full[prob_cols].sum(axis=1)
    assert np.allclose(row_sums.to_numpy(), 1.0, atol=1e-9)

    # Check truncation across 10 distinct dates (both in-sample and out-of-sample)
    all_ts = list(obs_full.index)
    for cut_idx in range(50, len(all_ts) - 10, 25):
        cut_ts = all_ts[cut_idx]
        trunc_bars = bars.loc[bars.index.get_level_values("ts") <= cut_ts]
        obs_trunc = build_regime_observations(trunc_bars, exclude_symbols=["SPY"])
        probs_trunc = hmm.filter_probabilities(obs_trunc)
        pd.testing.assert_frame_equal(
            probs_full.loc[:cut_ts],
            probs_trunc,
            check_exact=False,
            atol=1e-12,
        )


@pytest.mark.unit
def test_hmm_bic_selection_and_combiner_regime_weights() -> None:
    bars = _make_regime_bars(360)
    obs = build_regime_observations(bars, exclude_symbols=["SPY"])
    winner, comparison = select_gaussian_hmm_by_bic(obs, candidate_states=(3, 4), seed=42)
    assert winner.n_states in (3, 4)
    assert len(comparison) == 2
    assert winner.train_bic == min(c["bic"] for c in comparison)

    # Canonical volatility ordering: state 0 mean vol <= last state mean vol
    summary = winner.state_summary_unscaled()
    assert float(summary.iloc[0]["mean_spy_rvol_20"]) <= float(summary.iloc[-1]["mean_spy_rvol_20"])

    # Learn regime weights on synthetic strategy returns and verify combiner integration
    filtered = winner.filter_probabilities(obs)
    rng = np.random.default_rng(11)
    strat_rets = {
        "trend": pd.Series(rng.normal(0.0005, 0.01, size=len(obs)), index=obs.index),
        "meanrev": pd.Series(rng.normal(0.0003, 0.008, size=len(obs)), index=obs.index),
    }
    state_w = learn_regime_strategy_weights(filtered, strat_rets)
    assert len(state_w) == winner.n_states
    for k in range(winner.n_states):
        assert math.isclose(np.mean(list(state_w[k].values())), 1.0, rel_tol=1e-2)

    regime_ts = compute_regime_weight_series(filtered, state_w)
    assert list(regime_ts.columns) == ["meanrev", "trend"]
    assert (regime_ts > 0.0).all().all()

    # Feed directly into combine_strategies
    w_trend = pd.DataFrame({"AAA": 0.5, "BBB": 0.5}, index=obs.index)
    w_mr = pd.DataFrame({"AAA": 0.2, "BBB": 0.8}, index=obs.index)
    combined = combine_strategies(
        {"trend": w_trend, "meanrev": w_mr},
        strat_rets,
        regime_weights=regime_ts,
    )
    assert combined.target_weights.shape == (len(obs), 2)
    assert np.allclose(combined.strategy_allocations.sum(axis=1).to_numpy(), 1.0, atol=1e-9)
