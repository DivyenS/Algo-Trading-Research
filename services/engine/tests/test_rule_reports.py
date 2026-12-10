"""Unit tests for bootstrap drawdown & ruin-probability comparison."""

from __future__ import annotations

import numpy as np
import pytest

from engine.reports.rule_reports import bootstrap_sizing_drawdowns


@pytest.mark.unit
def test_bootstrap_martingale_has_worse_tail_drawdown_than_anti_martingale() -> None:
    # Mildly positive expectancy trade distribution with realistic losing streaks
    rng = np.random.default_rng(123)
    trade_rets = rng.choice([0.03, -0.025], size=200, p=[0.52, 0.48])

    bs_anti = bootstrap_sizing_drawdowns(
        trade_rets, "anti_martingale", base_weight=0.05, n_paths=500, path_length=150, seed=42
    )
    bs_mart = bootstrap_sizing_drawdowns(
        trade_rets,
        "martingale",
        base_weight=0.05,
        max_doublings=3,
        n_paths=500,
        path_length=150,
        seed=42,
    )
    bs_mart_hi = bootstrap_sizing_drawdowns(
        trade_rets,
        "martingale_high_cap",
        base_weight=0.05,
        max_doublings=6,
        n_paths=500,
        path_length=150,
        seed=42,
    )

    # Determinism check
    bs_mart_repeat = bootstrap_sizing_drawdowns(
        trade_rets,
        "martingale",
        base_weight=0.05,
        max_doublings=3,
        n_paths=500,
        path_length=150,
        seed=42,
    )
    assert bs_mart == bs_mart_repeat

    # Quantile ordering (more negative = deeper drawdown)
    assert bs_mart.dd_worst <= bs_mart.dd_p99 <= bs_mart.dd_p95 <= bs_mart.dd_p50 <= 0.0
    # Martingale tail DD must be deeper than anti-martingale, worse with higher cap
    assert bs_mart.dd_p95 < bs_anti.dd_p95
    assert bs_mart_hi.dd_p95 < bs_mart.dd_p95
    assert bs_mart_hi.prob_ruin_30 >= bs_mart.prob_ruin_30 >= bs_anti.prob_ruin_30
