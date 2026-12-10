"""Unit tests for meta-labelling probability-to-bet-size mapping."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from engine.meta.sizing import (
    average_active_bet_sizes,
    discretise_bet_size,
    meta_bet_size,
    meta_bet_sizes_array,
)


@pytest.mark.unit
def test_meta_bet_size_formula_and_threshold() -> None:
    # Below p_min=0.55 -> skipped (0.0)
    assert meta_bet_size(0.40, p_min=0.55) == 0.0
    assert meta_bet_size(0.549, p_min=0.55) == 0.0

    # Exact formula at p=0.70: z = 0.2 / sqrt(0.21) = 0.43643578, m = 2*Phi(z) - 1 ~ 0.33747
    expected_raw = float(2.0 * norm.cdf(0.2 / math.sqrt(0.7 * 0.3)) - 1.0)
    assert math.isclose(meta_bet_size(0.70, p_min=0.55, step=None), expected_raw, rel_tol=1e-9)
    # Discretised to step=0.1 -> 0.3
    assert meta_bet_size(0.70, p_min=0.55, step=0.1) == 0.3

    # High confidence p=0.95 -> z = 0.45 / sqrt(0.0475) ~ 2.0647 -> m ~ 0.961 -> discretised 1.0
    assert meta_bet_size(0.95, p_min=0.55, step=0.1) == 1.0

    # Vectorized matches scalar exactly
    probs = [0.30, 0.54, 0.55, 0.70, 0.85, 0.95]
    vec = meta_bet_sizes_array(probs, p_min=0.55, step=0.1)
    expected = [meta_bet_size(p, p_min=0.55, step=0.1) for p in probs]
    assert np.allclose(vec, expected, atol=1e-12)
    assert discretise_bet_size(0.46, step=0.1) == 0.5


@pytest.mark.unit
def test_average_active_bet_sizes_concurrent_overlap_and_discretisation() -> None:
    dates = pd.date_range("2024-01-02 21:00", periods=5, freq="B", tz="UTC")
    # Bet 1 on AAA: active d0..d2, p=0.95 (m_raw ~ 0.961), side=+1
    # Bet 2 on AAA: active d1..d3, p=0.60 (m_raw ~ 0.162), side=+1
    # Bet 3 on BBB: active d0..d2, p=0.50 (< p_min=0.55 -> skipped!)
    events = pd.DataFrame(
        [
            {"symbol": "AAA", "ts": dates[0], "t1": dates[2], "side": 1, "prob": 0.95},
            {"symbol": "AAA", "ts": dates[1], "t1": dates[3], "side": 1, "prob": 0.60},
            {"symbol": "BBB", "ts": dates[0], "t1": dates[2], "side": 1, "prob": 0.50},
        ]
    )
    out = average_active_bet_sizes(events, dates, ["AAA", "BBB"], p_min=0.55, step=0.1)
    # BBB skipped everywhere
    assert (out["BBB"] == 0.0).all()
    # d0: only bet 1 (~0.961 -> 1.0)
    assert out.loc[dates[0], "AAA"] == 1.0
    # d1 & d2: average of ~0.961 and ~0.162 ~ 0.562 -> discretised 0.6
    m1 = meta_bet_size(0.95, p_min=0.55, step=None)
    m2 = meta_bet_size(0.60, p_min=0.55, step=None)
    exp_overlap = discretise_bet_size(0.5 * (m1 + m2), step=0.1)
    assert out.loc[dates[1], "AAA"] == exp_overlap
    assert out.loc[dates[2], "AAA"] == exp_overlap
    # d3: only bet 2 (~0.162 -> 0.2)
    assert out.loc[dates[3], "AAA"] == discretise_bet_size(m2, step=0.1)
    # d4: flat
    assert out.loc[dates[4], "AAA"] == 0.0
