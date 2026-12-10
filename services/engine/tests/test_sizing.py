"""Unit tests for position-sizing methods."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from engine.sizing import (
    anti_martingale,
    atr_risk,
    build_sizer_from_config,
    fractional_kelly,
    martingale,
    vol_target,
)


@pytest.mark.unit
def test_vol_target_scalar_and_series() -> None:
    sizer = vol_target(target_ann_vol=0.10, max_weight=1.0)
    assert math.isclose(sizer(0.20), 0.50, rel_tol=1e-12)
    assert math.isclose(sizer(0.05), 1.00, rel_tol=1e-12)  # capped by max_weight
    assert sizer(0.0) == 0.0
    assert sizer(-0.1) == 0.0
    assert sizer(float("nan")) == 0.0

    unbounded = vol_target(target_ann_vol=0.10)
    assert math.isclose(unbounded(0.05), 2.0, rel_tol=1e-12)

    series = pd.Series([0.20, 0.05, np.nan, 0.0], index=["A", "B", "C", "D"])
    out = sizer(series)
    np.testing.assert_allclose(out.to_numpy(), [0.50, 1.00, 0.0, 0.0], atol=1e-12)


@pytest.mark.unit
def test_atr_risk_weight_and_shares() -> None:
    sizer = atr_risk(risk_per_trade=0.01, n_atr=2.0)
    # price=100, atr=2.5 -> stop_dist=5.0 -> 5% risk per $ -> weight = 0.01 / 0.05 = 0.20
    assert math.isclose(sizer(100.0, 2.5), 0.20, rel_tol=1e-12)
    # On $100,000 equity: risk $1,000 / $5 stop = 200 shares
    assert math.isclose(sizer.shares(100_000.0, 100.0, 2.5), 200.0, rel_tol=1e-12)

    capped = atr_risk(risk_per_trade=0.01, n_atr=2.0, max_weight=0.10)
    assert math.isclose(capped(100.0, 2.5), 0.10, rel_tol=1e-12)
    assert sizer(100.0, 0.0) == 0.0
    assert sizer(0.0, 2.5) == 0.0

    prices = pd.Series([100.0, 50.0, 100.0])
    atrs = pd.Series([2.5, 5.0, float("nan")])
    out = sizer(prices, atrs)
    np.testing.assert_allclose(out.to_numpy(), [0.20, 0.05, 0.0], atol=1e-12)


@pytest.mark.unit
def test_fractional_kelly_binary_and_continuous() -> None:
    sizer = fractional_kelly(f=0.25)
    # p=0.60, b=2.0 -> full Kelly = 0.60 - 0.40/2.0 = 0.40 -> 0.25 * 0.40 = 0.10
    assert math.isclose(sizer(0.60, 2.0), 0.10, rel_tol=1e-12)
    assert math.isclose(sizer.from_win_loss(0.60, 200.0, -100.0), 0.10, rel_tol=1e-12)
    # Negative edge must return 0.0
    assert sizer(0.30, 1.5) == 0.0
    # Continuous Gaussian Kelly: mu=0.08, var=0.04 -> full=2.0 -> 0.25*2.0 = 0.50
    assert math.isclose(sizer.from_moments(0.08, 0.04), 0.50, rel_tol=1e-12)
    assert sizer.from_moments(-0.02, 0.04) == 0.0

    with pytest.raises(ValueError, match="Kelly fraction"):
        fractional_kelly(f=0.0)
    with pytest.raises(ValueError, match="Kelly fraction"):
        fractional_kelly(f=1.5)


@pytest.mark.unit
def test_martingale_enforces_cap_and_resets_on_win() -> None:
    sizer = martingale(base=0.02, max_doublings=3)
    assert math.isclose(sizer.max_size, 0.16, rel_tol=1e-12)

    assert math.isclose(sizer(0), 0.02, rel_tol=1e-12)
    assert math.isclose(sizer(1), 0.04, rel_tol=1e-12)
    assert math.isclose(sizer(2), 0.08, rel_tol=1e-12)
    assert math.isclose(sizer(3), 0.16, rel_tol=1e-12)
    # Cap enforced beyond max_doublings
    for streak in (4, 5, 10, 100):
        assert math.isclose(sizer(streak), 0.16, rel_tol=1e-12)

    # Sequential PnLs: 5 consecutive losses, then a win, then a loss
    pnls = [-10.0, -10.0, -10.0, -10.0, -10.0, 25.0, -5.0]
    expected = [0.02, 0.04, 0.08, 0.16, 0.16, 0.16, 0.02]
    np.testing.assert_allclose(sizer.size_sequence(pnls), expected, atol=1e-12)


@pytest.mark.unit
def test_anti_martingale_enforces_cap_and_resets_on_loss() -> None:
    sizer = anti_martingale(base=0.02, step=0.5, max_steps=3)
    assert math.isclose(sizer.max_size, 0.05, rel_tol=1e-12)

    assert math.isclose(sizer(0), 0.02, rel_tol=1e-12)
    assert math.isclose(sizer(1), 0.03, rel_tol=1e-12)
    assert math.isclose(sizer(2), 0.04, rel_tol=1e-12)
    assert math.isclose(sizer(3), 0.05, rel_tol=1e-12)
    assert math.isclose(sizer(10), 0.05, rel_tol=1e-12)

    pnls = [10.0, 10.0, 10.0, 10.0, -5.0, 10.0]
    expected = [0.02, 0.03, 0.04, 0.05, 0.05, 0.02]
    np.testing.assert_allclose(sizer.size_sequence(pnls), expected, atol=1e-12)


@pytest.mark.unit
def test_build_sizer_from_config() -> None:
    s1 = build_sizer_from_config({"method": "vol_target", "target_ann_vol": 0.12})
    assert math.isclose(s1(0.24), 0.50, rel_tol=1e-12)  # type: ignore[operator]

    s2 = build_sizer_from_config({"method": "atr_risk", "risk_per_trade": 0.01, "n_atr": 2.0})
    assert math.isclose(s2(100.0, 2.5), 0.20, rel_tol=1e-12)  # type: ignore[operator]

    with pytest.raises(ValueError, match="Unsupported sizing method"):
        build_sizer_from_config({"method": "unknown"})
