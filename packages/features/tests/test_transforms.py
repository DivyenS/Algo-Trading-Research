"""Unit tests for cross-sectional transforms."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from features.transforms import cs_rank, cs_sector_neutralise, cs_winsorise, cs_zscore


def _make_panel(values_by_date: dict[datetime, dict[str, float]]) -> pd.Series[float]:
    tuples: list[tuple[str, datetime]] = []
    vals: list[float] = []
    for ts, sym_map in values_by_date.items():
        for sym, v in sym_map.items():
            tuples.append((sym, ts))
            vals.append(v)
    idx = pd.MultiIndex.from_tuples(tuples, names=["symbol", "ts"])
    return pd.Series(vals, index=idx, dtype="float64", name="alpha").sort_index()


@pytest.mark.unit
def test_cs_rank_is_independent_per_date_and_preserves_nans() -> None:
    """Cross-sectional rank operates per timestamp and keeps NaNs as NaN."""
    t1 = datetime(2024, 6, 10, 20, 0, tzinfo=UTC)
    t2 = datetime(2024, 6, 11, 20, 0, tzinfo=UTC)
    s = _make_panel(
        {
            t1: {"A": 10.0, "B": 20.0, "C": 30.0, "D": np.nan},
            t2: {"A": 30.0, "B": 10.0, "C": 20.0, "D": 40.0},
        }
    )
    ranked = cs_rank(s, pct=True)
    assert ranked.loc[("A", t1)] == pytest.approx(1.0 / 3.0)
    assert ranked.loc[("C", t1)] == pytest.approx(1.0)
    assert np.isnan(ranked.loc[("D", t1)])
    assert ranked.loc[("B", t2)] == pytest.approx(0.25)
    assert ranked.loc[("D", t2)] == pytest.approx(1.0)


@pytest.mark.unit
def test_cs_zscore_zero_mean_unit_std_and_handles_constant() -> None:
    """Each date has zero mean & unit sample std; constant cross-section yields NaN."""
    t1 = datetime(2024, 6, 10, 20, 0, tzinfo=UTC)
    t2 = datetime(2024, 6, 11, 20, 0, tzinfo=UTC)
    s = _make_panel(
        {
            t1: {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0},
            t2: {"A": 5.0, "B": 5.0, "C": 5.0, "D": 5.0},
        }
    )
    z = cs_zscore(s)
    z_t1 = z.xs(t1, level="ts")
    assert z_t1.mean() == pytest.approx(0.0, abs=1e-12)
    assert z_t1.std(ddof=1) == pytest.approx(1.0, rel=1e-12)
    assert z.xs(t2, level="ts").isna().all()


@pytest.mark.unit
def test_cs_winsorise_clips_extremes_per_date() -> None:
    """Outliers are clipped to the [lower, upper] cross-sectional quantiles at each ts."""
    t1 = datetime(2024, 6, 10, 20, 0, tzinfo=UTC)
    sym_map = {f"S{i}": float(i) for i in range(1, 101)}
    sym_map["S100"] = 10_000.0  # extreme upper outlier
    sym_map["S1"] = -5_000.0  # extreme lower outlier
    s = _make_panel({t1: sym_map})

    wins = cs_winsorise(s, lower=0.01, upper=0.99)
    assert wins.loc[("S100", t1)] < 200.0
    assert wins.loc[("S1", t1)] > -100.0
    assert wins.loc[("S50", t1)] == pytest.approx(50.0)


@pytest.mark.unit
def test_cs_sector_neutralise_demeans_within_sector() -> None:
    """Sector neutralisation zeroes each (ts, sector) mean without leaking across sectors."""
    t1 = datetime(2024, 6, 10, 20, 0, tzinfo=UTC)
    s = _make_panel({t1: {"AAPL": 10.0, "MSFT": 20.0, "JPM": 100.0, "BAC": 120.0}})
    sector_map = {"AAPL": "Tech", "MSFT": "Tech", "JPM": "Fin", "BAC": "Fin"}

    neut = cs_sector_neutralise(s, sector_map, standardise=False)
    assert neut.loc[("AAPL", t1)] == pytest.approx(-5.0)
    assert neut.loc[("MSFT", t1)] == pytest.approx(5.0)
    assert neut.loc[("JPM", t1)] == pytest.approx(-10.0)
    assert neut.loc[("BAC", t1)] == pytest.approx(10.0)

    neut_std = cs_sector_neutralise(s, sector_map, standardise=True)
    assert neut_std.loc[("AAPL", t1)] == pytest.approx(-1.0 / np.sqrt(2.0))
    assert neut_std.loc[("BAC", t1)] == pytest.approx(1.0 / np.sqrt(2.0))
