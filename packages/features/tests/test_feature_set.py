"""Unit tests for build_feature_set(version) determinism and schema."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from features.feature_set import build_feature_set, feature_frame_hash
from features.labels import forward_vol_adjusted_return_rank
from features.lookahead import assert_no_lookahead
from features.transforms import cs_rank, cs_sector_neutralise, cs_winsorise, cs_zscore

FIXTURE_PATH = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "bars_sample.parquet"


@pytest.mark.unit
def test_build_feature_set_v1_shape_and_deterministic_hash() -> None:
    """Produces ~100 float64 features with an identical hash across runs."""
    bars = pd.read_parquet(FIXTURE_PATH).sort_index()
    sector_map = {"AAPL": "Technology", "MSFT": "Technology", "JPM": "Financials"}
    sector_etf_map = {"AAPL": "XLK", "MSFT": "XLK", "JPM": "XLF"}

    f1 = build_feature_set(bars, version=1, sector_map=sector_map, sector_etf_map=sector_etf_map)
    f2 = build_feature_set(
        bars.sample(frac=1.0, random_state=99),  # shuffled input order must produce same hash!
        version=1,
        sector_map=sector_map,
        sector_etf_map=sector_etf_map,
    )

    assert 95 <= f1.shape[1] <= 115
    assert len(f1) == len(bars)
    assert all(dtype == "float64" for dtype in f1.dtypes)
    assert feature_frame_hash(f1) == feature_frame_hash(f2)


@pytest.mark.unit
def test_build_feature_set_rejects_unknown_version() -> None:
    """Unknown feature set version raises ValueError."""
    bars = pd.read_parquet(FIXTURE_PATH).iloc[:50]
    with pytest.raises(ValueError, match="Unsupported feature set version"):
        build_feature_set(bars, version=99)


@pytest.mark.unit
def test_membership_mask_excludes_non_members_from_cross_sectional_transforms() -> None:
    """Non-members at t get NaN and must not affect active members' cross-sectional stats."""
    ts1 = pd.Timestamp("2024-01-02 21:00:00+00:00")
    ts2 = pd.Timestamp("2024-01-03 21:00:00+00:00")
    idx = pd.MultiIndex.from_product(
        [["AAA", "BBB", "CCC", "OUT"], [ts1, ts2]], names=["symbol", "ts"]
    )
    vals = pd.Series(
        [10.0, 10.0, 20.0, 20.0, 30.0, 30.0, 1000.0, 1000.0],
        index=idx,
        dtype="float64",
        name="sig",
    )
    # On ts1, OUT is NOT a member; on ts2, OUT enters membership.
    mask = pd.Series(
        [True, True, True, True, True, True, False, True],
        index=idx,
        dtype=bool,
    )
    sector_map = {"AAA": "Tech", "BBB": "Tech", "CCC": "Fin", "OUT": "Tech"}

    ranked = cs_rank(vals, membership_mask=mask)
    assert pd.isna(ranked.loc[("OUT", ts1)])
    # Among {AAA=10, BBB=20, CCC=30} on ts1 -> ranks 1/3, 2/3, 1.0 (NOT diluted by OUT=1000)
    assert ranked.loc[("AAA", ts1)] == pytest.approx(1.0 / 3.0)
    assert ranked.loc[("CCC", ts1)] == pytest.approx(1.0)
    # On ts2, OUT=1000 is an active member -> rank 1.0, CCC drops to 0.75
    assert ranked.loc[("OUT", ts2)] == pytest.approx(1.0)
    assert ranked.loc[("CCC", ts2)] == pytest.approx(0.75)

    z = cs_zscore(vals, membership_mask=mask)
    assert pd.isna(z.loc[("OUT", ts1)])
    # AAA/BBB/CCC mean=20, std=10 -> z = -1, 0, +1
    assert z.loc[("AAA", ts1)] == pytest.approx(-1.0)
    assert z.loc[("BBB", ts1)] == pytest.approx(0.0)
    assert z.loc[("CCC", ts1)] == pytest.approx(1.0)

    wins = cs_winsorise(vals, lower=0.05, upper=0.95, membership_mask=mask)
    assert pd.isna(wins.loc[("OUT", ts1)])
    assert wins.loc[("CCC", ts1)] <= 30.0

    sec_neut = cs_sector_neutralise(vals, sector_map, membership_mask=mask)
    assert pd.isna(sec_neut.loc[("OUT", ts1)])
    # On ts1, Tech active members are {AAA=10, BBB=20}, mean=15 -> AAA=-5, BBB=+5
    assert sec_neut.loc[("AAA", ts1)] == pytest.approx(-5.0)
    assert sec_neut.loc[("BBB", ts1)] == pytest.approx(5.0)


@pytest.mark.unit
def test_build_feature_set_with_membership_mask_has_no_lookahead() -> None:
    """PIT membership-masked v1 feature matrix passes the look-ahead test."""
    bars = pd.read_parquet(FIXTURE_PATH).sort_index()
    sector_map = {"AAPL": "Technology", "MSFT": "Technology", "JPM": "Financials"}
    sector_etf_map = {"AAPL": "XLK", "MSFT": "XLK", "JPM": "XLF"}

    ts_level = bars.index.get_level_values("ts")
    sym_level = bars.index.get_level_values("symbol")
    midpoint = sorted(ts_level.unique())[len(ts_level.unique()) // 2]
    # JPM enters membership only from midpoint onwards; SPY is never a stock member
    mask = pd.Series(
        ((sym_level != "SPY") & ((sym_level != "JPM") | (ts_level >= midpoint))),
        index=bars.index,
        dtype=bool,
    )

    feats = build_feature_set(
        bars,
        version=1,
        sector_map=sector_map,
        sector_etf_map=sector_etf_map,
        membership_mask=mask,
    )
    # Non-member JPM rows before midpoint have NaN cross-sectional features
    pre_jpm = feats.loc[("JPM", slice(None, midpoint - pd.Timedelta(seconds=1))), :]
    assert pre_jpm["ret_20d_cs_rank"].isna().all()
    assert pre_jpm["mom_12_1_sec_neut"].isna().all()

    assert_no_lookahead(
        bars,
        lambda b: build_feature_set(
            b,
            version=1,
            sector_map=sector_map,
            sector_etf_map=sector_etf_map,
            membership_mask=mask.reindex(b.index, fill_value=False),
        ),
        n_samples=15,
        seed=42,
    )

    # Label helper also masks non-members cleanly
    y = forward_vol_adjusted_return_rank(bars, horizon=5, vol_window=20, membership_mask=mask)
    assert y.loc[("JPM", slice(None, midpoint - pd.Timedelta(seconds=1)))].isna().all()
