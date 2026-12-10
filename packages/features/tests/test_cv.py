"""Unit tests for AFML ch. 4 sample uniqueness weights and ch. 7 PurgedKFold."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features.cv import PurgedKFold, sample_uniqueness_weights


@pytest.mark.unit
def test_sample_uniqueness_weights_exact_afml_values() -> None:
    """Verify exact AFML ch. 4 average uniqueness on overlapping and disjoint intervals."""
    dates = pd.date_range("2024-01-02 21:00", periods=6, freq="B", tz="UTC")
    # Event 0: [d0, d1] -> d0 has c=1, d1 has c=2 -> u_bar = (1.0 + 0.5) / 2 = 0.75
    # Event 1: [d1, d2] -> d1 has c=2, d2 has c=1 -> u_bar = (0.5 + 1.0) / 2 = 0.75
    # Event 2: [d4, d5] -> disjoint -> d4 has c=1, d5 has c=1 -> u_bar = 1.0
    t0 = [dates[0], dates[1], dates[4]]
    t1 = [dates[1], dates[2], dates[5]]
    w = sample_uniqueness_weights(t0, t1, normalize=False)
    assert math.isclose(float(w[0]), 0.75, rel_tol=1e-12)
    assert math.isclose(float(w[1]), 0.75, rel_tol=1e-12)
    assert math.isclose(float(w[2]), 1.00, rel_tol=1e-12)

    # Normalized weights preserve ratios and average to 1.0
    w_norm = sample_uniqueness_weights(t0, t1, normalize=True)
    assert math.isclose(float(np.mean(w_norm)), 1.0, rel_tol=1e-12)
    assert math.isclose(float(w_norm[2] / w_norm[0]), 1.0 / 0.75, rel_tol=1e-12)

    # Per-symbol mode: events on distinct symbols do not reduce each other's uniqueness
    w_sym = sample_uniqueness_weights(t0, t1, symbols=["AAA", "BBB", "AAA"], per_symbol=True)
    assert np.allclose(w_sym, [1.0, 1.0, 1.0], atol=1e-12)


@pytest.mark.unit
def test_purged_kfold_zero_overlap_and_embargo_enforcement() -> None:
    """Verify PurgedKFold eliminates all [t0, t1] label overlap and enforces post-test embargo."""
    dates = pd.date_range("2022-01-03 21:00", periods=100, freq="B", tz="UTC")
    # 2 events per day with 5-bar holding horizon
    t0_list: list[pd.Timestamp] = []
    t1_list: list[pd.Timestamp] = []
    for i in range(90):
        for _ in range(2):
            t0_list.append(dates[i])
            t1_list.append(dates[i + 5])

    t0_idx = pd.DatetimeIndex(t0_list)
    t1_idx = pd.DatetimeIndex(t1_list)

    cv = PurgedKFold(n_splits=5, embargo_days=3)
    splits = list(cv.split(t0_idx, t1_idx))
    assert len(splits) == 5

    all_test: list[int] = []
    for train_idx, test_idx in splits:
        assert len(train_idx) > 0
        assert len(test_idx) > 0
        # Disjoint indices
        assert len(set(train_idx).intersection(set(test_idx))) == 0
        all_test.extend(test_idx.tolist())

        test_t0_min = t0_idx[test_idx].min()
        test_t0_max = t0_idx[test_idx].max()
        test_t1_max = t1_idx[test_idx].max()

        # No training sample may overlap [test_t0_min, test_t1_max]
        for j in train_idx:
            overlaps = (t0_idx[j] <= test_t1_max) and (t1_idx[j] >= test_t0_min)
            assert not overlaps, f"Leakage: train {j} [{t0_idx[j]}..{t1_idx[j]}] overlaps test"

        # Embargo: no training sample immediately within 3 dates after test_t0_max
        post_test_train = train_idx[t0_idx[train_idx] > test_t0_max]
        if len(post_test_train) > 0:
            test_end_pos = int(dates.get_loc(test_t0_max))
            min_post_pos = int(dates.get_loc(t0_idx[post_test_train].min()))
            assert min_post_pos > test_end_pos + 3

    # Every sample appears in exactly one test fold
    assert sorted(all_test) == list(range(len(t0_idx)))
