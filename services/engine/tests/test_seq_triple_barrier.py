"""Unit and look-ahead tests for seq_triple_barrier CPU inference."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from engine.ml.seq_triple_barrier import (
    SEQ_FEATURE_COLUMNS,
    SeqTripleBarrierStrategy,
    SequenceTripleBarrierPyfuncModel,
    build_causal_sequences,
    build_symbol_vocab,
    fit_sequence_scaler,
    softmax_rows,
    tune_edge_threshold_on_validation,
)
from features.feature_set import build_feature_set


def _make_panel(n_days: int = 110) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = trading_days(date(2023, 1, 3), date(2023, 12, 29))[:n_days]
    ts = pd.DatetimeIndex([daily_bar_ts(d) for d in days])
    rng = np.random.default_rng(19)
    rows = []
    for sym, drift in (("AAA", 0.002), ("BBB", -0.001), ("CCC", 0.0005), ("SPY", 0.0004)):
        px = 100.0 * np.cumprod(1.0 + rng.normal(drift, 0.015, size=len(ts)))
        for t, c in zip(ts, px, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "ts": t,
                    "open": float(c),
                    "high": float(c) * 1.01,
                    "low": float(c) * 0.99,
                    "close": float(c),
                    "volume": 200_000,
                }
            )
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()
    feats = build_feature_set(bars, version=1)
    return bars, feats


@pytest.mark.unit
def test_seq_feature_columns_all_exist_in_v1_feature_set() -> None:
    _, feats = _make_panel(n_days=70)
    missing = set(SEQ_FEATURE_COLUMNS) - set(feats.columns)
    assert not missing, f"Missing SEQ_FEATURE_COLUMNS in v1 features: {missing}"
    assert len(SEQ_FEATURE_COLUMNS) == 30


@pytest.mark.unit
def test_build_causal_sequences_and_unk_symbol_embedding() -> None:
    _, feats = _make_panel(n_days=75)
    vocab = build_symbol_vocab(["AAA", "BBB"])  # CCC intentionally omitted -> <UNK>=0
    mean_v, std_v = fit_sequence_scaler(feats, SEQ_FEATURE_COLUMNS)
    x_seq, sym_ids, idx = build_causal_sequences(
        feats,
        feature_columns=SEQ_FEATURE_COLUMNS,
        symbol_to_idx=vocab,
        feat_mean=mean_v,
        feat_std=std_v,
        seq_len=60,
    )
    # 4 symbols * (75 - 60 + 1) = 64 windows
    assert x_seq.shape == (64, 60, 30)
    assert x_seq.dtype == np.float32
    assert sym_ids.dtype == np.int64
    assert np.isfinite(x_seq).all()
    # CCC maps to 0 (<UNK>)
    ccc_positions = [i for i, (sym, _) in enumerate(idx) if sym == "CCC"]
    assert all(int(sym_ids[i]) == 0 for i in ccc_positions)


@pytest.mark.unit
def test_seq_triple_barrier_strategy_zero_lookahead_and_threshold() -> None:
    bars, feats = _make_panel(n_days=105)
    vocab = build_symbol_vocab(["AAA", "BBB", "CCC"])
    mean_v, std_v = fit_sequence_scaler(feats, SEQ_FEATURE_COLUMNS)

    def deterministic_predictor(x_seq: np.ndarray, sym_ids: np.ndarray) -> np.ndarray:
        # Purely function of each sample's 60-day causal window + symbol id
        last_signal = x_seq[:, -1, 0] + 0.1 * sym_ids.astype(np.float32)
        logits = np.stack([-last_signal, np.zeros_like(last_signal), last_signal], axis=1)
        return softmax_rows(logits)

    strat = SeqTripleBarrierStrategy(
        predictor=deterministic_predictor,
        symbol_to_idx=vocab,
        feat_mean=tuple(mean_v),
        feat_std=tuple(std_v),
        seq_len=60,
        threshold=0.05,
        etf_symbols=frozenset({"SPY"}),
    )
    full_w = strat.target_weights(bars, feats)
    assert (full_w["SPY"] == 0.0).all()
    assert float(full_w.max().max()) <= strat.max_symbol_weight + 1e-12
    assert (full_w.sum(axis=1) > 0.0).any()

    # No look-ahead truncation across 3 dates after 60-bar warm-up
    all_ts = list(full_w.index)
    for cut_idx in (65, 80, 95):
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

    # Validation threshold tuning helper
    py_helper = SequenceTripleBarrierPyfuncModel(
        symbol_to_idx=vocab,
        feat_mean=mean_v,
        feat_std=std_v,
        seq_len=60,
        threshold=0.05,
    )
    probs = py_helper.predict_from_features(feats, predictor=deterministic_predictor)
    assert math.isclose(
        float((probs["p_down"] + probs["p_timeout"] + probs["p_up"]).mean()), 1.0, rel_tol=1e-6
    )
    synth_ret = probs["edge"] * 0.05
    best_th, tbl = tune_edge_threshold_on_validation(probs, synth_ret, min_trades=5)
    assert best_th in set(tbl["threshold"])


@pytest.mark.unit
def test_seq_pyfunc_model_getstate_drops_non_picklable_predictor() -> None:
    """Verify cloudpickle/pickle succeeds even after _predictor is populated (MLflow 2.22)."""
    import pickle

    class _Unpicklable:
        def __getstate__(self) -> object:
            raise TypeError("cannot pickle C++ InferenceSession")

    py_model = SequenceTripleBarrierPyfuncModel(threshold=0.25, architecture="lstm")
    py_model._predictor = _Unpicklable()  # type: ignore[assignment]
    raw = pickle.dumps(py_model)
    restored = pickle.loads(raw)
    assert restored._predictor is None
    assert restored.threshold == 0.25
    assert restored.architecture == "lstm"
