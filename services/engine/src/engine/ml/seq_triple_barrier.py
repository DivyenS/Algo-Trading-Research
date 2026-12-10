"""``seq_triple_barrier``: 60-day sequence model CPU inference (ONNX / TorchScript).

Inputs: 60-day causal windows of 30 selected ``FEATURE_SET_VERSION=1`` features plus an
integer symbol embedding index (0 reserved for ``<UNK>``).
Outputs: 3-class probabilities ``[P(down), P(timeout), P(up)]`` corresponding to triple-barrier
labels ``(-1, 0, +1)`` with ``side=+1``.
Strategy: long when ``P(up) - P(down) > threshold`` (tuned on validation fold).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
import pandas as pd
from mlflow.pyfunc import PythonModel
from sqlalchemy import Engine

from engine.strategies._helpers import (
    extract_feature_wide,
    load_etf_symbols,
    normalize_bars_multiindex,
    pivot_bars_ohlc,
    wide_to_signals,
)
from engine.strategies.base import validate_signals_frame
from features.indicators import realised_volatility

# Exact 30 selected point-in-time features from FEATURE_SET_VERSION=1
SEQ_FEATURE_COLUMNS: tuple[str, ...] = (
    # Returns & momentum (7)
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "log_ret_1d",
    "mom_12_1",
    "mom_3_1",
    # Volatility & range (7)
    "rvol_10",
    "rvol_20",
    "rvol_60",
    "rvol_ratio_20_60",
    "atr_pct_14",
    "parkinson_vol_20",
    "hl_range_pct",
    # Trend & oscillators (11)
    "close_vs_sma_10",
    "close_vs_sma_20",
    "close_vs_sma_50",
    "close_vs_sma_200",
    "sma_50_vs_200",
    "adx_14",
    "rsi_2",
    "rsi_14",
    "macd_hist_12_26_9",
    "bb_pct_b_20_2",
    "donchian_pos_20",
    # Liquidity, price action & cross-sectional (5)
    "vol_zscore_20",
    "overnight_gap",
    "intraday_ret",
    "rel_ret_spy_20",
    "ret_20d_cs_rank",
)

DEFAULT_SEQ_LEN: int = 60
CLASS_INDEX_DOWN: int = 0
CLASS_INDEX_TIMEOUT: int = 1
CLASS_INDEX_UP: int = 2


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax returning ``float64`` probabilities."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    sums = np.sum(exp_vals, axis=-1, keepdims=True)
    return np.asarray(exp_vals / np.where(sums > 0.0, sums, 1.0), dtype=np.float64)


def fit_sequence_scaler(
    features: pd.DataFrame,
    feature_columns: Sequence[str] = SEQ_FEATURE_COLUMNS,
) -> tuple[list[float], list[float]]:
    """Fit per-feature mean and std on training rows (never on validation/holdout)."""
    sub = features.reindex(columns=list(feature_columns)).astype("float64")
    means = sub.mean(axis=0, skipna=True).fillna(0.0).to_numpy(dtype=np.float64)
    stds = sub.std(axis=0, ddof=0, skipna=True).fillna(1.0).to_numpy(dtype=np.float64)
    stds = np.where(stds > 1e-8, stds, 1.0)
    return means.tolist(), stds.tolist()


def build_symbol_vocab(symbols: Sequence[str]) -> dict[str, int]:
    """Build deterministic ``symbol -> int`` embedding lookup (``0`` reserved for ``<UNK>``)."""
    ordered = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    return {sym: idx + 1 for idx, sym in enumerate(ordered)}


def build_causal_sequences(
    features: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = SEQ_FEATURE_COLUMNS,
    symbol_to_idx: Mapping[str, int] | None = None,
    feat_mean: Sequence[float] | None = None,
    feat_std: Sequence[float] | None = None,
    seq_len: int = DEFAULT_SEQ_LEN,
    clip_z: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, pd.MultiIndex]:
    """Build causal ``(N, seq_len, F)`` feature windows and ``(N,)`` symbol IDs.

    Window for ``(symbol, ts_k)`` uses rows ``k - seq_len + 1 .. k`` of that symbol,
    guaranteeing no look-ahead. Missing feature values are imputed to ``0.0`` after scaling.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len!r}")
    if not isinstance(features.index, pd.MultiIndex) or list(features.index.names) != [
        "symbol",
        "ts",
    ]:
        raise ValueError("features must have MultiIndex(names=['symbol', 'ts'])")

    cols = list(feature_columns)
    n_feat = len(cols)
    sub = features.reindex(columns=cols).sort_index().astype("float64")

    mean_arr = (
        np.asarray(feat_mean, dtype=np.float64)
        if feat_mean is not None
        else np.zeros(n_feat, dtype=np.float64)
    )
    std_arr = (
        np.asarray(feat_std, dtype=np.float64)
        if feat_std is not None
        else np.ones(n_feat, dtype=np.float64)
    )
    std_arr = np.where(std_arr > 1e-8, std_arr, 1.0)
    vocab = symbol_to_idx or {}

    windows: list[np.ndarray] = []
    sym_ids: list[int] = []
    index_pairs: list[tuple[str, pd.Timestamp]] = []

    for sym_key, grp in sub.groupby(level="symbol", sort=True):
        sym = str(sym_key)
        ts_vals = grp.index.get_level_values("ts").tolist()
        raw = grp.to_numpy(dtype=np.float64)
        if len(raw) < seq_len:
            continue

        scaled = (raw - mean_arr) / std_arr
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=clip_z, neginf=-clip_z)
        scaled = np.clip(scaled, -clip_z, clip_z).astype(np.float32)

        sid = int(vocab.get(sym, 0))
        for end_idx in range(seq_len - 1, len(raw)):
            windows.append(scaled[end_idx - seq_len + 1 : end_idx + 1])
            sym_ids.append(sid)
            index_pairs.append((sym, pd.Timestamp(ts_vals[end_idx])))

    if not windows:
        empty_x = np.zeros((0, seq_len, n_feat), dtype=np.float32)
        empty_s = np.zeros((0,), dtype=np.int64)
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"])
        return empty_x, empty_s, empty_idx

    x_arr = np.stack(windows, axis=0).astype(np.float32)
    s_arr = np.asarray(sym_ids, dtype=np.int64)
    out_idx = pd.MultiIndex.from_tuples(index_pairs, names=["symbol", "ts"])
    return x_arr, s_arr, out_idx


class OnnxSequencePredictor:
    """CPU-only ONNX Runtime predictor for LSTM/TCN triple-barrier models."""

    def __init__(self, onnx_path: str | Path, *, batch_size: int = 512) -> None:
        raw_str = str(onnx_path)
        candidate = Path(raw_str)
        if not candidate.is_file() and "\\" in raw_str:
            # Handle MLflow artifacts logged on Windows and loaded inside Linux containers
            candidate = Path(raw_str.replace("\\", "/"))
        self.onnx_path = candidate
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model artifact not found: {self.onnx_path}")
        self.batch_size = max(1, int(batch_size))
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        inputs = [inp.name for inp in self.session.get_inputs()]
        self.features_input = inputs[0]
        self.symbol_input = inputs[1] if len(inputs) > 1 else None
        self.output_name = self.session.get_outputs()[0].name

    def predict_proba(self, x_seq: np.ndarray, symbol_ids: np.ndarray) -> np.ndarray:
        """Run batched CPU inference and return ``(N, 3)`` probabilities ``[down, timeout, up]``."""
        n_rows = len(x_seq)
        if n_rows == 0:
            return np.zeros((0, 3), dtype=np.float64)

        chunks: list[np.ndarray] = []
        for start in range(0, n_rows, self.batch_size):
            end = min(start + self.batch_size, n_rows)
            feed: dict[str, np.ndarray] = {
                self.features_input: np.ascontiguousarray(x_seq[start:end], dtype=np.float32)
            }
            if self.symbol_input is not None:
                feed[self.symbol_input] = np.ascontiguousarray(
                    symbol_ids[start:end], dtype=np.int64
                )
            logits = self.session.run([self.output_name], feed)[0]
            chunks.append(softmax_rows(np.asarray(logits, dtype=np.float64)))
        return np.vstack(chunks)


class SequenceTripleBarrierPyfuncModel(PythonModel):
    """MLflow PyFunc wrapper running ONNX CPU inference for ``seq_triple_barrier``."""

    def __init__(
        self,
        *,
        feature_columns: Sequence[str] = SEQ_FEATURE_COLUMNS,
        symbol_to_idx: Mapping[str, int] | None = None,
        feat_mean: Sequence[float] | None = None,
        feat_std: Sequence[float] | None = None,
        seq_len: int = DEFAULT_SEQ_LEN,
        threshold: float = 0.10,
        feature_set_version: int = 1,
        architecture: str = "lstm",
    ) -> None:
        self.feature_columns = list(feature_columns)
        self.symbol_to_idx = dict(symbol_to_idx or {})
        self.feat_mean = list(feat_mean) if feat_mean is not None else [0.0] * len(feature_columns)
        self.feat_std = list(feat_std) if feat_std is not None else [1.0] * len(feature_columns)
        self.seq_len = int(seq_len)
        self.threshold = float(threshold)
        self.feature_set_version = int(feature_set_version)
        self.architecture = architecture
        self._predictor: OnnxSequencePredictor | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Exclude non-picklable C++ ONNX Runtime session when MLflow serializes the model."""
        state = dict(self.__dict__)
        state["_predictor"] = None
        return state

    def load_context(self, context: Any) -> None:
        """Load ONNX artifact into CPU ``onnxruntime.InferenceSession``."""
        onnx_path = context.artifacts.get("onnx_model")
        if onnx_path:
            self._predictor = OnnxSequencePredictor(onnx_path)

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Predict ``[p_down, p_timeout, p_up, edge]`` from a ``(symbol, ts)`` feature frame."""
        del context, params
        if self._predictor is None:
            raise RuntimeError("ONNX predictor not loaded (call load_context or supply predictor)")
        return self.predict_from_features(model_input, predictor=self._predictor.predict_proba)

    def predict_from_features(
        self,
        features: pd.DataFrame,
        *,
        predictor: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> pd.DataFrame:
        """Build causal 60-day windows and invoke ``predictor(x_seq, symbol_ids)``."""
        x_seq, sym_ids, idx = build_causal_sequences(
            features,
            feature_columns=self.feature_columns,
            symbol_to_idx=self.symbol_to_idx,
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
            seq_len=self.seq_len,
        )
        if len(x_seq) == 0:
            return pd.DataFrame(
                columns=["p_down", "p_timeout", "p_up", "edge"],
                index=idx,
                dtype="float64",
            )
        probs = np.asarray(predictor(x_seq, sym_ids), dtype=np.float64)
        if probs.ndim != 2 or probs.shape[1] != 3:
            raise ValueError(f"Expected predictor output shape (N, 3), got {probs.shape}")
        p_down = probs[:, CLASS_INDEX_DOWN]
        p_timeout = probs[:, CLASS_INDEX_TIMEOUT]
        p_up = probs[:, CLASS_INDEX_UP]
        return pd.DataFrame(
            {
                "p_down": p_down,
                "p_timeout": p_timeout,
                "p_up": p_up,
                "edge": p_up - p_down,
            },
            index=idx,
            dtype="float64",
        )


def tune_edge_threshold_on_validation(
    probs_val: pd.DataFrame,
    forward_returns_val: pd.Series[float],
    *,
    candidates: Sequence[float] = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25),
    min_trades: int = 20,
) -> tuple[float, pd.DataFrame]:
    """Select the ``P(up) - P(down) > threshold`` cutoff on a validation fold."""
    merged = pd.DataFrame(
        {"edge": probs_val["edge"], "ret": forward_returns_val.reindex(probs_val.index)}
    ).dropna()

    rows: list[dict[str, float]] = []
    best_th = float(candidates[0])
    best_score = -np.inf

    for th in candidates:
        sel = merged.loc[merged["edge"] > float(th), "ret"]
        n_tr = len(sel)
        if n_tr < min_trades:
            mean_r = 0.0
            std_r = 0.0
            sr = -np.inf
        else:
            mean_r = float(sel.mean())
            std_r = float(sel.std(ddof=1))
            sr = mean_r / std_r if std_r > 1e-12 else 0.0
        rows.append(
            {
                "threshold": float(th),
                "n_signals": float(n_tr),
                "mean_ret": mean_r,
                "std_ret": std_r,
                "signal_ir": sr if np.isfinite(sr) else 0.0,
            }
        )
        if sr > best_score:
            best_score = sr
            best_th = float(th)

    return best_th, pd.DataFrame(rows)


@dataclass(frozen=True)
class SeqTripleBarrierStrategy:
    """Inference strategy: long when ``P(up) - P(down) > threshold`` (inverse-vol sized)."""

    predictor: Callable[[np.ndarray, np.ndarray], np.ndarray]
    feature_columns: tuple[str, ...] = SEQ_FEATURE_COLUMNS
    symbol_to_idx: Mapping[str, int] = field(default_factory=dict)
    feat_mean: tuple[float, ...] = field(default_factory=lambda: (0.0,) * len(SEQ_FEATURE_COLUMNS))
    feat_std: tuple[float, ...] = field(default_factory=lambda: (1.0,) * len(SEQ_FEATURE_COLUMNS))
    seq_len: int = DEFAULT_SEQ_LEN
    threshold: float = 0.10
    vol_window: int = 20
    vol_floor_ann: float = 0.05
    max_symbol_weight: float = 0.10
    name: str = "seq_triple_barrier"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    trade_etfs: bool = False
    etf_symbols: frozenset[str] = field(default_factory=load_etf_symbols)

    def _compute_wide_state(
        self, bars: pd.DataFrame, features: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        norm = normalize_bars_multiindex(bars)
        _, _, _, close_w = pivot_bars_ohlc(norm)
        timestamps = pd.DatetimeIndex(close_w.index)
        symbols = list(close_w.columns)
        n_bars, n_syms = len(timestamps), len(symbols)

        rvol_col = f"rvol_{self.vol_window}"
        rvol_w = extract_feature_wide(
            norm,
            features,
            rvol_col,
            timestamps,
            symbols,
            fallback=lambda b: realised_volatility(b, windows=(self.vol_window,))[rvol_col],
        )

        helper = SequenceTripleBarrierPyfuncModel(
            feature_columns=self.feature_columns,
            symbol_to_idx=self.symbol_to_idx,
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
            seq_len=self.seq_len,
            threshold=self.threshold,
        )
        preds = helper.predict_from_features(features, predictor=self.predictor)
        edge_w = (
            preds["edge"].unstack(level="symbol").reindex(index=timestamps, columns=symbols)
            if not preds.empty
            else pd.DataFrame(np.nan, index=timestamps, columns=symbols, dtype="float64")
        )

        eligible_mask = np.array(
            [self.trade_etfs or (sym not in self.etf_symbols) for sym in symbols], dtype=bool
        )
        close_arr = close_w.to_numpy(dtype=np.float64)
        edge_arr = edge_w.to_numpy(dtype=np.float64)
        vol_arr = rvol_w.to_numpy(dtype=np.float64)

        w_out = np.zeros((n_bars, n_syms), dtype=np.float64)
        side_out = np.zeros((n_bars, n_syms), dtype=np.int8)
        strength_out = np.zeros((n_bars, n_syms), dtype=np.float64)

        for t in range(n_bars):
            active = (
                eligible_mask
                & np.isfinite(close_arr[t])
                & np.isfinite(edge_arr[t])
                & (edge_arr[t] > self.threshold)
                & np.isfinite(vol_arr[t])
                & (vol_arr[t] > 0.0)
            )
            idxs = np.flatnonzero(active)
            if len(idxs) == 0:
                continue

            eff_vol = np.maximum(vol_arr[t, idxs], self.vol_floor_ann)
            inv_vol = 1.0 / eff_vol
            raw_w = inv_vol / float(np.sum(inv_vol))
            capped_w = np.minimum(raw_w, self.max_symbol_weight)
            w_out[t, idxs] = capped_w
            side_out[t, idxs] = 1
            strength_out[t, idxs] = np.clip(edge_arr[t, idxs], 0.0, 1.0)

        return (
            pd.DataFrame(w_out, index=timestamps, columns=symbols, dtype="float64"),
            pd.DataFrame(side_out, index=timestamps, columns=symbols, dtype="int8"),
            pd.DataFrame(strength_out, index=timestamps, columns=symbols, dtype="float64"),
        )

    def required_features(self) -> list[str]:
        """Return the 30 point-in-time feature columns required by the sequence model."""
        return list(self.feature_columns)

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Strategy-protocol entrypoint delegating to ``generate_signals``."""
        return validate_signals_frame(self.generate_signals(bars, feats))

    def generate_signals(self, bars: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Emit long signals whenever ``P(up) - P(down) > threshold``."""
        _, side_df, strength_df = self._compute_wide_state(bars, features)
        return wide_to_signals(side_df, strength_df)

    def target_weights(self, bars: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Emit capped inverse-vol long target weights for active sequence signals."""
        w_df, _, _ = self._compute_wide_state(bars, features)
        return w_df


@dataclass(frozen=True)
class SeqTripleBarrierValidationStrategy:
    """Validation-fold wrapper prepending strictly-prior warm-up rows for 60-day windows."""

    base: SeqTripleBarrierStrategy
    warmup_bars: pd.DataFrame
    warmup_feats: pd.DataFrame
    name: str = "seq_triple_barrier"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    rebalance_mode: Literal["always", "entry_exit"] = "always"

    def required_features(self) -> list[str]:
        """Return required sequence feature columns."""
        return self.base.required_features()

    def _combine_with_warmup(
        self, bars: pd.DataFrame, feats: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
        val_ts = pd.DatetimeIndex(
            pd.to_datetime(bars.index.get_level_values("ts").unique(), utc=True)
        ).sort_values()
        if val_ts.empty:
            return bars, feats, val_ts
        first_ts = val_ts[0]
        pre_bars = self.warmup_bars.loc[self.warmup_bars.index.get_level_values("ts") < first_ts]
        pre_feats = self.warmup_feats.loc[self.warmup_feats.index.get_level_values("ts") < first_ts]
        full_bars = pd.concat([pre_bars, bars]).sort_index()
        full_bars = full_bars[~full_bars.index.duplicated(keep="last")]
        full_feats = pd.concat([pre_feats, feats]).sort_index()
        full_feats = full_feats[~full_feats.index.duplicated(keep="last")]
        return full_bars, full_feats, val_ts

    def target_weights(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Compute causal 60-day sequence weights and slice to ``bars`` timestamps."""
        full_bars, full_feats, val_ts = self._combine_with_warmup(bars, feats)
        w_full = self.base.target_weights(full_bars, full_feats)
        return w_full.loc[w_full.index.isin(val_ts)]

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Emit validated signals sliced to ``bars`` timestamps."""
        full_bars, full_feats, val_ts = self._combine_with_warmup(bars, feats)
        sig = self.base.generate(full_bars, full_feats)
        if sig.empty:
            return sig
        return validate_signals_frame(sig.loc[sig["ts"].isin(val_ts)].reset_index(drop=True))


def persist_seq_triple_barrier_validation_backtest(
    engine: Engine,
    strategy: SeqTripleBarrierStrategy,
    *,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    val_start: date = date(2023, 1, 1),
    val_end: date = date(2024, 12, 31),
    warmup_start: date = date(2022, 8, 1),
    architecture: str = "lstm",
    feature_set_version: int = 1,
    seed: int = 42,
    n_trials: int = 2,
    reports_root: Path | None = None,
    allow_holdout: bool = False,
) -> Any:
    """Persist ``seq_triple_barrier`` validation backtest tagged ``in_sample_tuned=True``.

    Note: ``seq_triple_barrier`` tuned early stopping, architecture, and edge threshold on
    the 2023-2024 validation fold. It is explicitly tagged ``in_sample_tuned=True`` and
    ``exclude_from_combination=True`` and must not be included in portfolio combinations or
    stacker inputs.
    """
    from engine.backtest.runner import run_and_persist_backtest

    warm_ts = pd.Timestamp(warmup_start, tz="UTC")
    val_ts = pd.Timestamp(val_start, tz="UTC")
    end_ts = pd.Timestamp(
        datetime(val_end.year, val_end.month, val_end.day, 23, 59, 59, tzinfo=UTC)
    )

    b_ts = bars.index.get_level_values("ts")
    f_ts = features.index.get_level_values("ts")
    warm_bars = bars.loc[(b_ts >= warm_ts) & (b_ts < val_ts)]
    warm_feats = features.loc[(f_ts >= warm_ts) & (f_ts < val_ts)]
    val_bars = bars.loc[(b_ts >= val_ts) & (b_ts <= end_ts)]
    val_feats = features.loc[(f_ts >= val_ts) & (f_ts <= end_ts)]

    wrapped = SeqTripleBarrierValidationStrategy(
        base=strategy,
        warmup_bars=warm_bars,
        warmup_feats=warm_feats,
    )
    return run_and_persist_backtest(
        engine,
        "seq_triple_barrier",
        strategy=wrapped,
        params={
            "variant": "validation_2023_2024",
            "in_sample_tuned": True,
            "exclude_from_combination": True,
            "validation_only": True,
            "architecture": architecture,
            "seq_len": int(strategy.seq_len),
            "threshold": float(strategy.threshold),
            "train_window": "2016-01-01..2022-12-31",
            "validation_window": f"{val_start.isoformat()}..{val_end.isoformat()}",
        },
        start=val_start,
        end=val_end,
        feature_set_version=feature_set_version,
        seed=seed,
        n_trials=n_trials,
        allow_holdout=allow_holdout,
        reports_root=reports_root,
        bars_override=val_bars,
        feats_override=val_feats,
    )


def persist_seq_triple_barrier_from_mlflow(
    engine: Engine,
    *,
    tracking_uri: str | None = None,
    model_uri: str = "models:/seq_triple_barrier@production",
    val_start: date = date(2023, 1, 1),
    val_end: date = date(2024, 12, 31),
    warmup_start: date = date(2022, 8, 1),
    reports_root: Path | None = None,
    seed: int = 42,
) -> Any:
    """Load registered ONNX ``seq_triple_barrier`` from MLflow and persist 2023-2024 backtest."""
    import mlflow

    from engine.feature_store import load_adjusted_bars, load_stored_features
    from engine.settings import EngineSettings

    cfg = EngineSettings()
    mlflow.set_tracking_uri(tracking_uri or cfg.mlflow_tracking_uri)
    loaded = mlflow.pyfunc.load_model(model_uri)
    py_model = loaded.unwrap_python_model()
    if not isinstance(py_model, SequenceTripleBarrierPyfuncModel) or py_model._predictor is None:
        raise RuntimeError(
            f"MLflow model {model_uri!r} is not a loaded SequenceTripleBarrierPyfuncModel"
        )

    warm_dt = datetime(warmup_start.year, warmup_start.month, warmup_start.day, 0, 0, tzinfo=UTC)
    end_dt = datetime(val_end.year, val_end.month, val_end.day, 23, 59, 59, tzinfo=UTC)
    bars = load_adjusted_bars(engine, start=warm_dt, end=end_dt)
    feats = load_stored_features(
        engine,
        version=int(py_model.feature_set_version),
        start=warm_dt,
        end=end_dt,
        columns=list(py_model.feature_columns),
    )
    strat = SeqTripleBarrierStrategy(
        predictor=py_model._predictor.predict_proba,
        feature_columns=tuple(py_model.feature_columns),
        symbol_to_idx=py_model.symbol_to_idx,
        feat_mean=tuple(py_model.feat_mean),
        feat_std=tuple(py_model.feat_std),
        seq_len=int(py_model.seq_len),
        threshold=float(py_model.threshold),
        etf_symbols=load_etf_symbols(),
    )
    return persist_seq_triple_barrier_validation_backtest(
        engine,
        strat,
        bars=bars,
        features=feats,
        val_start=val_start,
        val_end=val_end,
        warmup_start=warmup_start,
        architecture=str(py_model.architecture),
        feature_set_version=int(py_model.feature_set_version),
        seed=seed,
        n_trials=2,
        reports_root=reports_root,
    )
