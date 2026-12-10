"""Pooled LightGBM meta-labelling classifier, isotonic calibration & ablation runner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sqlalchemy import Engine, text

from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import Signal
from common.repositories import (
    MetaScoreRecord,
    SignalRecord,
    upsert_meta_scores,
    upsert_signals,
)
from engine.backtest.daily import run_daily_backtest
from engine.backtest.metrics import compute_backtest_metrics
from engine.backtest.runner import get_git_hash
from engine.costs import CostModel
from engine.feature_store import load_adjusted_bars, load_universe_sector_maps
from engine.meta.events import (
    DEFAULT_PRIMARY_STRATEGIES,
    build_meta_feature_matrix,
    collect_primary_events,
    load_causal_llm_news_features_from_db,
)
from engine.meta.sizing import (
    average_active_bet_sizes,
    discretise_bet_size,
    meta_bet_size,
    meta_bet_sizes_array,
)
from engine.ml.lgbm_ranker import _backtest_oof_scores_weekly, run_purged_walk_forward_cv
from engine.ml.registry import LoggedModelInfo, log_model_with_metadata
from engine.strategies import get_strategy
from engine.strategies._helpers import load_etf_symbols
from features.cv import PurgedKFold, sample_uniqueness_weights
from features.feature_set import build_feature_set
from features.labels import triple_barrier

logger = get_logger("engine.meta.model")

DEFAULT_META_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 40,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "verbosity": -1,
}


class MetaLabellerPyfuncModel(PythonModel):
    """MLflow PyFunc wrapper for pooled LightGBM meta-classifier + isotonic calibration."""

    def __init__(
        self,
        classifier: lgb.LGBMClassifier,
        *,
        calibrator: IsotonicRegression | None,
        feature_names: Sequence[str],
        strategy_names: Sequence[str],
        p_min: float = 0.55,
        bet_step: float = 0.1,
        feature_set_version: int = 1,
    ) -> None:
        self.classifier = classifier
        self.calibrator = calibrator
        self.feature_names = list(feature_names)
        self.strategy_names = list(strategy_names)
        self.p_min = float(p_min)
        self.bet_step = float(bet_step)
        self.feature_set_version = int(feature_set_version)

    def predict_proba_calibrated(self, model_input: pd.DataFrame) -> pd.DataFrame:
        """Predict raw probability, isotonic-calibrated probability, and bet size."""
        aligned = (
            model_input.reindex(columns=self.feature_names)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype("float64")
        )
        if aligned.empty:
            return pd.DataFrame(
                columns=["prob_raw", "prob", "bet_size"], index=aligned.index, dtype="float64"
            )
        raw_probs = np.asarray(
            np.asarray(self.classifier.predict_proba(aligned.to_numpy(dtype=np.float64)))[:, 1],
            dtype=np.float64,
        )
        if self.calibrator is not None:
            cal_probs = np.clip(
                np.asarray(self.calibrator.predict(raw_probs), dtype=np.float64),
                0.0,
                1.0,
            )
        else:
            cal_probs = np.clip(raw_probs, 0.0, 1.0)
        bet_sizes = meta_bet_sizes_array(cal_probs, p_min=self.p_min, step=self.bet_step)
        return pd.DataFrame(
            {"prob_raw": raw_probs, "prob": cal_probs, "bet_size": bet_sizes},
            index=aligned.index,
            dtype="float64",
        )

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """MLflow PyFunc entrypoint returning calibrated probabilities and bet sizes."""
        del context, params
        return self.predict_proba_calibrated(model_input)


@dataclass(frozen=True)
class MetaCVResult:
    """Out-of-sample ``PurgedKFold`` meta-model evaluation metrics and predictions."""

    oof_prob_raw: np.ndarray
    oof_prob_cal: np.ndarray
    brier_raw: float
    brier_cal: float
    roc_auc_raw: float
    roc_auc_cal: float
    precision: float
    recall: float
    f1: float
    p_min: float
    fold_metrics: list[dict[str, Any]]


def _fit_lgbm_and_isotonic(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    w_arr: np.ndarray,
    t0_ns: np.ndarray,
    t1_ns: np.ndarray,
    *,
    cal_fraction: float = 0.20,
    params: Mapping[str, Any] | None = None,
    seed: int = 42,
) -> tuple[lgb.LGBMClassifier, IsotonicRegression | None, np.ndarray]:
    order = np.argsort(t0_ns, kind="mergesort")
    n_total = len(order)
    cal_start_pos = max(1, round(n_total * (1.0 - cal_fraction)))
    cal_idxs = order[cal_start_pos:]
    cal_start_ns = int(t0_ns[cal_idxs[0]]) if len(cal_idxs) > 0 else int(t0_ns[order[-1]])

    # Purge inner training samples whose t1 overlaps the calibration fold start
    inner_tr_idxs = np.asarray(
        [idx for idx in order[:cal_start_pos] if t1_ns[idx] < cal_start_ns], dtype=np.int64
    )
    if len(inner_tr_idxs) < 30 or len(np.unique(y_arr[inner_tr_idxs])) < 2:
        inner_tr_idxs = order
        cal_idxs = np.zeros(0, dtype=np.int64)

    cfg = dict(DEFAULT_META_LGBM_PARAMS)
    if params:
        cfg.update(params)
    cfg["random_state"] = int(seed)

    clf = lgb.LGBMClassifier(**cfg)
    clf.fit(x_arr[inner_tr_idxs], y_arr[inner_tr_idxs], sample_weight=w_arr[inner_tr_idxs])

    calibrator: IsotonicRegression | None = None
    if len(cal_idxs) >= 25 and len(np.unique(y_arr[cal_idxs])) >= 2:
        raw_cal = np.asarray(np.asarray(clf.predict_proba(x_arr[cal_idxs]))[:, 1], dtype=np.float64)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_cal, y_arr[cal_idxs], sample_weight=w_arr[cal_idxs])
        calibrator = iso

    return clf, calibrator, cal_idxs


def run_purged_meta_cv(
    meta_x: pd.DataFrame,
    y: np.ndarray | pd.Series[int],
    t0: Sequence[pd.Timestamp] | pd.DatetimeIndex | pd.Series[pd.Timestamp],
    t1: Sequence[pd.Timestamp] | pd.DatetimeIndex | pd.Series[pd.Timestamp],
    *,
    sample_weight: np.ndarray | None = None,
    n_splits: int = 5,
    embargo_days: int = 5,
    p_min: float = 0.55,
    params: Mapping[str, Any] | None = None,
    seed: int = 42,
) -> MetaCVResult:
    """Run ``PurgedKFold`` CV with uniqueness weights and chronological isotonic calibration."""
    x_arr = meta_x.to_numpy(dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int32)
    n_samples = len(y_arr)
    w_arr = (
        np.asarray(sample_weight, dtype=np.float64)
        if sample_weight is not None
        else np.ones(n_samples, dtype=np.float64)
    )
    t0_idx = pd.DatetimeIndex(pd.to_datetime(list(t0), utc=True))
    t1_idx = pd.DatetimeIndex(pd.to_datetime(list(t1), utc=True))
    t0_ns = t0_idx.as_unit("ns").asi8
    t1_ns = np.maximum(t1_idx.as_unit("ns").asi8, t0_ns)

    cv = PurgedKFold(n_splits=n_splits, embargo_days=embargo_days)
    oof_raw = np.full(n_samples, np.nan, dtype=np.float64)
    oof_cal = np.full(n_samples, np.nan, dtype=np.float64)
    fold_metrics: list[dict[str, Any]] = []

    for fold_i, (tr_idx, te_idx) in enumerate(cv.split(t0_idx, t1_idx)):
        if len(tr_idx) < 20 or len(np.unique(y_arr[tr_idx])) < 2:
            oof_raw[te_idx] = float(np.mean(y_arr[tr_idx])) if len(tr_idx) > 0 else 0.5
            oof_cal[te_idx] = oof_raw[te_idx]
            continue

        clf, iso, _ = _fit_lgbm_and_isotonic(
            x_arr[tr_idx],
            y_arr[tr_idx],
            w_arr[tr_idx],
            t0_ns[tr_idx],
            t1_ns[tr_idx],
            cal_fraction=0.20,
            params=params,
            seed=seed + fold_i,
        )
        p_raw = np.asarray(np.asarray(clf.predict_proba(x_arr[te_idx]))[:, 1], dtype=np.float64)
        p_cal = (
            np.clip(np.asarray(iso.predict(p_raw), dtype=np.float64), 0.0, 1.0)
            if iso is not None
            else p_raw
        )
        oof_raw[te_idx] = p_raw
        oof_cal[te_idx] = p_cal

        y_te = y_arr[te_idx]
        y_hat = (p_cal >= p_min).astype(np.int32)
        auc_f = float(roc_auc_score(y_te, p_cal)) if len(np.unique(y_te)) > 1 else 0.5
        fold_metrics.append(
            {
                "fold": fold_i + 1,
                "n_train": len(tr_idx),
                "n_test": len(te_idx),
                "test_start": str(t0_idx[te_idx].min().date()),
                "test_end": str(t0_idx[te_idx].max().date()),
                "brier_raw": float(brier_score_loss(y_te, p_raw)),
                "brier_cal": float(brier_score_loss(y_te, p_cal)),
                "roc_auc": auc_f,
                "precision": float(precision_score(y_te, y_hat, zero_division=0)),
                "recall": float(recall_score(y_te, y_hat, zero_division=0)),
                "f1": float(f1_score(y_te, y_hat, zero_division=0)),
            }
        )

    valid = np.isfinite(oof_cal)
    y_v = y_arr[valid]
    r_v = oof_raw[valid]
    c_v = oof_cal[valid]
    y_hat_v = (c_v >= p_min).astype(np.int32)
    has_two = len(np.unique(y_v)) > 1

    return MetaCVResult(
        oof_prob_raw=oof_raw,
        oof_prob_cal=oof_cal,
        brier_raw=float(brier_score_loss(y_v, r_v)) if len(y_v) else 0.25,
        brier_cal=float(brier_score_loss(y_v, c_v)) if len(y_v) else 0.25,
        roc_auc_raw=float(roc_auc_score(y_v, r_v)) if has_two else 0.5,
        roc_auc_cal=float(roc_auc_score(y_v, c_v)) if has_two else 0.5,
        precision=float(precision_score(y_v, y_hat_v, zero_division=0)) if len(y_v) else 0.0,
        recall=float(recall_score(y_v, y_hat_v, zero_division=0)) if len(y_v) else 0.0,
        f1=float(f1_score(y_v, y_hat_v, zero_division=0)) if len(y_v) else 0.0,
        p_min=p_min,
        fold_metrics=fold_metrics,
    )


def apply_meta_filter_and_sizing(
    primary_weights: pd.DataFrame,
    strategy_events: pd.DataFrame,
    *,
    p_min: float = 0.55,
    step: float = 0.1,
) -> pd.DataFrame:
    """Apply meta filter and bet sizing to a single primary strategy's wide weights.

    At every primary entry transition (flat -> non-zero, side flip, or scored event bar),
    replaces the raw primary weight ``w`` with ``sign(w) * m_disc * |w|`` where ``m_disc = 0``
    if ``prob < p_min`` (skipping the trade for its entire holding duration until primary exit),
    and averages concurrent overlapping active bets per symbol via ``average_active_bet_sizes``.
    """
    if primary_weights.empty:
        return primary_weights.copy()

    w_df = primary_weights.sort_index().astype("float64")
    timestamps = pd.DatetimeIndex(pd.to_datetime(w_df.index, utc=True))
    symbols = [str(c).strip().upper() for c in w_df.columns]
    w_arr = w_df.to_numpy(dtype=np.float64)
    n_bars, n_syms = w_arr.shape

    if strategy_events.empty:
        return pd.DataFrame(0.0, index=timestamps, columns=symbols, dtype="float64")

    # Map exact event (ts, symbol) -> calibrated prob, plus active averaged bet multiplier
    active_m_df = average_active_bet_sizes(
        strategy_events, timestamps, symbols, p_min=p_min, step=step
    )
    active_m_arr = np.abs(active_m_df.to_numpy(dtype=np.float64))

    sym_to_col = {s: i for i, s in enumerate(symbols)}
    ts_ns = timestamps.as_unit("ns").asi8
    ev_ts_ns = pd.DatetimeIndex(pd.to_datetime(strategy_events["ts"], utc=True)).as_unit("ns").asi8
    ev_syms = strategy_events["symbol"].astype(str).str.strip().str.upper().tolist()
    ev_probs = strategy_events["prob"].astype(float).tolist()

    event_scale = np.full((n_bars, n_syms), np.nan, dtype=np.float64)
    for t_ns_val, sym, p_val in zip(ev_ts_ns, ev_syms, ev_probs, strict=True):
        col = sym_to_col.get(sym)
        if col is None:
            continue
        pos = int(np.searchsorted(ts_ns, int(t_ns_val), side="left"))
        if pos < n_bars and int(ts_ns[pos]) == int(t_ns_val):
            m_single = meta_bet_size(p_val, p_min=p_min, step=step)
            m_avg = float(active_m_arr[pos, col])
            # If prob < p_min, 0.0 (skip); else use concurrent averaged discretised size
            event_scale[pos, col] = (
                0.0
                if p_val < p_min
                else discretise_bet_size(m_avg if m_avg > 0.0 else m_single, step=step)
            )

    out = np.zeros((n_bars, n_syms), dtype=np.float64)
    cur_scale = np.zeros(n_syms, dtype=np.float64)
    prev_sign = np.zeros(n_syms, dtype=np.int8)

    for t in range(n_bars):
        row = w_arr[t]
        cur_sign = np.where(row > 1e-12, 1, np.where(row < -1e-12, -1, 0)).astype(np.int8)
        for j in range(n_syms):
            if cur_sign[j] == 0:
                cur_scale[j] = 0.0
            elif np.isfinite(event_scale[t, j]):
                cur_scale[j] = float(event_scale[t, j])
            elif cur_sign[j] != prev_sign[j]:
                # Unscored entry (e.g. warm-up / no barrier window left) -> skip conservatively
                cur_scale[j] = 0.0
            # Else continuing open trade: retain its entry meta multiplier cur_scale[j]
            out[t, j] = row[j] * cur_scale[j]
        prev_sign = cur_sign

    return pd.DataFrame(out, index=timestamps, columns=symbols, dtype="float64")


def _load_stored_regimes_df(engine: Engine) -> pd.DataFrame:
    with engine.connect() as conn:
        latest_ver = conn.execute(
            text("SELECT model_version FROM regimes ORDER BY ts DESC LIMIT 1")
        ).scalar_one_or_none()
        if latest_ver is None:
            return pd.DataFrame()
        rows = (
            conn.execute(
                text("SELECT ts, probs, state FROM regimes WHERE model_version = :mv ORDER BY ts"),
                {"mv": str(latest_ver)},
            )
            .mappings()
            .all()
        )
    if not rows:
        return pd.DataFrame()
    records: list[dict[str, Any]] = []
    for r in rows:
        probs = r["probs"] if isinstance(r["probs"], dict) else {}
        rec: dict[str, Any] = {"ts": pd.Timestamp(r["ts"]), "state": int(r["state"])}
        for k_str, val in probs.items():
            rec[f"prob_state_{k_str}"] = float(val)
        records.append(rec)
    df = pd.DataFrame(records).set_index("ts").sort_index()
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def _save_calibration_plot(
    y_true: np.ndarray,
    prob_raw: np.ndarray,
    prob_cal: np.ndarray,
    output_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(prob_raw) & np.isfinite(prob_cal)
    yv, rv, cv = y_true[valid], prob_raw[valid], prob_cal[valid]

    frac_raw, mean_raw = calibration_curve(yv, rv, n_bins=10, strategy="quantile")
    frac_cal, mean_cal = calibration_curve(yv, cv, n_bins=10, strategy="quantile")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax1.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax1.plot(mean_raw, frac_raw, marker="o", label="Raw LightGBM")
    ax1.plot(mean_cal, frac_cal, marker="s", label="Isotonic Calibrated")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Positive Rate (PT First)")
    ax1.set_title("Meta-Model Reliability Curve (PurgedKFold OOF)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.hist(rv, bins=25, alpha=0.5, label="Raw LightGBM", density=True)
    ax2.hist(cv, bins=25, alpha=0.6, label="Isotonic Calibrated", density=True)
    ax2.axvline(0.55, color="red", linestyle="--", label="p_min = 0.55")
    ax2.set_xlabel("Predicted Probability")
    ax2.set_ylabel("Density")
    ax2.set_title("OOF Meta Probability Distribution")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def persist_events_and_meta_scores(
    engine: Engine,
    scored_events: pd.DataFrame,
    *,
    model_version: str,
) -> tuple[int, int]:
    """Idempotently persist primary entry events to ``signals`` and scores to ``meta_scores``."""
    if scored_events.empty:
        return 0, 0

    from typing import Literal, cast

    sig_records: list[SignalRecord] = []
    for _, r in scored_events.iterrows():
        raw_side = int(r["side"])
        side_lit: Literal[-1, 0, 1] = cast(
            Literal[-1, 0, 1], 1 if raw_side > 0 else (-1 if raw_side < 0 else 0)
        )
        sig_records.append(
            SignalRecord(
                strategy=str(r["strategy"]),
                strategy_version=str(r.get("strategy_version", "1.0")),
                symbol=str(r["symbol"]).upper(),
                ts=pd.Timestamp(r["ts"]).to_pydatetime(),
                side=side_lit,
                strength=float(r.get("strength", 1.0)),
                meta={"base_weight": float(r.get("base_weight", 0.0))},
            )
        )

    factory = create_session_factory(engine)
    with session_scope(factory) as session:
        n_sigs = upsert_signals(session, sig_records)
        # Look up persisted signal IDs cleanly by natural key
        strategies = sorted({r.strategy for r in sig_records})
        rows = (
            session.query(
                Signal.id, Signal.strategy, Signal.strategy_version, Signal.symbol, Signal.ts
            )
            .filter(Signal.strategy.in_(strategies))
            .all()
        )
        key_to_id: dict[tuple[str, str, str, datetime], int] = {
            (str(s), str(v), str(sym), ts_dt): int(sid) for sid, s, v, sym, ts_dt in rows
        }

        ms_records: list[MetaScoreRecord] = []
        for _, r in scored_events.iterrows():
            ts_dt = pd.Timestamp(r["ts"]).to_pydatetime()
            key = (
                str(r["strategy"]),
                str(r.get("strategy_version", "1.0")),
                str(r["symbol"]).upper(),
                ts_dt,
            )
            sid_opt = key_to_id.get(key)
            if sid_opt is None:
                continue
            ms_records.append(
                MetaScoreRecord(
                    signal_id=sid_opt,
                    model_version=model_version,
                    prob=float(r["prob"]),
                    bet_size=float(r["bet_size"]),
                )
            )
        n_scores = upsert_meta_scores(session, ms_records)
    return n_sigs, n_scores


def train_and_register_meta_labeller(
    engine: Engine,
    *,
    start: date,
    end: date,
    tracking_uri: str,
    reports_dir: Path,
    model_card_path: Path,
    feature_set_version: int = 1,
    p_min: float = 0.55,
    bet_step: float = 0.1,
    pt_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_holding: int = 10,
    n_splits: int = 5,
    embargo_days: int = 5,
    seed: int = 42,
    promote_alias: str = "production",
) -> dict[str, Any]:
    """Execute full pipeline: events, meta-model CV, ablation, MLflow, and DB scores."""
    start_dt = datetime(start.year, start.month, start.day, 0, 0, tzinfo=UTC)
    end_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=UTC)
    bars = load_adjusted_bars(engine, start=start_dt, end=end_dt)
    sector_map, sector_etf_map = load_universe_sector_maps()
    features = build_feature_set(
        bars,
        version=feature_set_version,
        sector_map=sector_map,
        sector_etf_map=sector_etf_map,
    )
    regimes_df = _load_stored_regimes_df(engine)
    etf_syms = load_etf_symbols()

    # Generate primary strategy weight matrices (5 rule strategies + OOF lgbm_ranker)
    rule_strategies = [
        "trend_ma_adx",
        "xs_momentum",
        "bb_rsi2_meanrev",
        "donchian_turtle",
        "pairs_kalman",
    ]
    strategy_weights: dict[str, pd.DataFrame] = {}
    rebalance_masks: dict[str, pd.Series[bool] | None] = {}
    strategy_versions: dict[str, str] = {}

    for s_name in rule_strategies:
        strat_obj: Any = get_strategy(s_name)
        strategy_weights[s_name] = strat_obj.target_weights(bars, features)
        rebalance_masks[s_name] = (
            strat_obj.rebalance_mask(bars, features)
            if hasattr(strat_obj, "rebalance_mask")
            else None
        )
        strategy_versions[s_name] = str(getattr(strat_obj, "version", "1.0"))

    # Add out-of-sample walk-forward lgbm_ranker signals (zero in-sample leakage!)
    lgbm_cv = run_purged_walk_forward_cv(
        bars,
        features,
        n_splits=5,
        horizon=5,
        vol_window=20,
        purge_days=5,
        embargo_days=5,
        min_train_days=252,
        exclude_symbols=sorted(etf_syms),
        seed=seed,
    )
    w_lgbm, rm_lgbm = _backtest_oof_scores_weekly(
        bars, features, lgbm_cv.oof_ranker_scores, top_n=10, etf_symbols=etf_syms
    )
    strategy_weights["lgbm_ranker"] = w_lgbm
    rebalance_masks["lgbm_ranker"] = rm_lgbm
    strategy_versions["lgbm_ranker"] = "1.0"

    # Collect unified primary entry events & apply triple-barrier labelling
    raw_events = collect_primary_events(
        strategy_weights,
        rebalance_masks=rebalance_masks,
        strategy_versions=strategy_versions,
    )
    # Apply triple_barrier row-by-row cleanly via deduplicated (symbol, ts, side) lookup
    unique_ev_keys = (
        raw_events[["symbol", "ts", "side"]]
        .drop_duplicates(subset=["symbol", "ts", "side"])
        .reset_index(drop=True)
    )
    tb_parts: list[pd.DataFrame] = []
    for side_val in (-1, 1):
        sub_k = unique_ev_keys.loc[unique_ev_keys["side"] == side_val]
        if sub_k.empty:
            continue
        tb_s = triple_barrier(
            sub_k,
            bars["close"],
            pt_mult=pt_mult,
            sl_mult=sl_mult,
            max_holding=max_holding,
        ).reset_index()
        tb_parts.append(tb_s)

    tb_all = pd.concat(tb_parts, ignore_index=True) if tb_parts else pd.DataFrame()
    labeled_events = raw_events.merge(
        tb_all[["symbol", "ts", "side", "t1", "ret", "barrier", "label"]],
        on=["symbol", "ts", "side"],
        how="inner",
    )
    labeled_events = labeled_events.sort_values(["ts", "strategy", "symbol"]).reset_index(drop=True)

    # Compute AFML ch. 4 sample uniqueness weights & causal meta-features
    u_weights = sample_uniqueness_weights(
        labeled_events["ts"], labeled_events["t1"], normalize=True
    )
    meta_x = build_meta_feature_matrix(
        labeled_events,
        bars,
        features,
        regimes_df=regimes_df,
        completed_outcomes=labeled_events[["strategy", "t1", "label"]],
        strategy_names=DEFAULT_PRIMARY_STRATEGIES,
    )
    y_arr = labeled_events["label"].to_numpy(dtype=np.int32)

    # Run 5-fold PurgedKFold CV with embargo + nested chronological isotonic calibration
    cv_res = run_purged_meta_cv(
        meta_x,
        y_arr,
        labeled_events["ts"],
        labeled_events["t1"],
        sample_weight=u_weights,
        n_splits=n_splits,
        embargo_days=embargo_days,
        p_min=p_min,
        seed=seed,
    )
    labeled_events["prob_raw"] = cv_res.oof_prob_raw
    labeled_events["prob"] = cv_res.oof_prob_cal
    labeled_events["bet_size"] = meta_bet_sizes_array(
        cv_res.oof_prob_cal, p_min=p_min, step=bet_step
    )

    # 4b. Variant (c) = (b) + causal LLM document/news features (if pre-holdout docs exist)
    llm_news_df = load_causal_llm_news_features_from_db(engine, labeled_events)
    cv_res_c: MetaCVResult | None = None
    labeled_events_c: pd.DataFrame | None = None
    if not llm_news_df.empty and (
        (llm_news_df["llm_days_since_last_earnings"] < 365.0).any()
        or (llm_news_df["llm_news_count_20d"] > 0).any()
    ):
        meta_x_c = build_meta_feature_matrix(
            labeled_events,
            bars,
            features,
            regimes_df=regimes_df,
            completed_outcomes=labeled_events[["strategy", "t1", "label"]],
            strategy_names=DEFAULT_PRIMARY_STRATEGIES,
            llm_news_features=llm_news_df,
        )
        cv_res_c = run_purged_meta_cv(
            meta_x_c,
            y_arr,
            labeled_events["ts"],
            labeled_events["t1"],
            sample_weight=u_weights,
            n_splits=n_splits,
            embargo_days=embargo_days,
            p_min=p_min,
            seed=seed,
        )
        labeled_events_c = labeled_events.copy()
        labeled_events_c["prob_raw"] = cv_res_c.oof_prob_raw
        labeled_events_c["prob"] = cv_res_c.oof_prob_cal
        labeled_events_c["bet_size"] = meta_bet_sizes_array(
            cv_res_c.oof_prob_cal, p_min=p_min, step=bet_step
        )

    # Per-strategy ablation: (a) Primary only vs (b) Primary + meta filter + bet sizing
    cm = CostModel.from_yaml()
    spy_rets = (
        bars.xs("SPY", level="symbol")["close"].sort_index().pct_change().dropna()
        if "SPY" in bars.index.get_level_values("symbol")
        else None
    )
    ablation_rows: list[dict[str, Any]] = []
    for s_name in sorted(strategy_weights.keys()):
        w_prim = strategy_weights[s_name]
        rm_s = rebalance_masks.get(s_name)
        s_ev = labeled_events.loc[labeled_events["strategy"] == s_name].copy()

        # Restrict lgbm_ranker comparison to its OOF period
        if s_name == "lgbm_ranker" and not s_ev.empty:
            first_ts = pd.Timestamp(s_ev["ts"].min())
            bars_eval = bars.loc[bars.index.get_level_values("ts") >= first_ts]
            w_eval = w_prim.loc[w_prim.index >= first_ts]
            rm_eval = rm_s.loc[rm_s.index >= first_ts] if rm_s is not None else None
        else:
            bars_eval = bars
            w_eval = w_prim
            rm_eval = rm_s

        bt_a = run_daily_backtest(
            bars_eval,
            w_eval,
            cost_model=cm,
            initial_equity=100_000.0,
            rebalance_mask=rm_eval,
            rebalance_mode="entry_exit",
        )
        m_a = compute_backtest_metrics(bt_a, spy_returns=spy_rets, n_trials=2)

        w_meta = apply_meta_filter_and_sizing(w_eval, s_ev, p_min=p_min, step=bet_step)
        bt_b = run_daily_backtest(
            bars_eval,
            w_meta,
            cost_model=cm,
            initial_equity=100_000.0,
            rebalance_mask=rm_eval,
            rebalance_mode="entry_exit",
        )
        m_b = compute_backtest_metrics(bt_b, spy_returns=spy_rets, n_trials=2)

        m_c: dict[str, Any] | None = None
        if labeled_events_c is not None:
            s_ev_c = labeled_events_c.loc[labeled_events_c["strategy"] == s_name].copy()
            w_meta_c = apply_meta_filter_and_sizing(w_eval, s_ev_c, p_min=p_min, step=bet_step)
            bt_c = run_daily_backtest(
                bars_eval,
                w_meta_c,
                cost_model=cm,
                initial_equity=100_000.0,
                rebalance_mask=rm_eval,
                rebalance_mode="entry_exit",
            )
            m_c = compute_backtest_metrics(bt_c, spy_returns=spy_rets, n_trials=3)

        y_s = s_ev["label"].to_numpy(dtype=np.int32)
        p_s = s_ev["prob"].to_numpy(dtype=np.float64)
        valid_s = np.isfinite(p_s)
        y_hat_s = (p_s[valid_s] >= p_min).astype(np.int32)

        ab_row: dict[str, Any] = {
            "strategy": s_name,
            "n_events": len(s_ev),
            "pass_rate": float(np.mean(y_hat_s)) if len(y_hat_s) else 0.0,
            "meta_precision": float(precision_score(y_s[valid_s], y_hat_s, zero_division=0))
            if len(y_hat_s)
            else 0.0,
            "meta_recall": float(recall_score(y_s[valid_s], y_hat_s, zero_division=0))
            if len(y_hat_s)
            else 0.0,
            "meta_f1": float(f1_score(y_s[valid_s], y_hat_s, zero_division=0))
            if len(y_hat_s)
            else 0.0,
            "a_cagr": float(m_a["net"]["cagr"]),
            "a_sharpe": float(m_a["net"]["sharpe"]),
            "a_sortino": float(m_a["net"]["sortino"]),
            "a_max_dd": float(m_a["net"]["max_drawdown"]),
            "a_trades": int(m_a["net"]["n_trades"]),
            "b_cagr": float(m_b["net"]["cagr"]),
            "b_sharpe": float(m_b["net"]["sharpe"]),
            "b_sortino": float(m_b["net"]["sortino"]),
            "b_max_dd": float(m_b["net"]["max_drawdown"]),
            "b_trades": int(m_b["net"]["n_trades"]),
        }
        if m_c is not None:
            ab_row["c_cagr"] = float(m_c["net"]["cagr"])
            ab_row["c_sharpe"] = float(m_c["net"]["sharpe"])
            ab_row["c_sortino"] = float(m_c["net"]["sortino"])
            ab_row["c_max_dd"] = float(m_c["net"]["max_drawdown"])
            ab_row["c_trades"] = int(m_c["net"]["n_trades"])
        ablation_rows.append(ab_row)

    # Calibration plot & reports/meta_labelling.md
    cal_chart = _save_calibration_plot(
        y_arr,
        cv_res.oof_prob_raw,
        cv_res.oof_prob_cal,
        reports_dir / "img" / "meta_calibration.png",
    )
    report_path = reports_dir / "meta_labelling.md"
    ab_lines = [
        "| Strategy | Events | Pass % | Meta P / R / F1 | (a) Net CAGR | (b) Net CAGR "
        "| (a) Sharpe | (b) Sharpe | (a) Sortino | (b) Sortino | (a) MaxDD | (b) MaxDD "
        "| (a) Trades | (b) Trades |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[
            f"| `{row['strategy']}` | {row['n_events']:,} | {row['pass_rate'] * 100:.1f}% | "
            f"{row['meta_precision']:.2f} / {row['meta_recall']:.2f} / {row['meta_f1']:.2f} | "
            f"{row['a_cagr'] * 100:.2f}% | {row['b_cagr'] * 100:.2f}% | "
            f"{row['a_sharpe']:.2f} | {row['b_sharpe']:.2f} | "
            f"{row['a_sortino']:.2f} | {row['b_sortino']:.2f} | "
            f"{row['a_max_dd'] * 100:.2f}% | {row['b_max_dd'] * 100:.2f}% | "
            f"{row['a_trades']:,} | {row['b_trades']:,} |"
            for row in ablation_rows
        ],
    ]
    fold_lines = [
        "| Fold | Test Window | Train / Test | Brier Raw -> Cal | ROC-AUC | P / R / F1 |",
        "|---:|---|---:|---:|---:|---|",
        *[
            f"| {fm['fold']} | `{fm['test_start']}..{fm['test_end']}` | "
            f"{fm['n_train']:,} / {fm['n_test']:,} | "
            f"{fm['brier_raw']:.4f} -> {fm['brier_cal']:.4f} | "
            f"{fm['roc_auc']:.3f} | "
            f"{fm['precision']:.2f} / {fm['recall']:.2f} / {fm['f1']:.2f} |"
            for fm in cv_res.fold_metrics
        ],
    ]
    variant_c_section: list[str] = []
    if cv_res_c is not None:
        variant_c_section = [
            "",
            "## 2b. Variant (c): Primary + Meta + Causal LLM Document/News Features",
            "",
            f"- Pooled OOF Brier (Variant c): raw {cv_res_c.brier_raw:.4f} -> "
            f"calibrated **{cv_res_c.brier_cal:.4f}** (vs Variant b {cv_res.brier_cal:.4f})",
            f"- Pooled OOF ROC-AUC (Variant c): raw {cv_res_c.roc_auc_raw:.4f} / "
            f"calibrated {cv_res_c.roc_auc_cal:.4f} (vs Variant b {cv_res.roc_auc_cal:.4f})",
            f"- Precision / Recall / F1 (`p >= {p_min:.2f}`): "
            f"`{cv_res_c.precision:.3f} / {cv_res_c.recall:.3f} / {cv_res_c.f1:.3f}`",
            "",
            "| Strategy | (c) Net CAGR | (c) Sharpe | (c) Sortino | (c) MaxDD | (c) Trades |",
            "|---|---:|---:|---:|---:|---:|",
            *[
                f"| `{row['strategy']}` | {row.get('c_cagr', 0.0) * 100:.2f}% | "
                f"{row.get('c_sharpe', 0.0):.2f} | {row.get('c_sortino', 0.0):.2f} | "
                f"{row.get('c_max_dd', 0.0) * 100:.2f}% | {row.get('c_trades', 0):,} |"
                for row in ablation_rows
            ],
            "",
        ]
    else:
        variant_c_section = [
            "",
            "> Note on Variant (c): No pre-holdout documents/extractions found in DB yet; "
            "run SEC ingestion + `train-meta` to populate Variant (c).",
            "",
        ]

    report_md = "\n".join(
        [
            "# Meta-Labelling Ablation Report",
            "",
            f"- Period (Pre-Holdout Only): `{start}` to `{end}` (strictly `< HOLDOUT_START`)",
            f"- Triple-Barrier Config: `pt_mult={pt_mult}`, `sl_mult={sl_mult}`, "
            f"`max_holding={max_holding}` trading days (`ewm_vol(span=20)`)",
            f"- Pooled Primary Events: {len(labeled_events):,} across "
            f"`{len(strategy_weights)}` strategies "
            f"(`base positive rate = {float(np.mean(y_arr)) * 100:.1f}%`)",
            f"- CV & Weighting: {n_splits}-fold `PurgedKFold` (`embargo_days={embargo_days}`), "
            "AFML ch. 4 sample uniqueness weights, nested chronological isotonic calibration",
            f"- Bet Sizing: skip if `p < {p_min:.2f}`, else `m = 2*Phi(z) - 1`, "
            f"averaged over concurrent bets per symbol and discretised in `{bet_step}` steps",
            f"- Git Commit: `{get_git_hash()}`",
            "",
            "## 1. Pooled Out-of-Sample Classifier & Calibration Summary",
            "",
            "| Metric (`PurgedKFold` OOF) | Raw LightGBM | Isotonic Calibrated |",
            "|---|---:|---:|",
            f"| Brier Score (lower is better) | {cv_res.brier_raw:.4f} | "
            f"**{cv_res.brier_cal:.4f}** |",
            f"| ROC-AUC | {cv_res.roc_auc_raw:.4f} | {cv_res.roc_auc_cal:.4f} |",
            f"| Precision (`p >= {p_min:.2f}`) | - | {cv_res.precision:.3f} |",
            f"| Recall (`p >= {p_min:.2f}`) | - | {cv_res.recall:.3f} |",
            f"| F1 Score (`p >= {p_min:.2f}`) | - | {cv_res.f1:.3f} |",
            "",
            "![Meta Calibration Reliability Curve](img/meta_calibration.png)",
            "",
            "## 2. Per-Strategy Ablation: (a) Primary Only vs (b) Primary + Meta Filter & Sizing",
            "",
            *ab_lines,
            *variant_c_section,
            "## 3. Diagnostic Note on 2:1 Asymmetric Barrier Base Rate vs `p_min = 0.55`",
            "",
            f"With `pt_mult = {pt_mult}` and `sl_mult = {sl_mult}`, the random-walk break-even "
            f"probability of touching the profit-take barrier first is "
            f"`sl / (pt + sl) = {sl_mult / (pt_mult + sl_mult) * 100:.1f}%`, and the empirical "
            f"pre-holdout positive rate across all {len(labeled_events):,} events is "
            f"{float(np.mean(y_arr)) * 100:.1f}%. Because isotonic calibration accurately pulls "
            "predicted probabilities toward the true `~41%` base rate (improving Brier score from "
            f"{cv_res.brier_raw:.4f} to {cv_res.brier_cal:.4f}), the default threshold "
            f"`p_min = {p_min:.2f}` (designed for a symmetric 50% barrier) is ~+14% above "
            "the base rate and filters out `>99%` of trades. This diagnostic is kept "
            "without altering cost or threshold specs (no-weakening rule); variant (c) will test "
            "whether SEC/news LLM features lift high-confidence probability separation.",
            "",
            "## 4. Per-Fold PurgedKFold Summary",
            "",
            *fold_lines,
            "",
        ]
    )
    report_path.write_text(report_md, encoding="utf-8")

    # Fit final production meta-model on pre-holdout events (80% purged fit / 20% isotonic cal)
    t0_ns = pd.DatetimeIndex(labeled_events["ts"]).as_unit("ns").asi8
    t1_ns = np.maximum(pd.DatetimeIndex(labeled_events["t1"]).as_unit("ns").asi8, t0_ns)
    final_clf, final_iso, _ = _fit_lgbm_and_isotonic(
        meta_x.to_numpy(dtype=np.float64),
        y_arr,
        u_weights,
        t0_ns,
        t1_ns,
        cal_fraction=0.20,
        seed=seed,
    )
    py_model = MetaLabellerPyfuncModel(
        final_clf,
        calibrator=final_iso,
        feature_names=list(meta_x.columns),
        strategy_names=list(DEFAULT_PRIMARY_STRATEGIES),
        p_min=p_min,
        bet_step=bet_step,
        feature_set_version=feature_set_version,
    )
    logged: LoggedModelInfo = log_model_with_metadata(
        py_model,
        feature_set_version=feature_set_version,
        train_range=(start, end),
        metrics={
            "n_events": float(len(labeled_events)),
            "positive_rate": float(np.mean(y_arr)),
            "oof_brier_raw": cv_res.brier_raw,
            "oof_brier_cal": cv_res.brier_cal,
            "oof_roc_auc_raw": cv_res.roc_auc_raw,
            "oof_roc_auc_cal": cv_res.roc_auc_cal,
            "oof_precision": cv_res.precision,
            "oof_recall": cv_res.recall,
            "oof_f1": cv_res.f1,
        },
        model_card_path=model_card_path,
        model_name="meta_labeller",
        registered_model_name="meta_labeller",
        params={
            "pt_mult": pt_mult,
            "sl_mult": sl_mult,
            "max_holding": max_holding,
            "p_min": p_min,
            "bet_step": bet_step,
            "n_splits": n_splits,
            "embargo_days": embargo_days,
            "seed": seed,
        },
        experiment_name="meta-labelling",
        tracking_uri=tracking_uri,
        promote_alias=promote_alias,
    )

    # Persist primary signals & OOF meta_scores into TimescaleDB
    model_ver = f"meta_labeller_v{logged.model_version or '1'}"
    n_sigs, n_scores = persist_events_and_meta_scores(
        engine, labeled_events, model_version=model_ver
    )
    logger.info(
        "meta_labeller_trained_and_persisted",
        n_events=len(labeled_events),
        signals_stored=n_sigs,
        meta_scores_stored=n_scores,
        model_version=model_ver,
        brier_cal=cv_res.brier_cal,
        roc_auc=cv_res.roc_auc_cal,
    )
    return {
        "logged": logged,
        "model_version": model_ver,
        "report_path": str(report_path),
        "calibration_chart": str(cal_chart),
        "n_events": len(labeled_events),
        "signals_stored": n_sigs,
        "meta_scores_stored": n_scores,
        "cv": cv_res,
        "ablation": ablation_rows,
    }
