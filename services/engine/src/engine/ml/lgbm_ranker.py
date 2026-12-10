"""``lgbm_ranker``: LightGBM cross-sectional ranker training, CV, and inference strategy.

Target: cross-sectional rank of forward 5-day return divided by trailing 20-day volatility.
Features: full ``build_feature_set`` rank-normalised cross-sectionally per timestamp (strictly
point-in-time).
Strategy: weekly XNYS week-end rebalance; long top-10 stocks by score with inverse-vol weights.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel
from scipy.stats import spearmanr
from sqlalchemy import Engine, select

from common.calendar import trading_days
from common.db import create_session_factory, session_scope
from common.models import Signal
from common.repositories import SignalRecord, upsert_signals
from common.time_utils import ensure_utc, to_ny
from engine.strategies._helpers import (
    extract_feature_wide,
    load_etf_symbols,
    normalize_bars_multiindex,
    pivot_bars_ohlc,
    wide_to_signals,
)
from engine.strategies.base import validate_signals_frame
from features.indicators import realised_volatility
from features.labels import forward_vol_adjusted_return_rank, purged_walk_forward_splits

LGBM_OOF_SIGNAL_STRATEGY: str = "lgbm_ranker_oof"
LGBM_OOF_SIGNAL_VERSION: str = "1.0"
DEFAULT_LGBM_OOF_PARQUET_PATH: Path = Path("data/ml/lgbm_oof_scores.parquet")

DEFAULT_LGBM_RANKER_PARAMS: dict[str, Any] = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [5, 10],
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 30,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "verbosity": -1,
}

DEFAULT_LGBM_REGRESSION_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 30,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "verbosity": -1,
}


def is_week_end_trading_day(ts: pd.Timestamp | Any) -> bool:
    """Return True iff ``ts`` is the final XNYS trading day of its ISO calendar week.

    Calendar-based (never peeks at future market bars -> no look-ahead).
    """
    ny_d = to_ny(pd.Timestamp(ts).to_pydatetime()).date()
    week_days = trading_days(ny_d, date.fromordinal(ny_d.toordinal() + 6))
    iso_year, iso_week, _ = ny_d.isocalendar()
    same_week = [d for d in week_days if d.isocalendar()[:2] == (iso_year, iso_week)]
    return bool(same_week) and ny_d == same_week[-1]


def rank_normalise_features_daily(
    features: pd.DataFrame,
    *,
    feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Cross-sectionally rank-normalise every feature column within each timestamp ``ts``.

    Point-in-time: values at timestamp ``t`` depend only on the cross-section at ``t``.
    Missing values are imputed to the neutral cross-sectional median ``0.5`` after ranking.
    """
    if not isinstance(features.index, pd.MultiIndex) or list(features.index.names) != [
        "symbol",
        "ts",
    ]:
        raise ValueError("features must have MultiIndex(names=['symbol', 'ts'])")

    cols = list(feature_columns) if feature_columns is not None else list(features.columns)
    sub = features.reindex(columns=cols).astype("float64")
    ranked = sub.groupby(level="ts", sort=False).rank(pct=True, method="average")
    return ranked.fillna(0.5).astype("float64")


def discretise_ranks_to_relevance(
    rank_target: pd.Series[float],
    *,
    n_bins: int = 10,
) -> pd.Series[int]:
    """Map continuous ranks in ``(0, 1]`` to integer relevance grades ``0 .. n_bins - 1``."""
    clipped = rank_target.clip(lower=0.0, upper=1.0).to_numpy(dtype=np.float64)
    bins = np.floor(clipped * float(n_bins)).astype(np.int32)
    bins = np.clip(bins, 0, n_bins - 1)
    return pd.Series(bins, index=rank_target.index, dtype="int32", name="relevance")


def fit_lgbm_ranker(
    x_train: pd.DataFrame,
    y_relevance: pd.Series[int],
    *,
    params: Mapping[str, Any] | None = None,
    seed: int = 42,
) -> lgb.LGBMRanker:
    """Fit a LightGBM ``lambdarank`` model with one query group per UTC timestamp ``ts``."""
    aligned = x_train.copy()
    aligned["_y_rel"] = y_relevance.reindex(aligned.index)
    aligned = aligned.dropna(subset=["_y_rel"])
    # Sort by (ts, symbol) so each date forms one contiguous query group
    aligned = aligned.sort_index(level=["ts", "symbol"])

    ts_level = aligned.index.get_level_values("ts")
    group_sizes = ts_level.value_counts(sort=False).reindex(ts_level.unique()).to_numpy(dtype=int)

    feature_cols = [c for c in aligned.columns if c != "_y_rel"]
    x_arr = aligned[feature_cols].to_numpy(dtype=np.float64)
    y_arr = aligned["_y_rel"].to_numpy(dtype=np.int32)

    cfg = dict(DEFAULT_LGBM_RANKER_PARAMS)
    if params:
        cfg.update(params)
    cfg["random_state"] = int(seed)

    model = lgb.LGBMRanker(**cfg)
    model.fit(x_arr, y_arr, group=group_sizes)
    return model


def fit_lgbm_regression_baseline(
    x_train: pd.DataFrame,
    y_target: pd.Series[float],
    *,
    params: Mapping[str, Any] | None = None,
    seed: int = 42,
) -> lgb.LGBMRegressor:
    """Fit the LightGBM regression baseline on continuous forward vol-adjusted ranks."""
    aligned = x_train.copy()
    aligned["_y"] = y_target.reindex(aligned.index)
    aligned = aligned.dropna(subset=["_y"])

    feature_cols = [c for c in aligned.columns if c != "_y"]
    x_arr = aligned[feature_cols].to_numpy(dtype=np.float64)
    y_arr = aligned["_y"].to_numpy(dtype=np.float64)

    cfg = dict(DEFAULT_LGBM_REGRESSION_PARAMS)
    if params:
        cfg.update(params)
    cfg["random_state"] = int(seed)

    model = lgb.LGBMRegressor(**cfg)
    model.fit(x_arr, y_arr)
    return model


def compute_daily_ic_metrics(
    scores: pd.Series[float],
    targets: pd.Series[float],
    *,
    min_cross_section: int = 5,
) -> dict[str, float]:
    """Compute mean daily Spearman rank IC, IC std, IR, and t-statistic across dates."""
    df = pd.DataFrame({"score": scores, "target": targets}).dropna()
    if df.empty:
        return {
            "mean_ic": 0.0,
            "std_ic": 0.0,
            "ic_ir": 0.0,
            "ic_tstat": 0.0,
            "pos_ic_frac": 0.0,
            "n_days": 0.0,
        }

    daily_ics: list[float] = []
    for _ts, grp in df.groupby(level="ts", sort=True):
        if len(grp) < min_cross_section:
            continue
        s_arr = grp["score"].to_numpy(dtype=np.float64)
        t_arr = grp["target"].to_numpy(dtype=np.float64)
        if np.std(s_arr) <= 1e-12 or np.std(t_arr) <= 1e-12:
            continue
        corr, _pval = spearmanr(s_arr, t_arr)
        if np.isfinite(corr):
            daily_ics.append(float(corr))

    if not daily_ics:
        return {
            "mean_ic": 0.0,
            "std_ic": 0.0,
            "ic_ir": 0.0,
            "ic_tstat": 0.0,
            "pos_ic_frac": 0.0,
            "n_days": 0.0,
        }

    arr = np.asarray(daily_ics, dtype=np.float64)
    mean_ic = float(np.mean(arr))
    std_ic = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ic_ir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
    ic_tstat = mean_ic / (std_ic / math.sqrt(len(arr))) if std_ic > 1e-12 else 0.0
    pos_frac = float(np.mean(arr > 0.0))
    return {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "ic_ir": ic_ir,
        "ic_tstat": ic_tstat,
        "pos_ic_frac": pos_frac,
        "n_days": float(len(arr)),
    }


def compute_decile_spread(
    scores: pd.Series[float],
    forward_returns: pd.Series[float],
    *,
    n_quantiles: int = 10,
) -> pd.DataFrame:
    """Compute average forward return per cross-sectional score decile (1 = bottom, 10 = top)."""
    df = pd.DataFrame({"score": scores, "fwd_ret": forward_returns}).dropna()
    if df.empty:
        return pd.DataFrame(columns=["decile", "mean_fwd_ret", "count"])

    buckets: list[pd.DataFrame] = []
    for _ts, grp in df.groupby(level="ts", sort=True):
        if len(grp) < n_quantiles:
            continue
        ranks = grp["score"].rank(method="first", pct=True)
        dec = np.ceil(ranks.to_numpy(dtype=np.float64) * n_quantiles).astype(int)
        dec = np.clip(dec, 1, n_quantiles)
        buckets.append(pd.DataFrame({"decile": dec, "fwd_ret": grp["fwd_ret"].to_numpy()}))

    if not buckets:
        return pd.DataFrame(columns=["decile", "mean_fwd_ret", "count"])

    merged = pd.concat(buckets, ignore_index=True)
    summary = merged.groupby("decile", as_index=False).agg(
        mean_fwd_ret=("fwd_ret", "mean"),
        count=("fwd_ret", "count"),
    )
    return summary.sort_values("decile").reset_index(drop=True)


@dataclass(frozen=True)
class WalkForwardRankerResult:
    """Out-of-sample walk-forward CV results for ``lambdarank`` vs regression baseline."""

    oof_ranker_scores: pd.Series[float]
    oof_regression_scores: pd.Series[float]
    ranker_ic: dict[str, float]
    regression_ic: dict[str, float]
    fold_metrics: list[dict[str, Any]]
    feature_names: list[str]
    oof_folds: pd.Series[int] = field(
        default_factory=lambda: pd.Series(
            dtype="int32",
            index=pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"]),
            name="fold",
        )
    )


def run_purged_walk_forward_cv(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    *,
    n_splits: int = 5,
    horizon: int = 5,
    vol_window: int = 20,
    purge_days: int = 5,
    embargo_days: int = 5,
    min_train_days: int = 252,
    ranker_params: Mapping[str, Any] | None = None,
    regression_params: Mapping[str, Any] | None = None,
    exclude_symbols: Sequence[str] | None = None,
    membership_mask: pd.Series[bool] | None = None,
    seed: int = 42,
) -> WalkForwardRankerResult:
    """Run purged & embargoed expanding walk-forward CV for ``lambdarank`` and regression.

    When ``membership_mask`` is provided, BOTH feature cross-sectional rank normalisation AND
    the forward vol-adjusted return rank target are restricted to active universe
    members at each timestamp ``t`` (zero survivorship / non-member contamination).
    """
    feat_in = features
    if membership_mask is not None:
        aligned_mask = membership_mask.reindex(feat_in.index, fill_value=False).astype(bool)
        feat_in = feat_in.loc[aligned_mask]

    x_ranked = rank_normalise_features_daily(feat_in)
    y_rank = forward_vol_adjusted_return_rank(
        bars, horizon=horizon, vol_window=vol_window, membership_mask=membership_mask
    )
    y_rel = discretise_ranks_to_relevance(y_rank.dropna(), n_bins=10)

    if exclude_symbols:
        excl = {s.upper() for s in exclude_symbols}
        keep_mask = ~x_ranked.index.get_level_values("symbol").isin(excl)
        x_ranked = x_ranked.loc[keep_mask]
        y_rank = y_rank.loc[
            y_rank.index.get_level_values("symbol").isin(
                set(x_ranked.index.get_level_values("symbol"))
            )
        ]

    common_idx = x_ranked.index.intersection(y_rank.dropna().index)
    x_all = x_ranked.loc[common_idx]
    y_rank_all = y_rank.loc[common_idx]
    y_rel_all = y_rel.reindex(common_idx).astype("int32")

    unique_dates = pd.DatetimeIndex(sorted(common_idx.get_level_values("ts").unique()))
    splits = purged_walk_forward_splits(
        unique_dates,
        n_splits=n_splits,
        purge_days=purge_days,
        embargo_days=embargo_days,
        min_train_days=min_train_days,
    )

    oof_ranker_parts: list[pd.Series[float]] = []
    oof_reg_parts: list[pd.Series[float]] = []
    oof_fold_parts: list[pd.Series[int]] = []
    fold_metrics: list[dict[str, Any]] = []
    feature_names = list(x_all.columns)

    for fold_idx, (train_dates, test_dates) in enumerate(splits):
        ts_idx = x_all.index.get_level_values("ts")
        tr_mask = ts_idx.isin(train_dates)
        te_mask = ts_idx.isin(test_dates)

        x_tr, x_te = x_all.loc[tr_mask], x_all.loc[te_mask]
        y_rel_tr = y_rel_all.loc[tr_mask]
        y_rank_tr = y_rank_all.loc[tr_mask]
        y_rank_te = y_rank_all.loc[te_mask]

        m_ranker = fit_lgbm_ranker(x_tr, y_rel_tr, params=ranker_params, seed=seed + fold_idx)
        m_reg = fit_lgbm_regression_baseline(
            x_tr, y_rank_tr, params=regression_params, seed=seed + fold_idx
        )

        p_ranker = pd.Series(
            np.asarray(m_ranker.predict(x_te.to_numpy(dtype=np.float64)), dtype=np.float64),
            index=x_te.index,
            dtype="float64",
            name="score_lambdarank",
        )
        p_reg = pd.Series(
            np.asarray(m_reg.predict(x_te.to_numpy(dtype=np.float64)), dtype=np.float64),
            index=x_te.index,
            dtype="float64",
            name="score_regression",
        )
        oof_ranker_parts.append(p_ranker)
        oof_reg_parts.append(p_reg)
        oof_fold_parts.append(
            pd.Series(
                np.full(len(x_te), fold_idx + 1, dtype=np.int32),
                index=x_te.index,
                dtype="int32",
                name="fold",
            )
        )

        r_ic = compute_daily_ic_metrics(p_ranker, y_rank_te)
        g_ic = compute_daily_ic_metrics(p_reg, y_rank_te)
        fold_metrics.append(
            {
                "fold": fold_idx + 1,
                "train_start": str(train_dates.min().date()),
                "train_end": str(train_dates.max().date()),
                "test_start": str(test_dates.min().date()),
                "test_end": str(test_dates.max().date()),
                "ranker_mean_ic": r_ic["mean_ic"],
                "ranker_ic_tstat": r_ic["ic_tstat"],
                "regression_mean_ic": g_ic["mean_ic"],
                "regression_ic_tstat": g_ic["ic_tstat"],
            }
        )

    oof_ranker = pd.concat(oof_ranker_parts).sort_index()
    oof_reg = pd.concat(oof_reg_parts).sort_index()
    oof_folds = pd.concat(oof_fold_parts).sort_index()
    return WalkForwardRankerResult(
        oof_ranker_scores=oof_ranker,
        oof_regression_scores=oof_reg,
        ranker_ic=compute_daily_ic_metrics(oof_ranker, y_rank_all.reindex(oof_ranker.index)),
        regression_ic=compute_daily_ic_metrics(oof_reg, y_rank_all.reindex(oof_reg.index)),
        fold_metrics=fold_metrics,
        feature_names=feature_names,
        oof_folds=oof_folds,
    )


class LGBMRankerPyfuncModel(PythonModel):
    """MLflow PyFunc wrapper preserving exact feature column order for ``lgbm_ranker``."""

    def __init__(
        self,
        estimator: lgb.LGBMRanker | lgb.LGBMRegressor,
        feature_names: Sequence[str],
        *,
        feature_set_version: int = 1,
        top_n: int = 10,
    ) -> None:
        self.estimator = estimator
        self.feature_names = list(feature_names)
        self.feature_set_version = int(feature_set_version)
        self.top_n = int(top_n)

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Predict cross-sectional ranking scores from daily rank-normalised features."""
        del context, params
        aligned = model_input.reindex(columns=self.feature_names).fillna(0.5).astype("float64")
        preds = self.estimator.predict(aligned.to_numpy(dtype=np.float64))
        return np.asarray(preds, dtype=np.float64)


@dataclass(frozen=True)
class LGBMRankerStrategy:
    """Inference strategy: weekly rebalance, long top-10 by LightGBM score, inverse-vol."""

    model: Any
    feature_names: tuple[str, ...] = field(default_factory=tuple)
    name: str = "lgbm_ranker"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    top_n: int = 10
    vol_window: int = 20
    vol_floor_ann: float = 0.05
    trade_etfs: bool = False
    etf_symbols: frozenset[str] = field(default_factory=load_etf_symbols)

    def _predict_scores(self, ranked_features: pd.DataFrame) -> pd.Series[float]:
        cols = list(self.feature_names) if self.feature_names else list(ranked_features.columns)
        aligned = ranked_features.reindex(columns=cols).fillna(0.5).astype("float64")
        raw_model = self.model
        if isinstance(raw_model, LGBMRankerPyfuncModel):
            preds = raw_model.predict(None, aligned)
        elif hasattr(raw_model, "unwrap_python_model"):
            preds = raw_model.predict(aligned)
        elif hasattr(raw_model, "predict"):
            preds = raw_model.predict(aligned.to_numpy(dtype=np.float64))
        else:
            raise TypeError(f"Unsupported model type for LGBMRankerStrategy: {type(raw_model)!r}")
        return pd.Series(
            np.asarray(preds, dtype=np.float64),
            index=aligned.index,
            dtype="float64",
            name="lgbm_score",
        )

    def _compute_wide_state(
        self, bars: pd.DataFrame, features: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series[bool]]:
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

        if features.empty:
            raise ValueError("LGBMRankerStrategy requires non-empty feature matrix")

        ranked_feats = rank_normalise_features_daily(
            features, feature_columns=self.feature_names or None
        )
        score_s = self._predict_scores(ranked_feats)
        score_w = score_s.unstack(level="symbol").reindex(index=timestamps, columns=symbols)

        eligible_col_mask = np.array(
            [self.trade_etfs or (sym not in self.etf_symbols) for sym in symbols], dtype=bool
        )
        close_arr = close_w.to_numpy(dtype=np.float64)
        score_arr = score_w.to_numpy(dtype=np.float64)
        vol_arr = rvol_w.to_numpy(dtype=np.float64)

        w_out = np.zeros((n_bars, n_syms), dtype=np.float64)
        side_out = np.zeros((n_bars, n_syms), dtype=np.int8)
        strength_out = np.zeros((n_bars, n_syms), dtype=np.float64)
        rebal_flags = np.zeros(n_bars, dtype=bool)

        cur_w = np.zeros(n_syms, dtype=np.float64)
        cur_side = np.zeros(n_syms, dtype=np.int8)
        cur_strength = np.zeros(n_syms, dtype=np.float64)

        for t, ts in enumerate(timestamps):
            if is_week_end_trading_day(pd.Timestamp(ts)):
                rebal_flags[t] = True
                cur_w = np.zeros(n_syms, dtype=np.float64)
                cur_side = np.zeros(n_syms, dtype=np.int8)
                cur_strength = np.zeros(n_syms, dtype=np.float64)

                valid = (
                    eligible_col_mask
                    & np.isfinite(close_arr[t])
                    & np.isfinite(score_arr[t])
                    & np.isfinite(vol_arr[t])
                    & (vol_arr[t] > 0.0)
                )
                valid_idxs = np.flatnonzero(valid)
                if len(valid_idxs) > 0:
                    k = min(self.top_n, len(valid_idxs))
                    # Stable descending sort by score (tie-break by symbol index)
                    order = np.argsort(-score_arr[t, valid_idxs], kind="mergesort")
                    chosen = valid_idxs[order[:k]]

                    eff_vol = np.maximum(vol_arr[t, chosen], self.vol_floor_ann)
                    inv_vol = 1.0 / eff_vol
                    inv_vol_sum = float(np.sum(inv_vol))
                    if inv_vol_sum > 0.0:
                        w_sel = inv_vol / inv_vol_sum
                    else:
                        w_sel = np.full(k, 1.0 / float(k), dtype=np.float64)

                    cur_w[chosen] = w_sel
                    cur_side[chosen] = 1
                    cur_strength[chosen] = np.clip(w_sel * float(k) / float(self.top_n), 0.0, 1.0)

            w_out[t] = cur_w
            side_out[t] = cur_side
            strength_out[t] = cur_strength

        w_df = pd.DataFrame(w_out, index=timestamps, columns=symbols, dtype="float64")
        side_df = pd.DataFrame(side_out, index=timestamps, columns=symbols, dtype="int8")
        strength_df = pd.DataFrame(strength_out, index=timestamps, columns=symbols, dtype="float64")
        rebal_s: pd.Series[bool] = pd.Series(
            rebal_flags, index=timestamps, dtype="bool", name="rebalance"
        )
        return w_df, side_df, strength_df, rebal_s

    def generate_signals(self, bars: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Emit weekly top-N LightGBM ranker entry signals."""
        _, side_df, strength_df, _ = self._compute_wide_state(bars, features)
        return wide_to_signals(side_df, strength_df)

    def target_weights(self, bars: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Emit signed wide ``(ts x symbol)`` inverse-volatility weights for top-N stocks."""
        w_df, _, _, _ = self._compute_wide_state(bars, features)
        return w_df

    def rebalance_mask(self, bars: pd.DataFrame, features: pd.DataFrame) -> pd.Series[bool]:
        """Return True on XNYS week-end rebalance timestamps."""
        _, _, _, rebal_s = self._compute_wide_state(bars, features)
        return rebal_s


def _compute_lgbm_treeshap_summary(
    model: lgb.LGBMRanker,
    x_sample: pd.DataFrame,
    *,
    top_k: int = 20,
) -> pd.DataFrame:
    contrib = np.asarray(
        model.predict(x_sample.to_numpy(dtype=np.float64), pred_contrib=True),
        dtype=np.float64,
    )
    # Last column of pred_contrib is the expected base value bias term
    shap_vals = contrib[:, :-1]
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)
    df = pd.DataFrame(
        {
            "feature": list(x_sample.columns),
            "mean_abs_shap": mean_abs,
            "mean_shap": mean_signed,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    return df.head(top_k).reset_index(drop=True)


def _save_lgbm_report_charts(
    dec_ranker: pd.DataFrame,
    dec_reg: pd.DataFrame,
    shap_top: pd.DataFrame,
    img_dir: Path,
    *,
    chart_prefix: str = "lgbm_ranker",
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_dir.mkdir(parents=True, exist_ok=True)
    dec_path = img_dir / f"{chart_prefix}_deciles.png"
    shap_path = img_dir / f"{chart_prefix}_shap.png"

    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(1, len(dec_ranker) + 1)
    ax.bar(x - 0.18, dec_ranker["mean_fwd_ret"].to_numpy() * 100.0, width=0.35, label="LambdaRank")
    if not dec_reg.empty and len(dec_reg) == len(dec_ranker):
        ax.bar(
            x + 0.18,
            dec_reg["mean_fwd_ret"].to_numpy() * 100.0,
            width=0.35,
            label="Regression Baseline",
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Predicted Score Decile (1 = lowest, 10 = highest)")
    ax.set_ylabel("Mean Forward 5d Return (%)")
    ax.set_title("lgbm_ranker: Out-of-Sample Decile Spread (Pre-Holdout 2016-2024)")
    ax.set_xticks(x)
    ax.legend()
    fig.tight_layout()
    fig.savefig(dec_path, dpi=140)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8.5, 5.5))
    plot_df = shap_top.iloc[::-1]
    ax2.barh(plot_df["feature"], plot_df["mean_abs_shap"], color="#2563eb")
    ax2.set_xlabel("Mean |TreeSHAP value|")
    ax2.set_title("lgbm_ranker: Top-20 Exact TreeSHAP Feature Importances")
    fig2.tight_layout()
    fig2.savefig(shap_path, dpi=140)
    plt.close(fig2)

    return dec_path, shap_path


def _backtest_oof_scores_weekly(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    oof_scores: pd.Series[float],
    *,
    top_n: int = 10,
    top_quantile: float | None = None,
    membership_by_date: Callable[[date], frozenset[str]] | None = None,
    etf_symbols: frozenset[str],
) -> tuple[pd.DataFrame, pd.Series[bool]]:
    norm = normalize_bars_multiindex(bars)
    _, _, _, close_w = pivot_bars_ohlc(norm)
    timestamps = pd.DatetimeIndex(close_w.index)
    symbols = list(close_w.columns)
    n_bars, n_syms = len(timestamps), len(symbols)

    rvol_w = extract_feature_wide(
        norm,
        features,
        "rvol_20",
        timestamps,
        symbols,
        fallback=lambda b: realised_volatility(b, windows=(20,))["rvol_20"],
    )
    score_w = oof_scores.unstack(level="symbol").reindex(index=timestamps, columns=symbols)
    eligible = np.array([sym not in etf_symbols for sym in symbols], dtype=bool)
    close_arr = close_w.to_numpy(dtype=np.float64)
    score_arr = score_w.to_numpy(dtype=np.float64)
    vol_arr = rvol_w.to_numpy(dtype=np.float64)

    w_out = np.zeros((n_bars, n_syms), dtype=np.float64)
    rebal_flags = np.zeros(n_bars, dtype=bool)
    cur_w = np.zeros(n_syms, dtype=np.float64)

    for t, ts in enumerate(timestamps):
        member_mask = np.ones(n_syms, dtype=bool)
        if membership_by_date is not None:
            allowed = membership_by_date(to_ny(pd.Timestamp(ts).to_pydatetime()).date())
            member_mask = np.array([sym in allowed for sym in symbols], dtype=bool)

        if is_week_end_trading_day(pd.Timestamp(ts)):
            rebal_flags[t] = True
            cur_w = np.zeros(n_syms, dtype=np.float64)
            valid = (
                eligible
                & member_mask
                & np.isfinite(close_arr[t])
                & np.isfinite(score_arr[t])
                & np.isfinite(vol_arr[t])
                & (vol_arr[t] > 0.0)
            )
            valid_idxs = np.flatnonzero(valid)
            if len(valid_idxs) > 0:
                if top_quantile is not None:
                    k = max(1, math.floor(len(valid_idxs) * float(top_quantile)))
                else:
                    k = min(top_n, len(valid_idxs))
                order = np.argsort(-score_arr[t, valid_idxs], kind="mergesort")
                chosen = valid_idxs[order[:k]]
                inv_vol = 1.0 / np.maximum(vol_arr[t, chosen], 0.05)
                cur_w[chosen] = inv_vol / float(np.sum(inv_vol))
        elif membership_by_date is not None:
            # Force exit for any held constituent removed/delisted intra-week
            removed_held = (np.abs(cur_w) > 1e-12) & (~member_mask)
            if np.any(removed_held):
                cur_w[removed_held] = 0.0
                rebal_flags[t] = True
        w_out[t] = cur_w

    w_df = pd.DataFrame(w_out, index=timestamps, columns=symbols, dtype="float64")
    rebal_s: pd.Series[bool] = pd.Series(
        rebal_flags, index=timestamps, dtype="bool", name="rebalance"
    )
    return w_df, rebal_s


@dataclass(frozen=True)
class LGBMRankerOOFStrategy:
    """Out-of-sample ``lgbm_ranker`` strategy backed by walk-forward OOF scores.

    Unlike ``LGBMRankerStrategy`` (which scores with a fitted production model for live daily
    inference), this wrapper ONLY consumes pre-computed out-of-sample CV scores so historical
    backtests and combined portfolios never leak future folds.
    """

    oof_scores: pd.Series[float]
    name: str = "lgbm_ranker"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    rebalance_mode: Literal["always", "entry_exit"] = "always"
    top_n: int = 10
    top_quantile: float | None = None
    membership_by_date: Callable[[date], frozenset[str]] | None = None
    vol_window: int = 20
    vol_floor_ann: float = 0.05
    etf_symbols: frozenset[str] = field(default_factory=load_etf_symbols)

    @property
    def first_oos_ts(self) -> pd.Timestamp | None:
        """Earliest UTC timestamp present in ``oof_scores``, or ``None`` if empty."""
        if self.oof_scores.empty:
            return None
        ts_val = pd.Timestamp(self.oof_scores.index.get_level_values("ts").min())
        return ts_val if isinstance(ts_val, pd.Timestamp) else None

    def required_features(self) -> list[str]:
        """Trailing volatility feature used for inverse-volatility weekly sizing."""
        return [f"rvol_{self.vol_window}"]

    def _compute(
        self, bars: pd.DataFrame, features: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series[bool]]:
        return _backtest_oof_scores_weekly(
            bars,
            features,
            self.oof_scores,
            top_n=self.top_n,
            top_quantile=self.top_quantile,
            membership_by_date=self.membership_by_date,
            etf_symbols=self.etf_symbols,
        )

    def target_weights(self, bars: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Emit OOF weekly top-N inverse-volatility weights."""
        w_df, _ = self._compute(bars, features)
        return w_df

    def rebalance_mask(self, bars: pd.DataFrame, features: pd.DataFrame) -> pd.Series[bool]:
        """Return True on XNYS week-end rebalance timestamps."""
        _, rebal_s = self._compute(bars, features)
        return rebal_s

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Emit validated ``[symbol, ts, side, strength]`` signals from OOF target weights."""
        w_df, _ = self._compute(bars, feats)
        side_df = pd.DataFrame(
            np.where(w_df.to_numpy() > 1e-12, 1, np.where(w_df.to_numpy() < -1e-12, -1, 0)),
            index=w_df.index,
            columns=w_df.columns,
            dtype="int8",
        )
        strength_df = w_df.abs().clip(0.0, 1.0)
        return validate_signals_frame(wide_to_signals(side_df, strength_df))


def save_lgbm_oof_scores(
    engine: Engine,
    oof_scores: pd.Series[float],
    *,
    oof_folds: pd.Series[int] | None = None,
    parquet_path: Path | None = DEFAULT_LGBM_OOF_PARQUET_PATH,
    feature_set_version: int = 1,
    seed: int = 42,
    strategy_name: str = LGBM_OOF_SIGNAL_STRATEGY,
    universe: str = "core",
) -> tuple[int, Path | None]:
    """Persist walk-forward OOF scores ``(symbol, ts, score)`` to DB ``signals`` & Parquet.

    Stored under ``strategy_name`` (default ``'lgbm_ranker_oof'``) so different universes and
    feature versions never collide with each other or with ``meta_labeller`` rows.
    """
    if oof_scores.empty:
        return 0, None
    if not isinstance(oof_scores.index, pd.MultiIndex) or list(oof_scores.index.names) != [
        "symbol",
        "ts",
    ]:
        raise ValueError("oof_scores must have MultiIndex(names=['symbol', 'ts'])")

    clean = oof_scores.dropna().astype("float64").sort_index()
    folds_aligned = (
        oof_folds.reindex(clean.index).fillna(0).astype("int32")
        if oof_folds is not None and not oof_folds.empty
        else pd.Series(0, index=clean.index, dtype="int32")
    )

    records: list[SignalRecord] = []
    pq_rows: list[dict[str, Any]] = []
    for (sym, ts_val), score_val, fold_val in zip(
        clean.index.tolist(),
        clean.to_numpy(dtype=np.float64).tolist(),
        folds_aligned.to_numpy(dtype=np.int32).tolist(),
        strict=True,
    ):
        ts_utc = ensure_utc(pd.Timestamp(ts_val).to_pydatetime())
        s_float = float(score_val)
        side_val: Literal[-1, 0, 1] = 1 if s_float > 0.0 else (-1 if s_float < 0.0 else 0)
        sym_u = str(sym).strip().upper()
        records.append(
            SignalRecord(
                strategy=strategy_name,
                strategy_version=LGBM_OOF_SIGNAL_VERSION,
                symbol=sym_u,
                ts=ts_utc,
                side=side_val,
                strength=float(min(1.0, abs(s_float))),
                meta={
                    "oof_score": s_float,
                    "fold": int(fold_val),
                    "feature_set_version": int(feature_set_version),
                    "universe": universe,
                    "seed": int(seed),
                },
            )
        )
        pq_rows.append(
            {
                "symbol": sym_u,
                "ts": pd.Timestamp(ts_utc),
                "score": s_float,
                "fold": int(fold_val),
            }
        )

    sf = create_session_factory(engine)
    with session_scope(sf) as session:
        n_stored = upsert_signals(session, records, chunk_size=2000)

    written_path: Path | None = None
    if parquet_path is not None:
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        pq_df = pd.DataFrame(pq_rows)
        pq_df["ts"] = pd.to_datetime(pq_df["ts"], utc=True)
        pq_df["score"] = pq_df["score"].astype("float64")
        pq_df["fold"] = pq_df["fold"].astype("int32")
        pq_df = pq_df.sort_values(["symbol", "ts"]).reset_index(drop=True)
        pq_df.to_parquet(parquet_path, index=False)
        written_path = parquet_path

    return n_stored, written_path


def load_lgbm_oof_scores(
    engine: Engine | None = None,
    *,
    parquet_path: Path | None = DEFAULT_LGBM_OOF_PARQUET_PATH,
    strategy_name: str = LGBM_OOF_SIGNAL_STRATEGY,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.Series[float]:
    """Load persisted ``lgbm_ranker`` OOF scores as a ``(symbol, ts)`` float64 Series.

    Reads from DB ``signals`` (``strategy=strategy_name``) first so both host runs and
    Docker containers share the same source of truth, falling back to ``parquet_path`` if DB
    has no rows yet.
    """
    empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"])
    if engine is not None:
        sf = create_session_factory(engine)
        with session_scope(sf) as session:
            stmt = select(Signal.symbol, Signal.ts, Signal.meta).where(
                Signal.strategy == strategy_name,
                Signal.strategy_version == LGBM_OOF_SIGNAL_VERSION,
            )
            if start is not None:
                stmt = stmt.where(Signal.ts >= ensure_utc(start))
            if end is not None:
                stmt = stmt.where(Signal.ts <= ensure_utc(end))
            stmt = stmt.order_by(Signal.symbol, Signal.ts)
            rows = session.execute(stmt).all()

        if rows:
            syms = [str(r.symbol).strip().upper() for r in rows]
            ts_vals = pd.to_datetime([ensure_utc(r.ts) for r in rows], utc=True)
            scores = [float((r.meta or {}).get("oof_score", 0.0)) for r in rows]
            idx = pd.MultiIndex.from_arrays([syms, ts_vals], names=["symbol", "ts"])
            return pd.Series(
                scores, index=idx, dtype="float64", name="score_lambdarank"
            ).sort_index()

    if parquet_path is not None and parquet_path.is_file():
        df = pd.read_parquet(parquet_path)
        if df.empty:
            return pd.Series(dtype="float64", index=empty_idx, name="score_lambdarank")
        df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        if start is not None:
            df = df.loc[df["ts"] >= pd.Timestamp(ensure_utc(start))]
        if end is not None:
            df = df.loc[df["ts"] <= pd.Timestamp(ensure_utc(end))]
        if df.empty:
            return pd.Series(dtype="float64", index=empty_idx, name="score_lambdarank")
        idx = pd.MultiIndex.from_arrays(
            [df["symbol"].tolist(), df["ts"].tolist()], names=["symbol", "ts"]
        )
        return pd.Series(
            df["score"].to_numpy(dtype=np.float64),
            index=idx,
            dtype="float64",
            name="score_lambdarank",
        ).sort_index()

    return pd.Series(dtype="float64", index=empty_idx, name="score_lambdarank")


def persist_lgbm_oof_backtest(
    engine: Engine,
    oof_scores: pd.Series[float],
    *,
    bars: pd.DataFrame | None = None,
    features: pd.DataFrame | None = None,
    end: date | datetime | None = None,
    top_n: int = 10,
    top_quantile: float | None = None,
    membership_by_date: Callable[[date], frozenset[str]] | None = None,
    n_splits: int = 5,
    feature_set_version: int = 1,
    universe: str = "core",
    strategy_name: str = "lgbm_ranker",
    oof_signal_strategy: str = LGBM_OOF_SIGNAL_STRATEGY,
    seed: int = 42,
    n_trials: int = 2,
    reports_root: Path | None = None,
    oof_scores_path: Path | None = DEFAULT_LGBM_OOF_PARQUET_PATH,
    etf_symbols: frozenset[str] | None = None,
    risk_layer: Any | None = None,
    allow_holdout: bool = False,
) -> Any:
    """Persist the OOF weekly top-N / top-quantile inverse-vol ``lgbm_ranker`` backtest."""
    from engine.backtest.runner import run_and_persist_backtest
    from engine.settings import EngineSettings

    if oof_scores.empty:
        raise ValueError("Cannot persist lgbm_ranker backtest: oof_scores is empty")

    cfg = EngineSettings()
    etf_syms = etf_symbols if etf_symbols is not None else load_etf_symbols()
    first_oos_ts = pd.Timestamp(oof_scores.index.get_level_values("ts").min())
    strat = LGBMRankerOOFStrategy(
        oof_scores=oof_scores,
        name=strategy_name,
        top_n=top_n,
        top_quantile=top_quantile,
        membership_by_date=membership_by_date,
        etf_symbols=etf_syms,
    )

    oof_bars = (
        bars.loc[bars.index.get_level_values("ts") >= first_oos_ts] if bars is not None else None
    )
    oof_feats = (
        features.loc[features.index.get_level_values("ts") >= first_oos_ts]
        if features is not None
        else None
    )
    end_bound = end if end is not None else date(cfg.holdout_start.year - 1, 12, 31)
    return run_and_persist_backtest(
        engine,
        strategy_name,
        strategy=strat,
        params={
            "variant": "oof_walk_forward",
            "universe": universe,
            "oos_only": True,
            "first_oos_date": str(first_oos_ts.date()),
            "objective": "lambdarank",
            "n_splits": int(n_splits),
            "purge_days": 5,
            "embargo_days": 5,
            "top_n": int(top_n) if top_quantile is None else None,
            "top_quantile": float(top_quantile) if top_quantile is not None else None,
            "oof_scores_strategy": oof_signal_strategy,
            "oof_scores_path": str(oof_scores_path) if oof_scores_path is not None else None,
            "risk_layer_applied": risk_layer is not None,
        },
        start=first_oos_ts.to_pydatetime(),
        end=end_bound,
        feature_set_version=feature_set_version,
        universe=universe,
        seed=seed,
        n_trials=n_trials,
        allow_holdout=allow_holdout,
        reports_root=reports_root,
        bars_override=oof_bars,
        feats_override=oof_feats,
        risk_layer=risk_layer,
    )


def train_and_register_lgbm_ranker(
    engine: Any,
    *,
    start: date,
    end: date,
    tracking_uri: str,
    reports_dir: Path,
    model_card_path: Path,
    feature_set_version: int = 1,
    universe: str = "core",
    n_splits: int = 5,
    top_n: int = 10,
    top_quantile: float | None = None,
    membership_mask: pd.Series[bool] | None = None,
    membership_by_date: Callable[[date], frozenset[str]] | None = None,
    bars_override: pd.DataFrame | None = None,
    features_override: pd.DataFrame | None = None,
    risk_layer: Any | None = None,
    seed: int = 42,
    promote_alias: str | None = "production",
    oof_signal_strategy: str = LGBM_OOF_SIGNAL_STRATEGY,
    backtest_strategy_name: str = "lgbm_ranker",
    report_filename: str = "lgbm_ranker.md",
    oof_scores_path: Path | None = DEFAULT_LGBM_OOF_PARQUET_PATH,
    persist_backtest: bool = True,
) -> dict[str, Any]:
    """Run purged walk-forward CV, persist OOF scores & backtest, report, and MLflow."""
    from engine.backtest.daily import run_daily_backtest
    from engine.backtest.metrics import compute_backtest_metrics
    from engine.backtest.runner import get_git_hash
    from engine.costs import CostModel
    from engine.feature_store import (
        load_adjusted_bars,
        load_core_symbols,
        load_universe_sector_maps,
    )
    from engine.ml.registry import log_model_with_metadata
    from features.feature_set import build_feature_set

    start_dt = datetime(start.year, start.month, start.day, 0, 0, tzinfo=UTC)
    end_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=UTC)
    if bars_override is not None:
        bars = bars_override
    else:
        load_syms = load_core_symbols() if universe == "core" else None
        bars = load_adjusted_bars(engine, symbols=load_syms, start=start_dt, end=end_dt)

    if features_override is not None:
        features = features_override
    else:
        sector_map, sector_etf_map = load_universe_sector_maps()
        features = build_feature_set(
            bars,
            version=feature_set_version,
            sector_map=sector_map,
            sector_etf_map=sector_etf_map,
            membership_mask=membership_mask,
        )
    etf_syms = load_etf_symbols()

    # Purged & embargoed 5-fold walk-forward CV (lambdarank vs regression baseline)
    cv = run_purged_walk_forward_cv(
        bars,
        features,
        n_splits=n_splits,
        horizon=5,
        vol_window=20,
        purge_days=5,
        embargo_days=5,
        min_train_days=252,
        exclude_symbols=sorted(etf_syms),
        membership_mask=membership_mask,
        seed=seed,
    )

    # 1b. Persist out-of-sample CV scores (symbol, ts, score) for downstream use
    oof_stored_count, oof_written_path = save_lgbm_oof_scores(
        engine,
        cv.oof_ranker_scores,
        oof_folds=cv.oof_folds,
        parquet_path=oof_scores_path,
        feature_set_version=feature_set_version,
        seed=seed,
        strategy_name=oof_signal_strategy,
        universe=universe,
    )

    # Decile spread table on out-of-sample forward 5d returns
    close_s = bars["close"].astype("float64")
    fwd_5d = (close_s.groupby(level="symbol").shift(-5) / close_s - 1.0).rename("fwd_5d_ret")
    dec_ranker = compute_decile_spread(cv.oof_ranker_scores, fwd_5d, n_quantiles=10)
    dec_reg = compute_decile_spread(cv.oof_regression_scores, fwd_5d, n_quantiles=10)
    d10_d1_ranker = (
        float(dec_ranker.iloc[-1]["mean_fwd_ret"] - dec_ranker.iloc[0]["mean_fwd_ret"])
        if len(dec_ranker) >= 2
        else 0.0
    )
    d10_d1_reg = (
        float(dec_reg.iloc[-1]["mean_fwd_ret"] - dec_reg.iloc[0]["mean_fwd_ret"])
        if len(dec_reg) >= 2
        else 0.0
    )

    # Out-of-sample weekly top-N inverse-vol backtest (after costs)
    oof_start_ts = pd.Timestamp(cv.oof_ranker_scores.index.get_level_values("ts").min())
    oof_bars = bars.loc[bars.index.get_level_values("ts") >= oof_start_ts]
    oof_feats = features.loc[features.index.get_level_values("ts") >= oof_start_ts]
    cm = CostModel.from_yaml()
    spy_rets = (
        oof_bars.xs("SPY", level="symbol")["close"].sort_index().pct_change().dropna()
        if "SPY" in oof_bars.index.get_level_values("symbol")
        else None
    )

    persisted_run_id: str | None = None
    if persist_backtest:
        persisted_bt = persist_lgbm_oof_backtest(
            engine,
            cv.oof_ranker_scores,
            bars=bars,
            features=features,
            end=end_dt,
            top_n=top_n,
            top_quantile=top_quantile,
            membership_by_date=membership_by_date,
            n_splits=n_splits,
            feature_set_version=feature_set_version,
            universe=universe,
            strategy_name=backtest_strategy_name,
            oof_signal_strategy=oof_signal_strategy,
            seed=seed,
            n_trials=2,
            reports_root=reports_dir / "runs",
            oof_scores_path=oof_written_path,
            etf_symbols=etf_syms,
            risk_layer=risk_layer,
        )
        metrics_ranker = persisted_bt.metrics
        persisted_run_id = str(persisted_bt.run_id)
    else:
        w_ranker, rm_ranker = _backtest_oof_scores_weekly(
            oof_bars,
            oof_feats,
            cv.oof_ranker_scores,
            top_n=top_n,
            top_quantile=top_quantile,
            membership_by_date=membership_by_date,
            etf_symbols=etf_syms,
        )
        bt_ranker = run_daily_backtest(
            oof_bars, w_ranker, cost_model=cm, initial_equity=100_000.0, rebalance_mask=rm_ranker
        )
        metrics_ranker = compute_backtest_metrics(bt_ranker, spy_returns=spy_rets, n_trials=2)

    w_reg, rm_reg = _backtest_oof_scores_weekly(
        oof_bars,
        oof_feats,
        cv.oof_regression_scores,
        top_n=top_n,
        top_quantile=top_quantile,
        membership_by_date=membership_by_date,
        etf_symbols=etf_syms,
    )
    bt_reg = run_daily_backtest(
        oof_bars, w_reg, cost_model=cm, initial_equity=100_000.0, rebalance_mask=rm_reg
    )
    metrics_reg = compute_backtest_metrics(bt_reg, spy_returns=spy_rets, n_trials=2)

    # Fit final pre-holdout model (2016..2024) + exact TreeSHAP importances
    feat_for_fit = features
    if membership_mask is not None:
        feat_for_fit = features.loc[
            membership_mask.reindex(features.index, fill_value=False).astype(bool)
        ]
    x_ranked = rank_normalise_features_daily(feat_for_fit)
    stock_mask = ~x_ranked.index.get_level_values("symbol").isin(etf_syms)
    x_stocks = x_ranked.loc[stock_mask]
    y_rank = forward_vol_adjusted_return_rank(
        bars, horizon=5, vol_window=20, membership_mask=membership_mask
    ).dropna()
    y_rel = discretise_ranks_to_relevance(y_rank, n_bins=10)
    common = x_stocks.index.intersection(y_rel.index)

    final_model = fit_lgbm_ranker(x_stocks.loc[common], y_rel.loc[common], seed=seed)
    shap_sample = x_stocks.loc[common].sample(min(3000, len(common)), random_state=seed)
    shap_top = _compute_lgbm_treeshap_summary(final_model, shap_sample, top_k=20)

    dec_chart, shap_chart = _save_lgbm_report_charts(
        dec_ranker, dec_reg, shap_top, reports_dir / "img", chart_prefix=backtest_strategy_name
    )

    # Write strategy report
    r_net, r_gross = metrics_ranker["net"], metrics_ranker["gross"]
    g_net = metrics_reg["net"]
    report_path = reports_dir / "strategies" / report_filename
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fold_lines = [
        "| Fold | Train Window | Test Window | LambdaRank IC (t) | Regression IC (t) |",
        "|---:|---|---|---:|---:|",
        *[
            f"| {fm['fold']} | `{fm['train_start']}..{fm['train_end']}` | "
            f"`{fm['test_start']}..{fm['test_end']}` | "
            f"{fm['ranker_mean_ic']:+.4f} ({fm['ranker_ic_tstat']:+.2f}) | "
            f"{fm['regression_mean_ic']:+.4f} ({fm['regression_ic_tstat']:+.2f}) |"
            for fm in cv.fold_metrics
        ],
    ]
    shap_lines = [
        "| Rank | Feature | Mean \\|TreeSHAP\\| |",
        "|---:|---|---:|",
        *[
            f"| {i + 1} | `{row['feature']}` | {row['mean_abs_shap']:.5f} |"
            for i, (_, row) in enumerate(shap_top.head(15).iterrows())
        ],
    ]
    sel_lbl = (
        f"Weekly Top-{round(top_quantile * 100)}%"
        if top_quantile is not None
        else f"Weekly Top-{top_n}"
    )
    caveat_line = (
        "> Point-in-Time S&P 500 Universe (`sp500_pit`): Trained and evaluated on "
        "active point-in-time S&P 500 constituents at each timestamp `t` (no survivorship bias; "
        "`RiskLayer.from_db` enforced on the persisted `lambdarank` OOF backtest)."
        if universe == "sp500_pit"
        else "> Survivorship-Bias Caveat: Trained and evaluated on the 53 core stocks chosen "
        "in 2026 (`config/universe.yaml`); absolute returns are inflated by survivorship bias."
    )
    report_md = "\n".join(
        [
            f"# Strategy Report: `{backtest_strategy_name}` (v{feature_set_version}, `{universe}`)",
            "",
            f"- Period (Pre-Holdout Only): `{start}` to `{end}` (OOF evaluation from "
            f"`{oof_start_ts.date()}` to `{end}`, strictly `< HOLDOUT_START`)",
            f"- CV Method: {n_splits}-fold expanding walk-forward (5-day purge & 5-day embargo)",
            f"- Git Commit: `{get_git_hash()}`",
            "",
            caveat_line,
            "",
            "## 1. Out-of-Sample Cross-Sectional IC & Weekly Strategy Performance (After Costs)",
            "",
            "| Metric (OOF Walk-Forward) | LightGBM `lambdarank` | "
            "LightGBM `regression` Baseline |",
            "|---|---:|---:|",
            f"| Mean Daily Spearman IC | {cv.ranker_ic['mean_ic']:+.4f} | "
            f"{cv.regression_ic['mean_ic']:+.4f} |",
            f"| IC t-statistic | {cv.ranker_ic['ic_tstat']:+.2f} | "
            f"{cv.regression_ic['ic_tstat']:+.2f} |",
            f"| IC Information Ratio | {cv.ranker_ic['ic_ir']:+.3f} | "
            f"{cv.regression_ic['ic_ir']:+.3f} |",
            f"| Top-Decile minus Bottom-Decile 5d Return | {d10_d1_ranker * 100:+.3f}% | "
            f"{d10_d1_reg * 100:+.3f}% |",
            f"| {sel_lbl} Gross CAGR | {r_gross['cagr'] * 100:.2f}% | "
            f"{metrics_reg['gross']['cagr'] * 100:.2f}% |",
            f"| **{sel_lbl} Net CAGR** | **{r_net['cagr'] * 100:.2f}%** | "
            f"**{g_net['cagr'] * 100:.2f}%** |",
            f"| **{sel_lbl} Net Sharpe** | **{r_net['sharpe']:.2f}** | **{g_net['sharpe']:.2f}** |",
            f"| Net Sortino | {r_net['sortino']:.2f} | {g_net['sortino']:.2f} |",
            f"| Max Drawdown | {r_net['max_drawdown'] * 100:.2f}% | "
            f"{g_net['max_drawdown'] * 100:.2f}% |",
            f"| Annualised Turnover | {r_net['turnover']:.2f}x | {g_net['turnover']:.2f}x |",
            f"| Deflated Sharpe Ratio (n_trials=2) | {r_net['deflated_sharpe_ratio']:.3f} | "
            f"{g_net['deflated_sharpe_ratio']:.3f} |",
            f"| Total Costs (USD on $100k) | ${metrics_ranker['costs']['total_costs']:,.2f} | "
            f"${metrics_reg['costs']['total_costs']:,.2f} |",
            "",
            "## 2. Per-Fold Walk-Forward IC",
            "",
            *fold_lines,
            "",
            "## 3. Decile Spread & Exact TreeSHAP Feature Importances",
            "",
            f"![Decile Spread](../img/{dec_chart.name})",
            "",
            f"![TreeSHAP Summary](../img/{shap_chart.name})",
            "",
            *shap_lines,
            "",
        ]
    )
    report_path.write_text(report_md, encoding="utf-8")

    # Log final production model to MLflow & promote to @production
    py_model = LGBMRankerPyfuncModel(
        final_model,
        feature_names=list(x_stocks.columns),
        feature_set_version=feature_set_version,
        top_n=top_n,
    )
    logged = log_model_with_metadata(
        py_model,
        feature_set_version=feature_set_version,
        train_range=(start, end),
        metrics={
            "oof_ranker_mean_ic": cv.ranker_ic["mean_ic"],
            "oof_ranker_ic_tstat": cv.ranker_ic["ic_tstat"],
            "oof_ranker_ic_ir": cv.ranker_ic["ic_ir"],
            "oof_ranker_d10_d1_5d": d10_d1_ranker,
            "oof_ranker_net_cagr": float(r_net["cagr"]),
            "oof_ranker_net_sharpe": float(r_net["sharpe"]),
            "oof_ranker_max_dd": float(r_net["max_drawdown"]),
            "oof_regression_mean_ic": cv.regression_ic["mean_ic"],
            "oof_regression_ic_tstat": cv.regression_ic["ic_tstat"],
            "oof_regression_net_sharpe": float(g_net["sharpe"]),
        },
        model_card_path=model_card_path,
        model_name="lgbm_ranker",
        registered_model_name="lgbm_ranker",
        params={
            "objective": "lambdarank",
            "universe": universe,
            "n_splits": n_splits,
            "purge_days": 5,
            "embargo_days": 5,
            "top_n": top_n if top_quantile is None else None,
            "top_quantile": top_quantile,
            "seed": seed,
        },
        extra_tags={"universe": universe},
        experiment_name="lgbm-ranker",
        tracking_uri=tracking_uri,
        promote_alias=promote_alias,
    )

    return {
        "logged": logged,
        "persisted_run_id": persisted_run_id,
        "first_oos_date": str(oof_start_ts.date()),
        "oof_scores_stored": oof_stored_count,
        "oof_scores_path": str(oof_written_path) if oof_written_path is not None else None,
        "report_path": str(report_path),
        "charts": [str(dec_chart), str(shap_chart)],
        "ranker_ic": cv.ranker_ic,
        "regression_ic": cv.regression_ic,
        "d10_d1_ranker": d10_d1_ranker,
        "d10_d1_reg": d10_d1_reg,
        "ranker_net": r_net,
        "regression_net": g_net,
        "top_shap": shap_top.head(10).to_dict(orient="records"),
    }
