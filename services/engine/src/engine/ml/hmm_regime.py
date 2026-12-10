"""``hmm_regime``: Gaussian HMM with BIC selection and forward-only filtered probabilities.

Observations (point-in-time at timestamp ``t``):
- ``spy_ret_1d``: SPY daily percentage return
- ``spy_rvol_20``: SPY 20-day annualised realised volatility
- ``breadth_above_sma50``: fraction of universe symbols with ``close > SMA(50)``

Inference uses **the forward algorithm** (never forward-backward smoothing or
Viterbi decoding) so filtered state probabilities ``P(S_t = k | x_{0..t})`` have provably
no look-ahead bias and can be persisted directly into the ``regimes`` table and fed into
the equal-risk portfolio combiner.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel
from sqlalchemy import Engine

from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.repositories import RegimeRecord, upsert_regimes
from engine.ml.registry import LoggedModelInfo, log_model_with_metadata
from engine.strategies._helpers import normalize_bars_multiindex, pivot_bars_ohlc

logger = get_logger("engine.ml.hmm_regime")

REGIME_OBS_COLUMNS: tuple[str, str, str] = (
    "spy_ret_1d",
    "spy_rvol_20",
    "breadth_above_sma50",
)
TRADING_DAYS_PER_YEAR: float = 252.0


def build_regime_observations(
    bars: pd.DataFrame,
    *,
    benchmark_symbol: str = "SPY",
    vol_window: int = 20,
    breadth_sma: int = 50,
    exclude_symbols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build causal 3-column HMM observation frame indexed by UTC ``ts``.

    Columns: ``['spy_ret_1d', 'spy_rvol_20', 'breadth_above_sma50']``.
    Every observation at timestamp ``t`` depends solely on prices at or before ``t``.
    """
    norm = normalize_bars_multiindex(bars)
    _, _, _, close_w = pivot_bars_ohlc(norm)
    close_w = close_w.sort_index()
    bench = benchmark_symbol.strip().upper()
    if bench not in close_w.columns:
        raise ValueError(f"Benchmark symbol '{bench}' not present in bars")

    spy_close = close_w[bench].astype("float64")
    spy_ret = spy_close.pct_change()
    spy_rvol = spy_ret.rolling(vol_window, min_periods=vol_window).std(ddof=1) * math.sqrt(
        TRADING_DAYS_PER_YEAR
    )

    excl = {s.strip().upper() for s in (exclude_symbols or ())}
    breadth_cols = [c for c in close_w.columns if c not in excl]
    if not breadth_cols:
        breadth_cols = list(close_w.columns)
    b_close = close_w[breadth_cols].astype("float64")
    b_sma = b_close.rolling(breadth_sma, min_periods=breadth_sma).mean()
    valid_sma = b_sma.notna() & b_close.notna()
    above = (b_close > b_sma) & valid_sma
    denom = valid_sma.sum(axis=1).replace(0, np.nan)
    breadth = (above.sum(axis=1) / denom).astype("float64")

    obs = pd.DataFrame(
        {
            "spy_ret_1d": spy_ret.astype("float64"),
            "spy_rvol_20": spy_rvol.astype("float64"),
            "breadth_above_sma50": breadth.astype("float64"),
        },
        index=close_w.index,
    )
    obs.index.name = "ts"
    return obs.dropna()


def _log_gaussian_diag(x: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
    # x: (T, D), means: (K, D), covars: (K, D)
    diff = x[:, None, :] - means[None, :, :]  # (T, K, D)
    log_det = np.sum(np.log(2.0 * math.pi * covars), axis=-1)  # (K,)
    maha = np.sum((diff * diff) / covars[None, :, :], axis=-1)  # (T, K)
    return np.asarray(-0.5 * (log_det[None, :] + maha), dtype=np.float64)


def _forward_scaled_pass(
    log_b: np.ndarray,
    startprob: np.ndarray,
    transmat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run causal Rabiner-scaled forward algorithm.

    Returns
    -------
    alpha:
        ``(T, K)`` array where ``alpha[t, k] = P(S_t = k | x_{0..t})`` (exact filtered probs).
    c_scale:
        ``(T,)`` positive scaling factors at each step.
    b_scaled:
        ``(T, K)`` row-shifted emission likelihoods ``exp(log_b - max_log_b)``.
    total_loglik:
        Exact total log-likelihood ``sum(log(c_scale) + max_log_b)``.
    """
    n_obs, n_states = log_b.shape
    max_log_b = np.max(log_b, axis=1)
    b_scaled = np.exp(log_b - max_log_b[:, None])

    alpha = np.empty((n_obs, n_states), dtype=np.float64)
    c_scale = np.empty(n_obs, dtype=np.float64)

    a0 = startprob * b_scaled[0]
    c0 = float(np.sum(a0))
    if c0 <= 0.0:
        c0 = 1e-300
        alpha[0] = 1.0 / n_states
    else:
        alpha[0] = a0 / c0
    c_scale[0] = c0

    for t in range(1, n_obs):
        at = (alpha[t - 1] @ transmat) * b_scaled[t]
        ct = float(np.sum(at))
        if ct <= 0.0:
            ct = 1e-300
            alpha[t] = 1.0 / n_states
        else:
            alpha[t] = at / ct
        c_scale[t] = ct

    total_loglik = float(np.sum(np.log(c_scale) + max_log_b))
    return alpha, c_scale, b_scaled, total_loglik


def _backward_scaled_pass(
    b_scaled: np.ndarray,
    transmat: np.ndarray,
    c_scale: np.ndarray,
) -> np.ndarray:
    n_obs, n_states = b_scaled.shape
    beta = np.ones((n_obs, n_states), dtype=np.float64)
    for t in range(n_obs - 2, -1, -1):
        bt = transmat @ (b_scaled[t + 1] * beta[t + 1])
        beta[t] = bt / c_scale[t + 1]
    return beta


@dataclass(frozen=True)
class GaussianHMMModel:
    """Serializable diagonal-covariance Gaussian HMM with forward-only filtering."""

    n_states: int
    feature_names: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    startprob: np.ndarray
    transmat: np.ndarray
    means: np.ndarray
    covars: np.ndarray
    train_log_likelihood: float
    train_bic: float
    n_train_obs: int

    def _standardize(self, x_raw: np.ndarray) -> np.ndarray:
        return np.asarray((x_raw - self.scaler_mean) / self.scaler_std, dtype=np.float64)

    def filter_probabilities(self, obs_df: pd.DataFrame) -> pd.DataFrame:
        """Compute causal forward-filtered state probabilities ``P(S_t = k | x_{0..t})``.

        Returns DataFrame indexed by ``obs_df.index`` with columns ``prob_state_0 .. K-1`` and
        ``state`` (argmax filtered state).
        """
        missing = set(self.feature_names) - set(obs_df.columns)
        if missing:
            raise ValueError(f"Missing regime observation columns: {sorted(missing)}")

        clean = obs_df.loc[:, list(self.feature_names)].dropna().astype("float64")
        if clean.empty:
            cols = [f"prob_state_{k}" for k in range(self.n_states)] + ["state"]
            return pd.DataFrame(columns=cols, index=clean.index)

        x_std = self._standardize(clean.to_numpy(dtype=np.float64))
        log_b = _log_gaussian_diag(x_std, self.means, self.covars)

        # Forward algorithm ONLY - never backward smoothing or Viterbi!
        probs, _, _, _ = _forward_scaled_pass(
            log_b,
            np.clip(self.startprob, 1e-12, 1.0),
            np.clip(self.transmat, 1e-12, 1.0),
        )
        # Re-normalize defensively for exact sum-to-1 float64 precision
        probs = probs / np.sum(probs, axis=1, keepdims=True)
        states = np.argmax(probs, axis=1).astype(np.int64)

        data: dict[str, Any] = {f"prob_state_{k}": probs[:, k] for k in range(self.n_states)}
        data["state"] = states
        out = pd.DataFrame(data, index=clean.index)
        for k in range(self.n_states):
            out[f"prob_state_{k}"] = out[f"prob_state_{k}"].astype("float64")
        out["state"] = out["state"].astype("int64")
        return out

    def state_summary_unscaled(self) -> pd.DataFrame:
        """Return human-readable unscaled state means, stds, and self-transition persistence."""
        unscaled_means = self.means * self.scaler_std[None, :] + self.scaler_mean[None, :]
        unscaled_stds = np.sqrt(self.covars) * self.scaler_std[None, :]
        rows = []
        for k in range(self.n_states):
            row: dict[str, Any] = {
                "state": k,
                "persistence": float(self.transmat[k, k]),
                "start_prob": float(self.startprob[k]),
            }
            for d, fname in enumerate(self.feature_names):
                row[f"mean_{fname}"] = float(unscaled_means[k, d])
                row[f"std_{fname}"] = float(unscaled_stds[k, d])
            rows.append(row)
        return pd.DataFrame(rows)


def fit_gaussian_hmm(
    obs_train: pd.DataFrame,
    *,
    n_states: int = 3,
    n_iter: int = 120,
    tol: float = 1e-5,
    covar_floor: float = 1e-3,
    n_init: int = 5,
    seed: int = 42,
) -> GaussianHMMModel:
    """Fit a diagonal Gaussian HMM via multi-start Baum-Welch EM on ``obs_train``."""
    if n_states < 2:
        raise ValueError(f"n_states must be >= 2, got {n_states!r}")

    clean = obs_train.dropna().astype("float64")
    if len(clean) < n_states * 10:
        raise ValueError(f"Need at least {n_states * 10} observations, got {len(clean)}")

    feature_names = tuple(str(c) for c in clean.columns)
    x_raw = clean.to_numpy(dtype=np.float64)
    n_obs, n_dim = x_raw.shape

    scaler_mean = np.mean(x_raw, axis=0)
    scaler_std = np.std(x_raw, axis=0, ddof=0)
    scaler_std = np.where(scaler_std > 1e-8, scaler_std, 1.0)
    x = (x_raw - scaler_mean) / scaler_std

    rng = np.random.default_rng(seed)
    best_ll = -np.inf
    best_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    # Sort axis for initial quantile seeding (use spy_rvol_20 if available, else col 0)
    vol_col = feature_names.index("spy_rvol_20") if "spy_rvol_20" in feature_names else 0
    order_idx = np.argsort(x[:, vol_col])

    for init_i in range(max(1, n_init)):
        # Quantile-based means + small jitter for deterministic multi-start exploration
        chunks = np.array_split(order_idx, n_states)
        means = np.vstack([np.mean(x[ch], axis=0) for ch in chunks])
        if init_i > 0:
            means = means + rng.normal(0.0, 0.25, size=means.shape)
        covars = np.vstack([np.maximum(np.var(x[ch], axis=0), covar_floor) for ch in chunks])
        startprob = np.full(n_states, 1.0 / n_states, dtype=np.float64)
        # Persistent initial transition matrix (0.90 diagonal)
        transmat = np.full((n_states, n_states), 0.10 / (n_states - 1), dtype=np.float64)
        np.fill_diagonal(transmat, 0.90)

        prev_ll = -np.inf
        for _ in range(n_iter):
            log_b = _log_gaussian_diag(x, means, covars)
            sp = np.clip(startprob, 1e-12, 1.0)
            tm = np.clip(transmat, 1e-12, 1.0)

            alpha, c_scale, b_scaled, ll = _forward_scaled_pass(log_b, sp, tm)
            beta = _backward_scaled_pass(b_scaled, tm, c_scale)

            # Posterior gamma_t(k) = P(S_t = k | x_{0..T-1}) (training M-step only!)
            gamma = alpha * beta
            gamma_row = np.sum(gamma, axis=1, keepdims=True)
            gamma = gamma / np.where(gamma_row > 0.0, gamma_row, 1.0)

            # Vectorized expected transition counts xi_sum(i, j)
            rhs = (b_scaled[1:] * beta[1:]) / c_scale[1:, None]
            xi_sum = (alpha[:-1].T @ rhs) * tm

            # M-step with small Dirichlet floor so probabilities never degenerate to 0
            startprob = (gamma[0] + 1e-4) / float(np.sum(gamma[0]) + 1e-4 * n_states)
            trans_num = xi_sum + 1e-4
            transmat = trans_num / np.sum(trans_num, axis=1, keepdims=True)

            gamma_sum = np.sum(gamma, axis=0)  # (K,)
            safe_g = np.maximum(gamma_sum, 1e-8)
            means = (gamma.T @ x) / safe_g[:, None]
            diff = x[:, None, :] - means[None, :, :]
            covars = np.sum(gamma[:, :, None] * (diff * diff), axis=0) / safe_g[:, None]
            covars = np.maximum(covars, covar_floor)

            if abs(ll - prev_ll) < tol:
                break
            prev_ll = ll

        # Evaluate exact final log-likelihood
        log_b = _log_gaussian_diag(x, means, covars)
        _, _, _, final_ll = _forward_scaled_pass(
            log_b,
            np.clip(startprob, 1e-12, 1.0),
            np.clip(transmat, 1e-12, 1.0),
        )
        if final_ll > best_ll:
            best_ll = final_ll
            best_params = (startprob.copy(), transmat.copy(), means.copy(), covars.copy())

    assert best_params is not None
    startprob, transmat, means, covars = best_params

    # Canonical state permutation: sort by ascending mean volatility (state 0 = calm)
    perm = np.argsort(means[:, vol_col])
    startprob = startprob[perm]
    transmat = transmat[np.ix_(perm, perm)]
    means = means[perm]
    covars = covars[perm]

    # Exact diagonal Gaussian HMM free parameter count & BIC
    n_params = (n_states - 1) + n_states * (n_states - 1) + 2 * n_states * n_dim
    bic = -2.0 * best_ll + float(n_params) * math.log(float(n_obs))

    return GaussianHMMModel(
        n_states=n_states,
        feature_names=feature_names,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
        startprob=startprob,
        transmat=transmat,
        means=means,
        covars=covars,
        train_log_likelihood=float(best_ll),
        train_bic=float(bic),
        n_train_obs=n_obs,
    )


def select_gaussian_hmm_by_bic(
    obs_train: pd.DataFrame,
    *,
    candidate_states: Sequence[int] = (3, 4),
    seed: int = 42,
) -> tuple[GaussianHMMModel, list[dict[str, float]]]:
    """Fit candidate Gaussian HMMs (default 3 & 4 states) and select the lowest BIC model."""
    models: list[GaussianHMMModel] = []
    comparison: list[dict[str, float]] = []
    for k in candidate_states:
        m = fit_gaussian_hmm(obs_train, n_states=int(k), seed=seed)
        models.append(m)
        comparison.append(
            {
                "n_states": float(k),
                "log_likelihood": m.train_log_likelihood,
                "bic": m.train_bic,
                "n_obs": float(m.n_train_obs),
            }
        )
    winner = min(models, key=lambda m: m.train_bic)
    return winner, comparison


def learn_regime_strategy_weights(
    filtered_probs_train: pd.DataFrame,
    strategy_returns_train: Mapping[str, pd.Series[float]],
    *,
    min_mult: float = 0.5,
    max_mult: float = 1.5,
    shrinkage: float = 0.5,
) -> dict[int, dict[str, float]]:
    """Learn per-state strategy multiplier weights from training returns.

    Computes probability-weighted regime-conditional Sharpe ratios per ``(state, strategy)``,
    applies shrinkage toward neutral ``1.0``, and bounds multipliers in ``[min_mult, max_mult]``
    with mean ``1.0`` per state.
    """
    prob_cols = sorted(c for c in filtered_probs_train.columns if c.startswith("prob_state_"))
    if not prob_cols:
        raise ValueError("filtered_probs_train must contain 'prob_state_<k>' columns")
    n_states = len(prob_cols)
    strategy_names = sorted(strategy_returns_train.keys())
    if not strategy_names:
        raise ValueError("strategy_returns_train must be non-empty")

    ret_df = pd.concat(
        [strategy_returns_train[s].rename(s).astype("float64") for s in strategy_names],
        axis=1,
    ).sort_index()
    common_idx = filtered_probs_train.index.intersection(ret_df.index)
    if len(common_idx) < 20:
        return {k: {s: 1.0 for s in strategy_names} for k in range(n_states)}

    p_mat = filtered_probs_train.loc[common_idx, prob_cols].to_numpy(dtype=np.float64)
    r_mat = ret_df.loc[common_idx, strategy_names].fillna(0.0).to_numpy(dtype=np.float64)

    out: dict[int, dict[str, float]] = {}
    for k in range(n_states):
        w_t = p_mat[:, k]
        w_sum = float(np.sum(w_t))
        if w_sum < 10.0:
            out[k] = {s: 1.0 for s in strategy_names}
            continue

        sharpes = np.zeros(len(strategy_names), dtype=np.float64)
        for j in range(len(strategy_names)):
            r_j = r_mat[:, j]
            mu = float(np.sum(w_t * r_j) / w_sum)
            var = float(np.sum(w_t * (r_j - mu) ** 2) / w_sum)
            sd = math.sqrt(max(var, 0.0))
            sharpes[j] = (mu / sd) * math.sqrt(TRADING_DAYS_PER_YEAR) if sd > 1e-8 else 0.0

        # Smooth rank/softmax tilt shrunk toward neutral 1.0 so small-sample noise stays bounded
        centered = np.clip(sharpes - float(np.mean(sharpes)), -2.0, 2.0)
        raw_mult = np.exp(0.35 * centered)
        raw_mult = raw_mult / float(np.mean(raw_mult))
        blended = (1.0 - shrinkage) * raw_mult + shrinkage * 1.0
        clipped = np.clip(blended, min_mult, max_mult)
        clipped = clipped / float(np.mean(clipped))
        out[k] = {
            strategy_names[j]: round(float(clipped[j]), 4) for j in range(len(strategy_names))
        }
    return out


def compute_regime_weight_series(
    filtered_probs: pd.DataFrame,
    state_strategy_weights: Mapping[int, Mapping[str, float]],
) -> pd.DataFrame:
    """Compute causal ``(ts x strategy)`` regime multiplier series for combiner.

    Row ``t`` equals ``sum_k P(S_t = k | x_{0..t}) * W[k, strategy]``.
    """
    prob_cols = sorted(c for c in filtered_probs.columns if c.startswith("prob_state_"))
    n_states = len(prob_cols)
    all_strats = sorted({s for m in state_strategy_weights.values() for s in m})
    if not all_strats or filtered_probs.empty:
        return pd.DataFrame(index=filtered_probs.index, columns=all_strats, dtype="float64")

    p_mat = filtered_probs[prob_cols].to_numpy(dtype=np.float64)
    w_mat = np.ones((n_states, len(all_strats)), dtype=np.float64)
    for k in range(n_states):
        row_map = state_strategy_weights.get(k, {})
        for j, s in enumerate(all_strats):
            w_mat[k, j] = float(row_map.get(s, 1.0))

    mult_mat = p_mat @ w_mat
    return pd.DataFrame(mult_mat, index=filtered_probs.index, columns=all_strats, dtype="float64")


class HMMRegimePyfuncModel(PythonModel):
    """MLflow PyFunc wrapper for ``hmm_regime`` forward-only filtering and regime weights."""

    def __init__(
        self,
        hmm_model: GaussianHMMModel,
        *,
        state_strategy_weights: Mapping[int, Mapping[str, float]] | None = None,
        feature_set_version: int = 1,
    ) -> None:
        self.hmm_model = hmm_model
        self.state_strategy_weights = {
            int(k): {str(s): float(v) for s, v in m.items()}
            for k, m in (state_strategy_weights or {}).items()
        }
        self.feature_set_version = int(feature_set_version)

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Compute forward-only filtered state probabilities from observations."""
        del context, params
        return self.hmm_model.filter_probabilities(model_input)


def persist_filtered_regimes(
    engine: Engine,
    filtered_probs: pd.DataFrame,
    *,
    model_version: str,
) -> int:
    """Idempotently persist filtered HMM state probabilities into the ``regimes`` table."""
    prob_cols = sorted(c for c in filtered_probs.columns if c.startswith("prob_state_"))
    records: list[RegimeRecord] = []
    ts_list = pd.DatetimeIndex(filtered_probs.index).tolist()
    prob_arr = filtered_probs[prob_cols].to_numpy(dtype=np.float64)
    state_arr = filtered_probs["state"].to_numpy(dtype=np.int64)
    for i, ts_val in enumerate(ts_list):
        probs_dict = {str(k): float(prob_arr[i, k]) for k in range(len(prob_cols))}
        records.append(
            RegimeRecord(
                ts=pd.Timestamp(ts_val).to_pydatetime(),
                model_version=str(model_version),
                probs=probs_dict,
                state=int(state_arr[i]),
            )
        )
    if not records:
        return 0
    factory = create_session_factory(engine)
    with session_scope(factory) as session:
        return upsert_regimes(session, records)


def train_and_register_hmm_regime(
    engine: Engine,
    *,
    start: date,
    end: date,
    tracking_uri: str,
    model_card_path: Path,
    feature_set_version: int = 1,
    seed: int = 42,
    promote_alias: str = "production",
) -> dict[str, Any]:
    """Fit Gaussian HMM on pre-holdout bars, persist ``regimes``, and register in MLflow."""
    from datetime import UTC, datetime

    from engine.backtest.daily import run_daily_backtest
    from engine.costs import CostModel
    from engine.feature_store import load_adjusted_bars, load_universe_sector_maps
    from engine.strategies import get_strategy
    from engine.strategies._helpers import load_etf_symbols
    from features.feature_set import build_feature_set

    start_dt = datetime(start.year, start.month, start.day, 0, 0, tzinfo=UTC)
    end_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=UTC)
    bars = load_adjusted_bars(engine, start=start_dt, end=end_dt)
    sector_map, sector_etf_map = load_universe_sector_maps()
    feats = build_feature_set(
        bars,
        version=feature_set_version,
        sector_map=sector_map,
        sector_etf_map=sector_etf_map,
    )
    etf_syms = load_etf_symbols()

    obs = build_regime_observations(bars, exclude_symbols=sorted(etf_syms))
    winner, bic_comparison = select_gaussian_hmm_by_bic(obs, candidate_states=(3, 4), seed=seed)
    filtered = winner.filter_probabilities(obs)

    # Learn training-only strategy regime weights across the 5 rule-based strategies
    cm = CostModel.from_yaml()
    strat_names = [
        "trend_ma_adx",
        "xs_momentum",
        "bb_rsi2_meanrev",
        "donchian_turtle",
        "pairs_kalman",
    ]
    strat_returns: dict[str, pd.Series[float]] = {}
    for s_name in strat_names:
        strat_obj: Any = get_strategy(s_name)
        w = strat_obj.target_weights(bars, feats)
        rm = strat_obj.rebalance_mask(bars, feats) if hasattr(strat_obj, "rebalance_mask") else None
        bt = run_daily_backtest(bars, w, cost_model=cm, initial_equity=100_000.0, rebalance_mask=rm)
        strat_returns[s_name] = bt.returns_net

    state_weights = learn_regime_strategy_weights(filtered, strat_returns)
    py_model = HMMRegimePyfuncModel(
        winner,
        state_strategy_weights=state_weights,
        feature_set_version=feature_set_version,
    )

    metrics_dict: dict[str, float] = {
        "selected_n_states": float(winner.n_states),
        "train_log_likelihood": winner.train_log_likelihood,
        "train_bic": winner.train_bic,
        "n_train_obs": float(winner.n_train_obs),
    }
    for comp in bic_comparison:
        k_int = int(comp["n_states"])
        metrics_dict[f"bic_{k_int}_states"] = comp["bic"]
        metrics_dict[f"ll_{k_int}_states"] = comp["log_likelihood"]

    logged: LoggedModelInfo = log_model_with_metadata(
        py_model,
        feature_set_version=feature_set_version,
        train_range=(start, end),
        metrics=metrics_dict,
        model_card_path=model_card_path,
        model_name="hmm_regime",
        registered_model_name="hmm_regime",
        params={
            "n_states": winner.n_states,
            "candidate_states": "3,4",
            "vol_window": 20,
            "breadth_sma": 50,
            "seed": seed,
        },
        experiment_name="hmm-regime",
        tracking_uri=tracking_uri,
        promote_alias=promote_alias,
    )

    model_ver = f"hmm_regime_v{logged.model_version or '1'}"
    rows_stored = persist_filtered_regimes(engine, filtered, model_version=model_ver)

    logger.info(
        "hmm_regime_trained_and_persisted",
        n_states=winner.n_states,
        bic=winner.train_bic,
        rows_stored=rows_stored,
        model_version=model_ver,
    )
    return {
        "logged": logged,
        "model_version": model_ver,
        "rows_stored": rows_stored,
        "n_states": winner.n_states,
        "bic_comparison": bic_comparison,
        "state_summary": winner.state_summary_unscaled().to_dict(orient="records"),
        "state_strategy_weights": state_weights,
    }
