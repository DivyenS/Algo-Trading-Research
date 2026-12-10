"""Strategy 5: Cointegrated pairs trading with Kalman filter hedge ratio."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from engine.strategies._helpers import (
    is_month_end_trading_day,
    load_pair_candidates,
    load_sector_stock_groups,
    load_strategy_config,
    normalize_bars_multiindex,
    pivot_bars_ohlc,
    wide_to_signals,
)
from engine.strategies.base import register_strategy


def estimate_ou_half_life(spread: np.ndarray) -> float:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life (in bars) via AR(1) OLS.

    Fits ``delta_s_t = lambda * s_{t-1} + c + eps_t``; returns ``-ln(2) / lambda`` when
    ``lambda < 0``, else ``+inf`` (non-mean-reverting).
    """
    clean = spread[np.isfinite(spread)]
    if len(clean) < 10:
        return float("inf")
    lag = clean[:-1]
    diff = np.diff(clean)
    if float(np.std(lag)) <= 1e-12:
        return float("inf")

    design = np.column_stack([lag, np.ones_like(lag)])
    coef, _, _, _ = np.linalg.lstsq(design, diff, rcond=None)
    lam = float(coef[0])
    if not math.isfinite(lam) or lam >= 0.0:
        return float("inf")
    return float(-math.log(2.0) / lam)


def check_pair_cointegration(
    log_y: np.ndarray,
    log_x: np.ndarray,
) -> tuple[float, float]:
    """Run Engle-Granger cointegration test and estimate OLS-residual OU half-life.

    Returns ``(pvalue, half_life_days)``. Uses only the passed historical arrays.
    """
    valid = np.isfinite(log_y) & np.isfinite(log_x)
    y = log_y[valid]
    x = log_x[valid]
    if len(y) < 30 or float(np.std(y)) <= 1e-12 or float(np.std(x)) <= 1e-12:
        return 1.0, float("inf")

    try:
        _, pvalue, _ = coint(y, x)
        pval = float(pvalue) if math.isfinite(float(pvalue)) else 1.0
    except Exception:
        return 1.0, float("inf")

    # OLS residual for OU half-life
    design = np.column_stack([x, np.ones_like(x)])
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - (coef[0] * x + coef[1])
    hl = estimate_ou_half_life(resid)
    return pval, hl


def run_kalman_hedge_filter(
    log_y: np.ndarray,
    log_x: np.ndarray,
    *,
    delta: float = 1e-4,
    obs_var: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal 2-state Kalman filter tracking ``theta_t = [beta_t, alpha_t]``.

    Observation model: ``log_y_t = beta_t * log_x_t + alpha_t + v_t``.
    Returns ``(betas, alphas, spreads)`` where ``spreads[t]`` is the one-step-ahead
    innovation ``log_y_t - (beta_{t|t-1} * log_x_t + alpha_{t|t-1})``.
    """
    n = len(log_y)
    betas = np.full(n, np.nan, dtype="float64")
    alphas = np.full(n, np.nan, dtype="float64")
    spreads = np.full(n, np.nan, dtype="float64")

    q_mat = (delta / (1.0 - delta)) * np.eye(2, dtype="float64")
    theta = np.zeros(2, dtype="float64")
    p_mat = np.eye(2, dtype="float64")
    initialized = False

    for t in range(n):
        yt = float(log_y[t])
        xt = float(log_x[t])
        if not (math.isfinite(yt) and math.isfinite(xt)):
            continue

        if not initialized:
            # First valid observation initializes intercept without emitting a spurious shock
            theta = np.array([1.0, yt - xt], dtype="float64")
            p_mat = np.eye(2, dtype="float64")
            betas[t] = theta[0]
            alphas[t] = theta[1]
            spreads[t] = 0.0
            initialized = True
            continue

        # Predict step
        p_pred = p_mat + q_mat
        h_vec = np.array([xt, 1.0], dtype="float64")
        y_pred = float(np.dot(h_vec, theta))
        err = yt - y_pred

        # Update step
        s_var = float(h_vec @ p_pred @ h_vec) + obs_var
        k_gain = (p_pred @ h_vec) / s_var
        theta = theta + k_gain * err
        p_mat = p_pred - np.outer(k_gain, h_vec) @ p_pred

        betas[t] = theta[0]
        alphas[t] = theta[1]
        spreads[t] = err

    return betas, alphas, spreads


@dataclass(frozen=True, slots=True)
class PairsKalmanDiagnostics:
    """Audit diagnostics for ``pairs_kalman`` (used in report & DSR trial count)."""

    pairs_tested: tuple[tuple[str, str], ...]
    n_pairs_tested: int
    monthly_retests: int
    passing_pair_months: dict[str, int]
    active_trade_days: dict[str, int]


@dataclass(frozen=True, slots=True)
class PairsKalmanStrategy:
    """Cointegrated statistical arbitrage strategy with Kalman hedge ratio.

    - Monthly (XNYS month-end): Engle-Granger cointegration test over trailing 252 trading
      days (``p < 0.05``) + OU half-life filter (``5 <= half_life <= 60`` days).
    - Causal 2-state Kalman filter ``[beta, alpha]`` on log-prices.
    - Spread z-score over rolling ``round(2 * half_life)`` window.
    - Enter ``|z| > 2.0``, exit ``|z| < 0.5``, stop ``|z| > 3.5`` or failed monthly re-test.
    - Dollar-neutral legs (net exposure identically 0.0).
    """

    name: str = "pairs_kalman"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    pair_candidates: tuple[tuple[str, str], ...] = ()
    sector_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    pair_discovery: bool = False
    coint_lookback_days: int = 252
    coint_pvalue_max: float = 0.05
    half_life_min_days: float = 5.0
    half_life_max_days: float = 60.0
    z_entry: float = 2.0
    z_exit: float = 0.5
    z_stop: float = 3.5
    kalman_delta: float = 1e-4
    kalman_obs_var: float = 1e-3
    pair_gross_weight: float = 0.25
    max_gross: float = 1.0
    rebalance_mode: Literal["always", "entry_exit"] = "entry_exit"

    @classmethod
    def from_yaml(cls, *, config_dir: Path | None = None) -> PairsKalmanStrategy:
        """Instantiate from ``config/strategies.yaml`` and ``config/universe.yaml``."""
        cfg = load_strategy_config("pairs_kalman", config_dir=config_dir)
        pairs = tuple(load_pair_candidates(config_dir=config_dir))
        sectors = tuple(
            (sec, tuple(syms))
            for sec, syms in load_sector_stock_groups(config_dir=config_dir).items()
        )
        return cls(
            version=str(cfg.get("version", "1.0")),
            pair_candidates=pairs,
            sector_groups=sectors,
            pair_discovery=bool(cfg.get("pair_discovery", False)),
            coint_lookback_days=int(cfg.get("coint_lookback_days", 252)),
            coint_pvalue_max=float(cfg.get("coint_pvalue_max", 0.05)),
            half_life_min_days=float(cfg.get("half_life_min_days", 5.0)),
            half_life_max_days=float(cfg.get("half_life_max_days", 60.0)),
            z_entry=float(cfg.get("z_entry", 2.0)),
            z_exit=float(cfg.get("z_exit", 0.5)),
            z_stop=float(cfg.get("z_stop", 3.5)),
        )

    def required_features(self) -> list[str]:
        """Pairs strategy computes Kalman spreads and cointegration directly from close prices."""
        return []

    def resolve_candidate_pairs(self, available_symbols: Sequence[str]) -> list[tuple[str, str]]:
        """Return deduplicated candidate pairs where both legs exist in ``available_symbols``."""
        avail = {s.strip().upper() for s in available_symbols}
        seen: set[frozenset[str]] = set()
        resolved: list[tuple[str, str]] = []

        def _add(a: str, b: str) -> None:
            ua, ub = a.strip().upper(), b.strip().upper()
            if ua == ub or ua not in avail or ub not in avail:
                return
            key = frozenset((ua, ub))
            if key not in seen:
                seen.add(key)
                resolved.append((ua, ub))

        for a, b in self.pair_candidates:
            _add(a, b)

        if self.pair_discovery:
            for _, syms in self.sector_groups:
                for a, b in itertools.combinations(syms, 2):
                    _add(a, b)

        return resolved

    def compute_weights_and_diagnostics(
        self, bars: pd.DataFrame
    ) -> tuple[pd.DataFrame, PairsKalmanDiagnostics]:
        """Compute dollar-neutral wide ``(ts x symbol)`` weights plus audit diagnostics."""
        bars_norm = normalize_bars_multiindex(bars)
        _, _, _, close_w = pivot_bars_ohlc(bars_norm)
        if close_w.empty:
            empty_diag = PairsKalmanDiagnostics(
                pairs_tested=(),
                n_pairs_tested=0,
                monthly_retests=0,
                passing_pair_months={},
                active_trade_days={},
            )
            return close_w, empty_diag

        timestamps = pd.DatetimeIndex(close_w.index)
        symbols = list(close_w.columns)
        sym_to_idx = {s: i for i, s in enumerate(symbols)}
        pairs = self.resolve_candidate_pairs(symbols)

        n_bars = len(timestamps)
        n_syms = len(symbols)
        weights_arr = np.zeros((n_bars, n_syms), dtype="float64")

        retest_mask = np.array([is_month_end_trading_day(ts) for ts in timestamps], dtype=bool)
        monthly_retests = int(np.sum(retest_mask))
        passing_counts: dict[str, int] = {f"{a}/{b}": 0 for a, b in pairs}
        active_days: dict[str, int] = {f"{a}/{b}": 0 for a, b in pairs}

        if not pairs:
            diag = PairsKalmanDiagnostics(
                pairs_tested=(),
                n_pairs_tested=0,
                monthly_retests=monthly_retests,
                passing_pair_months={},
                active_trade_days={},
            )
            return pd.DataFrame(
                weights_arr, index=timestamps, columns=symbols, dtype="float64"
            ), diag

        close_arr = close_w.to_numpy(dtype="float64")
        # Single-pair uses 0.50/-0.50 dollar-neutral legs; multi-pair uses pair_gross_weight
        per_pair_gross = self.max_gross if len(pairs) == 1 else self.pair_gross_weight
        leg_w = 0.5 * per_pair_gross

        for sym_y, sym_x in pairs:
            pair_label = f"{sym_y}/{sym_x}"
            iy = sym_to_idx[sym_y]
            ix = sym_to_idx[sym_x]

            py = close_arr[:, iy]
            px = close_arr[:, ix]
            valid_both = np.isfinite(py) & np.isfinite(px) & (py > 0.0) & (px > 0.0)
            log_y = np.where(valid_both, np.log(np.where(valid_both, py, 1.0)), np.nan)
            log_x = np.where(valid_both, np.log(np.where(valid_both, px, 1.0)), np.nan)

            _, _, spreads = run_kalman_hedge_filter(
                log_y,
                log_x,
                delta=self.kalman_delta,
                obs_var=self.kalman_obs_var,
            )

            pair_active = False
            z_window = 20
            pos = 0  # +1 long Y / short X; -1 short Y / long X
            stopped_cooldown = False

            for t in range(n_bars):
                if not valid_both[t]:
                    pos = 0
                    continue

                # Monthly Engle-Granger cointegration & OU half-life re-test (strictly <= t)
                if retest_mask[t]:
                    # Collect trailing coint_lookback_days valid overlapping observations up to t
                    hist_y = log_y[: t + 1]
                    hist_x = log_x[: t + 1]
                    hist_valid = np.isfinite(hist_y) & np.isfinite(hist_x)
                    if int(np.sum(hist_valid)) >= self.coint_lookback_days:
                        win_y = hist_y[hist_valid][-self.coint_lookback_days :]
                        win_x = hist_x[hist_valid][-self.coint_lookback_days :]
                        pval, hl = check_pair_cointegration(win_y, win_x)
                        if (
                            pval < self.coint_pvalue_max
                            and self.half_life_min_days <= hl <= self.half_life_max_days
                        ):
                            pair_active = True
                            z_window = max(5, round(2.0 * hl))
                            passing_counts[pair_label] += 1
                            stopped_cooldown = False
                        else:
                            pair_active = False
                            pos = 0
                            stopped_cooldown = False
                    else:
                        pair_active = False
                        pos = 0

                if not pair_active:
                    pos = 0
                    continue

                # Compute causal rolling z-score over last z_window valid spreads <= t
                spread_hist = spreads[: t + 1]
                valid_sp = spread_hist[np.isfinite(spread_hist)]
                if len(valid_sp) < z_window:
                    pos = 0
                    continue

                win_sp = valid_sp[-z_window:]
                mu = float(np.mean(win_sp))
                sigma = float(np.std(win_sp, ddof=1))
                if not math.isfinite(sigma) or sigma <= 1e-12:
                    continue
                z = (float(spreads[t]) - mu) / sigma

                if stopped_cooldown and abs(z) < self.z_exit:
                    stopped_cooldown = False

                if pos == 0:
                    if not stopped_cooldown:
                        if z > self.z_entry and z <= self.z_stop:
                            pos = -1  # spread high -> short Y, long X
                        elif z < -self.z_entry and z >= -self.z_stop:
                            pos = 1  # spread low -> long Y, short X
                else:
                    if abs(z) > self.z_stop:
                        pos = 0
                        stopped_cooldown = True
                    elif abs(z) < self.z_exit:
                        pos = 0

                if pos != 0:
                    active_days[pair_label] += 1
                    weights_arr[t, iy] += float(pos) * leg_w
                    weights_arr[t, ix] -= float(pos) * leg_w

        # Scale down gross exposure proportionally if multiple active pairs exceed max_gross;
        # proportional scaling preserves exact dollar neutrality (sum(w) == 0).
        gross = np.sum(np.abs(weights_arr), axis=1, keepdims=True)
        scale = np.where(
            gross > self.max_gross, self.max_gross / np.where(gross > 0.0, gross, 1.0), 1.0
        )
        weights_arr = weights_arr * scale

        weights_df = pd.DataFrame(weights_arr, index=timestamps, columns=symbols, dtype="float64")
        diag = PairsKalmanDiagnostics(
            pairs_tested=tuple(pairs),
            n_pairs_tested=len(pairs),
            monthly_retests=monthly_retests,
            passing_pair_months=passing_counts,
            active_trade_days=active_days,
        )
        return weights_df, diag

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Emit point-in-time ``[symbol, ts, side, strength]`` signals."""
        del feats
        weights_w, _ = self.compute_weights_and_diagnostics(bars)
        if weights_w.empty:
            return wide_to_signals(weights_w, weights_w)
        arr = weights_w.to_numpy(dtype="float64")
        side_arr = np.where(arr > 1e-12, 1, np.where(arr < -1e-12, -1, 0)).astype("int8")
        side_w = pd.DataFrame(
            side_arr, index=weights_w.index, columns=weights_w.columns, dtype="int8"
        )
        strength_w = weights_w.abs()
        return wide_to_signals(side_w, strength_w)

    def target_weights(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Return dollar-neutral wide ``(ts x symbol)`` portfolio weights."""
        del feats
        weights_w, _ = self.compute_weights_and_diagnostics(bars)
        return weights_w


register_strategy(PairsKalmanStrategy.from_yaml(), overwrite=True)
