"""Performance metrics and Bailey & López de Prado Deflated Sharpe Ratio."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from engine.backtest.types import BacktestOutput

EULER_GAMMA: float = 0.5772156649015329
TRADING_DAYS_PER_YEAR: int = 252


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating,)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def compute_cagr(equity: pd.Series, *, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compute Compound Annual Growth Rate from an equity curve."""
    clean = equity.dropna().astype("float64")
    if len(clean) < 2:
        return 0.0
    start_val = float(clean.iloc[0])
    end_val = float(clean.iloc[-1])
    n_periods = len(clean) - 1
    if start_val <= 0.0 or end_val <= 0.0 or n_periods <= 0:
        return -1.0 if end_val <= 0.0 and start_val > 0.0 else 0.0
    years = float(n_periods) / float(periods_per_year)
    return float((end_val / start_val) ** (1.0 / years) - 1.0)


def compute_annualised_volatility(
    returns: pd.Series, *, periods_per_year: int = TRADING_DAYS_PER_YEAR
) -> float:
    """Compute annualised sample volatility (``ddof=1``)."""
    clean = returns.dropna().to_numpy(dtype="float64")
    if len(clean) < 2:
        return 0.0
    return float(np.std(clean, ddof=1) * math.sqrt(float(periods_per_year)))


def compute_sharpe(
    returns: pd.Series,
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualised Sharpe ratio."""
    clean = returns.dropna().to_numpy(dtype="float64")
    if len(clean) < 2:
        return 0.0
    excess = clean - (risk_free_rate / float(periods_per_year))
    std = float(np.std(excess, ddof=1))
    if std <= 0.0 or not math.isfinite(std):
        return 0.0
    return float(np.mean(excess) / std * math.sqrt(float(periods_per_year)))


def compute_sortino(
    returns: pd.Series,
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualised Sortino ratio using target-0 RMS downside deviation."""
    clean = returns.dropna().to_numpy(dtype="float64")
    if len(clean) < 2:
        return 0.0
    excess = clean - (risk_free_rate / float(periods_per_year))
    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside * downside)))
    if downside_dev <= 0.0 or not math.isfinite(downside_dev):
        return 0.0
    return float(np.mean(excess) / downside_dev * math.sqrt(float(periods_per_year)))


def compute_max_drawdown_and_duration(equity: pd.Series) -> tuple[float, int]:
    """Return ``(max_drawdown, max_drawdown_duration_bars)``.

    ``max_drawdown`` is non-positive (e.g. ``-0.25`` for a 25% peak-to-trough drop).
    ``max_drawdown_duration`` is the longest underwater streak in bars before regaining peak.
    """
    clean = equity.dropna().to_numpy(dtype="float64")
    if len(clean) < 2:
        return 0.0, 0

    peak = float(clean[0])
    max_dd = 0.0
    cur_dur = 0
    max_dur = 0

    for val in clean[1:]:
        v = float(val)
        if v >= peak:
            peak = v
            cur_dur = 0
        else:
            if peak > 0.0:
                dd = v / peak - 1.0
                if dd < max_dd:
                    max_dd = dd
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur

    return float(max_dd), int(max_dur)


def compute_beta_to_spy(strategy_returns: pd.Series, spy_returns: pd.Series | None) -> float | None:
    """Compute OLS beta ``Cov(r_strat, r_spy) / Var(r_spy)`` on aligned timestamps."""
    if spy_returns is None or strategy_returns.empty or spy_returns.empty:
        return None
    aligned = pd.concat(
        [strategy_returns.rename("strat"), spy_returns.rename("spy")], axis=1, join="inner"
    ).dropna()
    if len(aligned) < 2:
        return None
    x = aligned["spy"].to_numpy(dtype="float64")
    y = aligned["strat"].to_numpy(dtype="float64")
    var_x = float(np.var(x, ddof=1))
    if var_x <= 0.0 or not math.isfinite(var_x):
        return None
    cov_xy = float(np.cov(x, y, ddof=1)[0, 1])
    return cov_xy / var_x


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum periodic Sharpe across ``n_trials`` independent trials.

    Implements the False Strategy Theorem approximation from Bailey & López de Prado (2014):
    ``E[max Z] ~= (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N*e))``.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}")
    if sr_variance < 0.0 or not math.isfinite(sr_variance):
        raise ValueError(f"sr_variance must be finite and >= 0, got {sr_variance!r}")
    if n_trials == 1 or sr_variance == 0.0:
        return 0.0

    n = float(n_trials)
    z1 = float(stats.norm.ppf(1.0 - 1.0 / n))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (n * math.e)))
    expected_max_z = (1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2
    return math.sqrt(sr_variance) * expected_max_z


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    *,
    benchmark_sr: float = 0.0,
) -> float:
    """Compute the Probabilistic Sharpe Ratio ``PSR(SR*)`` on periodic returns.

    Accounts for sample length, skewness, and kurtosis (Bailey & López de Prado, 2012/2014).
    ``benchmark_sr`` is a periodic (non-annualised) Sharpe threshold.
    """
    arr = returns.dropna().to_numpy(dtype="float64")
    t_len = len(arr)
    if t_len < 3:
        return 0.0

    std = float(np.std(arr, ddof=1))
    if std <= 0.0 or not math.isfinite(std):
        mean = float(np.mean(arr))
        if mean > benchmark_sr:
            return 1.0
        if mean < benchmark_sr:
            return 0.0
        return 0.5

    sr_hat = float(np.mean(arr)) / std
    skew = float(stats.skew(arr, bias=True))
    kurt = float(stats.kurtosis(arr, fisher=False, bias=True))  # non-excess (normal = 3.0)

    denom_num = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat * sr_hat)
    denom = math.sqrt(max(denom_num, 1e-12) / float(t_len - 1))
    z_score = (sr_hat - benchmark_sr) / denom
    return float(stats.norm.cdf(z_score))


def deflated_sharpe_ratio(
    returns: pd.Series,
    *,
    n_trials: int = 1,
    sr_variance: float | None = None,
) -> float:
    """Compute the Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    Corrects the observed Sharpe ratio for non-normality (skewness & kurtosis), finite
    sample length, and multiple testing across ``n_trials`` independent strategy trials.

    When ``sr_variance`` (variance of periodic Sharpe ratios across trials) is not given,
    defaults to the theoretical null sampling variance ``1 / (T - 1)``.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}")
    arr = returns.dropna().to_numpy(dtype="float64")
    t_len = len(arr)
    if t_len < 3:
        return 0.0

    var_sr = (1.0 / float(t_len - 1)) if sr_variance is None else float(sr_variance)
    sr0 = expected_max_sharpe(n_trials, var_sr)
    return probabilistic_sharpe_ratio(returns, benchmark_sr=sr0)


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Full suite of backtest metrics."""

    cagr: float
    annualised_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    max_drawdown_duration: int
    calmar: float
    hit_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float | None
    turnover: float
    avg_exposure: float
    avg_net_exposure: float
    beta_to_spy: float | None
    deflated_sharpe_ratio: float
    n_trades: int
    n_trials: int
    total_return: float

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSONB-safe dictionary."""
        return dict(_json_safe(asdict(self)))


def compute_metrics(
    *,
    equity: pd.Series,
    round_trips: pd.DataFrame,
    turnover: pd.Series,
    gross_exposure: pd.Series,
    net_exposure: pd.Series,
    use_net_pnl: bool = True,
    spy_returns: pd.Series | None = None,
    n_trials: int = 1,
    sr_variance: float | None = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> PerformanceMetrics:
    """Compute all performance metrics for a single equity curve (net or gross)."""
    clean_eq = equity.dropna().astype("float64")
    returns = clean_eq.pct_change().dropna()

    total_return = (
        float(clean_eq.iloc[-1] / clean_eq.iloc[0] - 1.0)
        if len(clean_eq) >= 2 and float(clean_eq.iloc[0]) > 0.0
        else 0.0
    )
    cagr = compute_cagr(clean_eq, periods_per_year=periods_per_year)
    ann_vol = compute_annualised_volatility(returns, periods_per_year=periods_per_year)
    sharpe = compute_sharpe(
        returns, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year
    )
    sortino = compute_sortino(
        returns, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year
    )
    max_dd, max_dd_dur = compute_max_drawdown_and_duration(clean_eq)
    calmar = (cagr / abs(max_dd)) if max_dd < 0.0 else 0.0

    # Round-trip trade statistics
    pnl_col = "net_pnl" if use_net_pnl else "gross_pnl"
    n_trades = len(round_trips)
    if n_trades > 0 and pnl_col in round_trips.columns:
        pnls = round_trips[pnl_col].to_numpy(dtype="float64")
        wins = pnls[pnls > 0.0]
        losses = pnls[pnls < 0.0]
        hit_rate = float(len(wins)) / float(n_trades)
        avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
        avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
        sum_wins = float(np.sum(wins))
        sum_losses_abs = abs(float(np.sum(losses)))
        if sum_losses_abs > 0.0:
            profit_factor: float | None = sum_wins / sum_losses_abs
        elif sum_wins > 0.0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0
    else:
        hit_rate = 0.0
        avg_win = 0.0
        avg_loss = 0.0
        profit_factor = 0.0

    ann_turnover = (
        float(turnover.dropna().mean()) * float(periods_per_year) if not turnover.empty else 0.0
    )
    avg_exp = float(gross_exposure.dropna().mean()) if not gross_exposure.empty else 0.0
    avg_net_exp = float(net_exposure.dropna().mean()) if not net_exposure.empty else 0.0
    beta = compute_beta_to_spy(returns, spy_returns)
    dsr = deflated_sharpe_ratio(returns, n_trials=n_trials, sr_variance=sr_variance)

    return PerformanceMetrics(
        cagr=cagr,
        annualised_volatility=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        max_drawdown_duration=max_dd_dur,
        calmar=calmar,
        hit_rate=hit_rate,
        avg_win=avg_win,
        avg_loss=avg_loss,
        profit_factor=profit_factor,
        turnover=ann_turnover,
        avg_exposure=avg_exp,
        avg_net_exposure=avg_net_exp,
        beta_to_spy=beta,
        deflated_sharpe_ratio=dsr,
        n_trades=n_trades,
        n_trials=int(n_trials),
        total_return=total_return,
    )


def compute_backtest_metrics(
    output: BacktestOutput,
    *,
    spy_returns: pd.Series | None = None,
    n_trials: int = 1,
    sr_variance: float | None = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Compute before-cost (``gross``) and after-cost (``net``) metrics report."""
    net = compute_metrics(
        equity=output.equity_net,
        round_trips=output.round_trips_net,
        turnover=output.turnover,
        gross_exposure=output.gross_exposure,
        net_exposure=output.net_exposure,
        use_net_pnl=True,
        spy_returns=spy_returns,
        n_trials=n_trials,
        sr_variance=sr_variance,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    gross = compute_metrics(
        equity=output.equity_gross,
        round_trips=output.round_trips_gross,
        turnover=output.turnover,
        gross_exposure=output.gross_exposure,
        net_exposure=output.net_exposure,
        use_net_pnl=False,
        spy_returns=spy_returns,
        n_trials=n_trials,
        sr_variance=sr_variance,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    return dict(
        _json_safe(
            {
                "net": net.to_dict(),
                "gross": gross.to_dict(),
                "costs": {
                    "total_trade_costs": output.total_trade_costs,
                    "total_borrow_costs": output.total_borrow_costs,
                    "total_costs": output.total_costs,
                    "cost_drag_cagr": gross.cagr - net.cagr,
                    "cost_drag_sharpe": gross.sharpe - net.sharpe,
                },
            }
        )
    )
