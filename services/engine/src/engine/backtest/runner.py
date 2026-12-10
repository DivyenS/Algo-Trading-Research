"""Backtest execution, DB persistence, artefact export, and reproducibility."""

from __future__ import annotations

import json
import random
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import BacktestResult, BacktestRun
from common.time_utils import ensure_utc
from engine.backtest.daily import run_daily_backtest
from engine.backtest.intraday import run_intraday_backtest
from engine.backtest.metrics import compute_backtest_metrics
from engine.backtest.types import BacktestOutput
from engine.costs import CostConfig, CostModel
from engine.feature_store import (
    load_adjusted_bars,
    load_core_symbols,
    load_stored_features,
    load_universe_sector_maps,
)
from engine.risk.layer import RiskLayer
from engine.settings import EngineSettings
from engine.strategies import Strategy, get_strategy, validate_signals_frame
from features.feature_set import build_feature_set

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = get_logger("engine.backtest.runner")


@dataclass(frozen=True, slots=True)
class PersistedBacktestRun:
    """Summary returned after running and persisting a backtest to DB + disk."""

    run_id: uuid.UUID
    strategy: str
    git_hash: str
    start: datetime
    end: datetime
    feature_set_version: int
    seed: int
    metrics: dict[str, Any]
    artefact_dir: Path
    equity_png_path: Path
    trades_path: Path
    round_trips_path: Path
    config_json_path: Path
    output: BacktestOutput


def get_git_hash(cwd: Path | None = None) -> str:
    """Return current short git commit SHA (or ``'unknown'`` outside a git repository)."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = proc.stdout.strip()
        return sha or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _find_repo_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "config").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate
    return current


def _date_to_utc_start(d: date | datetime) -> datetime:
    if isinstance(d, datetime):
        return ensure_utc(d)
    return datetime.combine(d, time(0, 0, 0), tzinfo=UTC)


def _date_to_utc_end(d: date | datetime) -> datetime:
    if isinstance(d, datetime):
        return ensure_utc(d)
    return datetime.combine(d, time(23, 59, 59, 999999), tzinfo=UTC)


# TODO: run the 2025+ hold-out once everything is frozen
def enforce_holdout_guard(
    end_ts: datetime,
    *,
    holdout_start: date,
    allow_holdout: bool = False,
) -> None:
    """Block backtesting on hold-out data (>= HOLDOUT_START) unless explicitly permitted.

    Enforces the hold-out rule: data on/after HOLDOUT_START is reserved for the final
    out-of-sample evaluation.
    """
    holdout_dt = _date_to_utc_start(holdout_start)
    if ensure_utc(end_ts) >= holdout_dt and not allow_holdout:
        raise ValueError(
            f"Backtest end {ensure_utc(end_ts).isoformat()} reaches hold-out start "
            f"{holdout_dt.isoformat()} (hold-out rule). "
            "Pass allow_holdout=True only for the final hold-out evaluation."
        )


def signals_to_target_weights(
    signals: pd.DataFrame,
    *,
    max_gross: float = 1.0,
    normalize_gross: bool = True,
) -> pd.DataFrame:
    """Convert ``[symbol, ts, side, strength]`` signals to a wide ``(ts x symbol)`` weight matrix.

    When ``normalize_gross=True``, timestamps whose total gross weight ``sum(|side * strength|)``
    exceeds ``max_gross`` are scaled down proportionally so simultaneous signals do not exceed
    ``max_gross`` leverage.
    """
    clean = validate_signals_frame(signals)
    if clean.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))

    clean["raw_weight"] = clean["side"].astype("float64") * clean["strength"].astype("float64")
    wide = clean.pivot(index="ts", columns="symbol", values="raw_weight").sort_index().fillna(0.0)

    if normalize_gross and max_gross > 0.0:
        gross = wide.abs().sum(axis=1)
        scale = np.where(gross > max_gross, max_gross / np.where(gross > 0.0, gross, 1.0), 1.0)
        wide = wide.mul(scale, axis=0)

    return wide.astype("float64")


def _extract_spy_returns(bars: pd.DataFrame) -> pd.Series | None:
    if bars.empty:
        return None
    if isinstance(bars.index, pd.MultiIndex) and {"symbol", "ts"}.issubset(bars.index.names):
        syms = bars.index.get_level_values("symbol")
        if "SPY" not in syms:
            return None
        spy_close = bars.xs("SPY", level="symbol")["close"].sort_index().astype("float64")
    elif {"symbol", "ts", "close"}.issubset(bars.columns):
        sub = bars.loc[bars["symbol"].astype(str).str.upper() == "SPY"]
        if sub.empty:
            return None
        spy_close = sub.set_index(pd.to_datetime(sub["ts"], utc=True))["close"].sort_index()
    else:
        return None
    return spy_close.pct_change().dropna().rename("spy_returns")


def save_equity_plot(
    output: BacktestOutput,
    metrics: Mapping[str, Any],
    path: Path,
    *,
    strategy_name: str,
    git_hash: str,
) -> Path:
    """Render and save Gross vs Net equity curve + Net drawdown PNG to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    net_m = metrics.get("net", {})
    gross_m = metrics.get("gross", {})

    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax_eq.plot(
        output.equity_gross.index,
        output.equity_gross.to_numpy(),
        label=f"Gross (Sharpe {gross_m.get('sharpe', 0.0):.2f})",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
    )
    ax_eq.plot(
        output.equity_net.index,
        output.equity_net.to_numpy(),
        label=f"Net after costs (Sharpe {net_m.get('sharpe', 0.0):.2f})",
        linewidth=1.6,
    )
    ax_eq.set_ylabel("Equity ($)")
    ax_eq.legend(loc="upper left")
    ax_eq.grid(True, alpha=0.3)

    title = (
        f"Backtest: {strategy_name}  |  "
        f"Net CAGR {net_m.get('cagr', 0.0) * 100:.2f}%  |  "
        f"Max DD {net_m.get('max_drawdown', 0.0) * 100:.2f}%  |  "
        f"DSR {net_m.get('deflated_sharpe_ratio', 0.0):.2f}  |  git {git_hash}"
    )
    ax_eq.set_title(title, fontsize=10)

    dd_pct = output.drawdown_net * 100.0
    ax_dd.fill_between(dd_pct.index, dd_pct.to_numpy(), 0.0, color="crimson", alpha=0.35)
    ax_dd.plot(dd_pct.index, dd_pct.to_numpy(), color="crimson", linewidth=0.9)
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.set_xlabel("Date (UTC)")
    ax_dd.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _serialize_equity_curve_json(output: BacktestOutput, equity_png_path: str) -> dict[str, Any]:
    return {
        "equity_png_path": equity_png_path,
        "ts": [pd.Timestamp(t).isoformat() for t in output.equity_net.index],
        "equity_net": [float(v) for v in output.equity_net.to_numpy()],
        "equity_gross": [float(v) for v in output.equity_gross.to_numpy()],
        "drawdown_net": [float(v) for v in output.drawdown_net.to_numpy()],
        "gross_exposure": [float(v) for v in output.gross_exposure.to_numpy()],
        "net_exposure": [float(v) for v in output.net_exposure.to_numpy()],
    }


def _risk_rebalance_trigger(capped: pd.DataFrame, adj_mask: pd.Series) -> pd.Series:
    """Return True on days where RiskLayer changed an ALREADY-held position's target weight.

    Avoids turning monthly/weekly or ``entry_exit`` strategies into spurious daily full
    rebalances when a static cap binds identically across consecutive days.
    """
    prev = capped.shift(1).fillna(0.0)
    both_held = (capped.abs() > 1e-12) & (prev.abs() > 1e-12)
    held_weight_changed = (both_held & ((capped - prev).abs() > 1e-9)).any(axis=1)
    return (adj_mask & held_weight_changed).astype(bool)


def _apply_risk_layer_for_backtest(
    bars: pd.DataFrame,
    raw_weights: pd.DataFrame,
    risk_layer: RiskLayer,
    *,
    cost_model: CostModel,
    initial_equity: float,
    rebal_mask: pd.Series | None,
    rebal_mode: Literal["always", "entry_exit"],
) -> tuple[pd.DataFrame, pd.Series | None, dict[str, Any]]:
    from engine.portfolio.runner import apply_risk_layer_with_stats

    capped1, adj1, _ = apply_risk_layer_with_stats(raw_weights, risk_layer)
    trig1 = _risk_rebalance_trigger(capped1, adj1)
    rm1 = (
        (rebal_mask | trig1)
        if rebal_mask is not None
        else (trig1 if rebal_mode == "entry_exit" else None)
    )
    bt1 = run_daily_backtest(
        bars,
        capped1,
        cost_model=cost_model,
        initial_equity=initial_equity,
        rebalance_mask=rm1,
        rebalance_mode=rebal_mode,
    )
    capped2, adj2, stats = apply_risk_layer_with_stats(
        raw_weights,
        risk_layer,
        drawdown_series=bt1.drawdown_net,
    )
    trig2 = _risk_rebalance_trigger(capped2, adj2)
    rm2 = (
        (rebal_mask | trig2)
        if rebal_mask is not None
        else (trig2 if rebal_mode == "entry_exit" else None)
    )
    return capped2, rm2, stats


def _execute_strategy_backtest(
    *,
    strategy: Strategy,
    bars: pd.DataFrame,
    feats: pd.DataFrame,
    cost_model: CostModel,
    initial_equity: float,
    params: Mapping[str, Any],
    seed: int,
    risk_layer: RiskLayer | None = None,
    risk_stats_out: dict[str, Any] | None = None,
) -> BacktestOutput:
    random.seed(seed)
    np.random.seed(seed)

    # Support optional strategy-provided target_weights() hook for stateful strategies
    target_weights_fn = getattr(strategy, "target_weights", None)
    if callable(target_weights_fn):
        weights = target_weights_fn(bars, feats)
    else:
        signals = strategy.generate(bars, feats)
        max_gross = float(params.get("max_gross", 1.0))
        normalize_gross = bool(params.get("normalize_gross", True))
        weights = signals_to_target_weights(
            signals, max_gross=max_gross, normalize_gross=normalize_gross
        )

    rebalance_mask_fn = getattr(strategy, "rebalance_mask", None)
    rebal_mask = rebalance_mask_fn(bars, feats) if callable(rebalance_mask_fn) else None
    rebal_mode_raw = getattr(strategy, "rebalance_mode", "always")
    rebal_mode: Literal["always", "entry_exit"] = (
        "entry_exit" if rebal_mode_raw == "entry_exit" else "always"
    )

    if strategy.timeframe == "1Day":
        if risk_layer is not None:
            weights, rebal_mask, stats = _apply_risk_layer_for_backtest(
                bars,
                weights,
                risk_layer,
                cost_model=cost_model,
                initial_equity=initial_equity,
                rebal_mask=rebal_mask,
                rebal_mode=rebal_mode,
            )
            if risk_stats_out is not None:
                risk_stats_out.update(stats)
        return run_daily_backtest(
            bars,
            weights,
            cost_model=cost_model,
            initial_equity=initial_equity,
            rebalance_mask=rebal_mask,
            rebalance_mode=rebal_mode,
        )
    if strategy.timeframe == "1Min":
        return run_intraday_backtest(
            bars,
            weights,
            cost_model=cost_model,
            initial_equity=initial_equity,
        )
    raise ValueError(f"Unsupported strategy timeframe: {strategy.timeframe!r}")


def _load_bars_and_features_for_strategy(
    engine: Engine,
    *,
    strategy: Strategy,
    symbols: Sequence[str] | None,
    start_ts: datetime,
    end_ts: datetime,
    feature_set_version: int,
    universe: str = "core",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    load_syms: list[str] | None = None
    if symbols:
        norm = [s.strip().upper() for s in symbols if s.strip()]
        load_syms = [*norm, "SPY"] if "SPY" not in norm else norm
    elif universe == "core":
        load_syms = load_core_symbols()

    bars = load_adjusted_bars(engine, symbols=load_syms, start=start_ts, end=end_ts)
    req_feats = strategy.required_features()
    if not req_feats:
        return bars, pd.DataFrame(index=bars.index)

    feats = load_stored_features(
        engine,
        version=feature_set_version,
        universe=universe,
        symbols=load_syms,
        start=start_ts,
        end=end_ts,
        columns=req_feats,
    )
    if feats.empty and not bars.empty:
        # Fallback for synthetic/test DBs where bars were inserted without precomputing features
        sector_map, sector_etf_map = load_universe_sector_maps()
        full_feats = build_feature_set(
            bars,
            version=feature_set_version,
            sector_map=sector_map,
            sector_etf_map=sector_etf_map,
        )
        missing = [c for c in req_feats if c not in full_feats.columns]
        if missing:
            raise KeyError(
                f"Strategy {strategy.name!r} requires unknown features {missing} "
                f"for feature_set_version={feature_set_version}"
            )
        feats = full_feats.loc[:, req_feats]
    return bars, feats


def run_and_persist_backtest(
    engine: Engine,
    strategy_name: str,
    *,
    strategy: Strategy | None = None,
    params: Mapping[str, Any] | None = None,
    cost_model: CostModel | None = None,
    symbols: Sequence[str] | None = None,
    start: date | datetime | None = None,
    end: date | datetime | None = None,
    initial_equity: float = 100_000.0,
    feature_set_version: int | None = None,
    universe: str = "core",
    seed: int = 42,
    n_trials: int = 1,
    allow_holdout: bool = False,
    reports_root: Path | None = None,
    settings: EngineSettings | None = None,
    bars_override: pd.DataFrame | None = None,
    feats_override: pd.DataFrame | None = None,
    risk_layer: RiskLayer | None = None,
) -> PersistedBacktestRun:
    """Execute a strategy backtest, store DB records, and write artefacts under ``reports/runs/``.

    Persists rows into ``backtest_runs`` and ``backtest_results``, writes ``equity.png``,
    ``trades.parquet``, ``round_trips.parquet``, and ``config.json`` under
    ``reports/runs/<run_id>/``.
    """
    cfg = settings or EngineSettings()
    strat = strategy or get_strategy(strategy_name)
    cm = cost_model or CostModel.from_yaml()
    fsv = int(feature_set_version if feature_set_version is not None else cfg.feature_set_version)

    start_ts = _date_to_utc_start(start if start is not None else cfg.history_start)
    if end is not None:
        end_ts = _date_to_utc_end(end)
    else:
        # Pre-holdout by default (hold-out rule)
        end_ts = _date_to_utc_start(cfg.holdout_start) - timedelta(microseconds=1)

    enforce_holdout_guard(end_ts, holdout_start=cfg.holdout_start, allow_holdout=allow_holdout)

    git_hash = get_git_hash()
    run_id = uuid.uuid4()
    norm_symbols = [s.strip().upper() for s in symbols if s.strip()] if symbols else None

    stored_params: dict[str, Any] = {
        "strategy_version": strat.version,
        "timeframe": strat.timeframe,
        "initial_equity": float(initial_equity),
        "n_trials": int(n_trials),
        "symbols": norm_symbols,
        "allow_holdout": bool(allow_holdout),
        **(dict(params) if params else {}),
    }
    cost_cfg_dict = cm.config.to_dict()
    session_factory = create_session_factory(engine)

    with session_scope(session_factory) as session:
        session.add(
            BacktestRun(
                id=run_id,
                strategy=strat.name,
                params=stored_params,
                cost_config=cost_cfg_dict,
                start=start_ts,
                end=end_ts,
                git_hash=git_hash,
                feature_set_version=fsv,
                seed=int(seed),
                status="running",
            )
        )

    try:
        if bars_override is not None:
            bars = bars_override
            feats = feats_override if feats_override is not None else pd.DataFrame(index=bars.index)
        else:
            bars, feats = _load_bars_and_features_for_strategy(
                engine,
                strategy=strat,
                symbols=norm_symbols,
                start_ts=start_ts,
                end_ts=end_ts,
                feature_set_version=fsv,
                universe=universe,
            )

        if bars.empty:
            raise ValueError(
                f"No bars available for strategy {strat.name!r} between "
                f"{start_ts.isoformat()} and {end_ts.isoformat()}"
            )

        spy_returns = _extract_spy_returns(bars)

        # Restrict trading bars to requested symbols (keeping SPY separate if only fetched for beta)
        if norm_symbols is not None and isinstance(bars.index, pd.MultiIndex):
            trade_bars = bars.loc[bars.index.get_level_values("symbol").isin(norm_symbols)]
            trade_feats = (
                feats.loc[feats.index.get_level_values("symbol").isin(norm_symbols)]
                if not feats.empty and isinstance(feats.index, pd.MultiIndex)
                else feats
            )
        else:
            trade_bars = bars
            trade_feats = feats

        risk_stats: dict[str, Any] = {}
        output = _execute_strategy_backtest(
            strategy=strat,
            bars=trade_bars,
            feats=trade_feats,
            cost_model=cm,
            initial_equity=float(initial_equity),
            params=stored_params,
            seed=int(seed),
            risk_layer=risk_layer,
            risk_stats_out=risk_stats,
        )
        if risk_stats:
            stored_params["risk_cap_stats"] = risk_stats
        metrics = compute_backtest_metrics(output, spy_returns=spy_returns, n_trials=int(n_trials))

        # Write artefacts under reports/runs/<run_id>/
        base_reports = reports_root or (_find_repo_root() / "reports" / "runs")
        run_dir = base_reports / str(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        equity_png = save_equity_plot(
            output,
            metrics,
            run_dir / "equity.png",
            strategy_name=strat.name,
            git_hash=git_hash,
        )
        trades_parquet = run_dir / "trades.parquet"
        round_trips_parquet = run_dir / "round_trips.parquet"
        output.trades_net.to_parquet(trades_parquet, index=False)
        output.round_trips_net.to_parquet(round_trips_parquet, index=False)

        config_json_path = run_dir / "config.json"
        snapshot = {
            "run_id": str(run_id),
            "strategy": strat.name,
            "params": stored_params,
            "cost_config": cost_cfg_dict,
            "start": start_ts.isoformat(),
            "end": end_ts.isoformat(),
            "git_hash": git_hash,
            "feature_set_version": fsv,
            "seed": int(seed),
            "metrics": metrics,
        }
        config_json_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

        eq_json = _serialize_equity_curve_json(output, str(equity_png))

        with session_scope(session_factory) as session:
            run_row = session.get(BacktestRun, run_id)
            if run_row is not None:
                run_row.status = "completed"
                if risk_stats:
                    run_row.params = stored_params
            session.add(
                BacktestResult(
                    run_id=run_id,
                    metrics=metrics,
                    equity_curve=eq_json,
                    trades_path=str(trades_parquet),
                )
            )

        logger.info(
            "backtest_completed",
            run_id=str(run_id),
            strategy=strat.name,
            git_hash=git_hash,
            net_cagr=metrics["net"]["cagr"],
            net_sharpe=metrics["net"]["sharpe"],
            net_max_dd=metrics["net"]["max_drawdown"],
            trades=len(output.trades_net),
        )
        return PersistedBacktestRun(
            run_id=run_id,
            strategy=strat.name,
            git_hash=git_hash,
            start=start_ts,
            end=end_ts,
            feature_set_version=fsv,
            seed=int(seed),
            metrics=metrics,
            artefact_dir=run_dir,
            equity_png_path=equity_png,
            trades_path=trades_parquet,
            round_trips_path=round_trips_parquet,
            config_json_path=config_json_path,
            output=output,
        )
    except Exception:
        with session_scope(session_factory) as session:
            run_row = session.get(BacktestRun, run_id)
            if run_row is not None:
                run_row.status = "failed"
        raise


def reproduce_backtest_run(
    engine: Engine,
    run_id: uuid.UUID | str,
    *,
    strategy: Strategy | None = None,
    bars_override: pd.DataFrame | None = None,
    feats_override: pd.DataFrame | None = None,
) -> tuple[BacktestOutput, dict[str, Any], dict[str, Any]]:
    """Re-run a stored ``backtest_runs`` entry from its DB config & seed to verify reproducibility.

    Returns ``(reproduced_output, reproduced_metrics, stored_metrics)``.
    """
    uid = uuid.UUID(str(run_id))
    session_factory = create_session_factory(engine)
    with session_scope(session_factory) as session:
        run_row = session.execute(select(BacktestRun).where(BacktestRun.id == uid)).scalar_one()
        res_row = session.execute(
            select(BacktestResult).where(BacktestResult.run_id == uid)
        ).scalar_one()
        strategy_name = run_row.strategy
        params = dict(run_row.params)
        cost_cfg = CostConfig.from_dict(run_row.cost_config)
        start_ts = ensure_utc(run_row.start)
        end_ts = ensure_utc(run_row.end)
        fsv = int(run_row.feature_set_version)
        seed = int(run_row.seed)
        stored_metrics = dict(res_row.metrics)

    strat = strategy or get_strategy(strategy_name)
    # Reconstruct CostModel using exact stored cost_config + universe ETFs
    base_cm = CostModel.from_yaml()
    cm = CostModel(cost_cfg, etf_symbols=sorted(base_cm._etfs))
    symbols = params.get("symbols")

    if bars_override is not None:
        bars = bars_override
        feats = feats_override if feats_override is not None else pd.DataFrame(index=bars.index)
    else:
        bars, feats = _load_bars_and_features_for_strategy(
            engine,
            strategy=strat,
            symbols=symbols,
            start_ts=start_ts,
            end_ts=end_ts,
            feature_set_version=fsv,
        )

    spy_returns = _extract_spy_returns(bars)
    if symbols is not None and isinstance(bars.index, pd.MultiIndex):
        trade_bars = bars.loc[bars.index.get_level_values("symbol").isin(symbols)]
        trade_feats = (
            feats.loc[feats.index.get_level_values("symbol").isin(symbols)]
            if not feats.empty and isinstance(feats.index, pd.MultiIndex)
            else feats
        )
    else:
        trade_bars = bars
        trade_feats = feats

    repro_out = _execute_strategy_backtest(
        strategy=strat,
        bars=trade_bars,
        feats=trade_feats,
        cost_model=cm,
        initial_equity=float(params.get("initial_equity", 100_000.0)),
        params=params,
        seed=seed,
    )
    repro_metrics = compute_backtest_metrics(
        repro_out,
        spy_returns=spy_returns,
        n_trials=int(params.get("n_trials", 1)),
    )
    return repro_out, repro_metrics, stored_metrics
