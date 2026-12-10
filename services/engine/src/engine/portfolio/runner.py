"""End-to-end combined equal-risk + risk-managed portfolio backtest runner."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import BacktestResult, BacktestRun
from engine.backtest.daily import run_daily_backtest
from engine.backtest.metrics import compute_backtest_metrics
from engine.backtest.runner import (
    PersistedBacktestRun,
    _date_to_utc_start,
    _extract_spy_returns,
    _find_repo_root,
    _serialize_equity_curve_json,
    enforce_holdout_guard,
    get_git_hash,
    save_equity_plot,
)
from engine.costs import CostModel
from engine.feature_store import load_adjusted_bars, load_core_symbols, load_stored_features
from engine.ml.lgbm_ranker import (
    DEFAULT_LGBM_OOF_PARQUET_PATH,
    LGBMRankerOOFStrategy,
    load_lgbm_oof_scores,
)
from engine.portfolio.combiner import combine_strategies
from engine.risk.layer import RiskLayer
from engine.settings import EngineSettings
from engine.strategies import Strategy, get_strategy
from engine.strategies.lazy_prices import (
    LazyPricesStrategy,
    compute_lazy_prices_similarities,
    load_10k_sections_from_db,
)
from engine.strategies.llm_pead import LlmPeadStrategy, load_pead_events_from_db

logger = get_logger("engine.portfolio.runner")

DEFAULT_COMBINED_STRATEGIES: tuple[str, ...] = (
    "trend_ma_adx",
    "xs_momentum",
    "bb_rsi2_meanrev",
    "donchian_turtle",
    "pairs_kalman",
)

FORBIDDEN_COMBINATION_STRATEGIES: frozenset[str] = frozenset(
    {"seq_triple_barrier", "meta_labeller"}
)


def resolve_portfolio_strategy_label(
    strategy_names: Sequence[str], *, run_name: str | None = None
) -> str:
    """Resolve persisted ``BacktestRun.strategy`` label for a combined portfolio run."""
    if run_name and run_name.strip():
        return run_name.strip()
    norm = tuple(s.strip() for s in strategy_names if s.strip())
    if norm == DEFAULT_COMBINED_STRATEGIES:
        return "combined_portfolio"
    if set(DEFAULT_COMBINED_STRATEGIES).issubset(set(norm)):
        return "combined_portfolio_expanded"
    return "combined_portfolio_custom"


def _resolve_strategy_for_combination(
    engine: Engine,
    name: str,
    *,
    start_ts: datetime,
    end_ts: datetime,
    oof_scores_path: Path | None = DEFAULT_LGBM_OOF_PARQUET_PATH,
) -> tuple[Strategy, pd.Timestamp | None]:
    clean = name.strip()
    if clean in FORBIDDEN_COMBINATION_STRATEGIES:
        raise ValueError(
            f"Strategy {clean!r} is excluded from portfolio combination "
            "(in_sample_tuned / documented result - never combine)."
        )

    if clean == "lgbm_ranker":
        oof_scores = load_lgbm_oof_scores(
            engine, parquet_path=oof_scores_path, start=start_ts, end=end_ts
        )
        if oof_scores.empty:
            raise ValueError(
                "No persisted lgbm_ranker OOF scores found in DB or Parquet. "
                "Run `uv run python -m engine train-lgbm` first."
            )
        strat = LGBMRankerOOFStrategy(oof_scores=oof_scores)
        return strat, strat.first_oos_ts

    if clean in ("lazy_prices", "lazy_prices_tfidf"):
        sec_df, emb_map = load_10k_sections_from_db(engine, start=start_ts, end=end_ts)
        sims_df = compute_lazy_prices_similarities(sec_df, embeddings_map=emb_map)
        if sims_df.empty:
            raise ValueError(
                "No pre-holdout SEC 10-K YoY filing pairs found in DB for lazy_prices. "
                "Run `uv run python -m llm ingest-filings --forms 10-K "
                "--start 2016-01-01 --end 2024-12-31` first."
            )
        score_col: Literal["embedding_similarity", "tfidf_similarity"] = (
            "tfidf_similarity" if clean == "lazy_prices_tfidf" else "embedding_similarity"
        )
        first_ts = pd.Timestamp(sims_df["available_at"].min())
        first_ts = first_ts.tz_convert("UTC") if first_ts.tzinfo else first_ts.tz_localize("UTC")
        return (
            LazyPricesStrategy(
                similarities_df=sims_df,
                score_column=score_col,
                min_cross_section=5,
                strategy_name=clean,
            ),
            first_ts,
        )

    if clean == "llm_pead":
        events_df = load_pead_events_from_db(engine, start=start_ts, end=end_ts)
        if events_df.empty:
            raise ValueError(
                "No pre-holdout SEC 8-K EarningsRelease extractions found in DB for llm_pead. "
                "Run `uv run python -m llm ingest-filings --forms 8-K "
                "--start 2020-01-01 --end 2024-12-31` and "
                "`uv run python -m llm extract-baselines` first."
            )
        first_ts = pd.Timestamp(events_df["available_at"].min())
        first_ts = first_ts.tz_convert("UTC") if first_ts.tzinfo else first_ts.tz_localize("UTC")
        return LlmPeadStrategy(events_df=events_df, strategy_name="llm_pead"), first_ts

    return get_strategy(clean), None


def apply_risk_layer_with_stats(
    raw_weights: pd.DataFrame,
    risk_layer: RiskLayer,
    *,
    drawdown_series: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Apply risk caps row-by-row, returning ``(approved_weights, adjusted_mask, stats)``."""
    if raw_weights.empty:
        return (
            raw_weights.copy(),
            pd.Series(dtype=bool, index=raw_weights.index, name="risk_adjusted"),
            {"total_days": 0, "pct_days_caps_bind": 0.0},
        )

    symbols = list(raw_weights.columns)
    timestamps = pd.DatetimeIndex(raw_weights.index)
    n_days = len(timestamps)
    out = np.zeros((n_days, len(symbols)), dtype="float64")
    adjusted_days = np.zeros(n_days, dtype=bool)
    rule_day_counts: dict[str, int] = {
        "max_symbol_weight": 0,
        "max_sector_weight": 0,
        "max_gross_exposure": 0,
        "max_net_exposure": 0,
        "drawdown_halve_exposure": 0,
        "drawdown_pause_entries": 0,
    }
    prev_w: dict[str, float] = {}

    for t, ts in enumerate(timestamps):
        row = raw_weights.iloc[t]
        req: dict[str, float] = {
            str(sym): float(val)
            for sym, val in row.items()
            if np.isfinite(val) and abs(float(val)) > 1e-12
        }
        dd = (
            float(drawdown_series.loc[ts])
            if drawdown_series is not None and ts in drawdown_series.index
            else 0.0
        )
        res = risk_layer.evaluate(
            ts=ts.to_pydatetime(),
            target_weights=req,
            current_weights=prev_w,
            current_drawdown=dd,
        )
        day_rules: set[str] = set()
        for dec in res.failed_decisions:
            day_rules.update(dec.failed_rules)
        if day_rules:
            adjusted_days[t] = True
            for rule_name in rule_day_counts:
                if rule_name in day_rules:
                    rule_day_counts[rule_name] += 1

        for s_idx, sym in enumerate(symbols):
            out[t, s_idx] = res.approved_weights.get(sym, 0.0)
        prev_w = {k: v for k, v in res.approved_weights.items() if abs(v) > 1e-12}

    denom = float(max(n_days, 1))
    stats: dict[str, Any] = {
        "total_days": n_days,
        "days_caps_bind": int(adjusted_days.sum()),
        "pct_days_caps_bind": round(float(adjusted_days.sum()) / denom * 100.0, 2),
        **{
            f"pct_days_{rule}": round(float(cnt) / denom * 100.0, 2)
            for rule, cnt in rule_day_counts.items()
        },
    }
    return (
        pd.DataFrame(out, index=timestamps, columns=symbols, dtype="float64"),
        pd.Series(adjusted_days, index=timestamps, dtype=bool, name="risk_adjusted"),
        stats,
    )


def apply_risk_layer_to_weight_matrix(
    raw_weights: pd.DataFrame,
    risk_layer: RiskLayer,
    *,
    drawdown_series: pd.Series | None = None,
) -> pd.DataFrame:
    """Apply exposure caps (and optional causal drawdown series) row-by-row to wide weights."""
    capped, _, _ = apply_risk_layer_with_stats(
        raw_weights, risk_layer, drawdown_series=drawdown_series
    )
    return capped


def run_combined_portfolio_backtest(
    engine: Engine,
    *,
    strategy_names: Sequence[str] = DEFAULT_COMBINED_STRATEGIES,
    run_name: str | None = None,
    vol_window: int = 60,
    min_periods: int = 20,
    vol_floor_ann: float = 0.02,
    max_strategy_weight: float | None = 0.40,
    initial_equity: float = 100_000.0,
    seed: int = 42,
    allow_holdout: bool = False,
    reports_root: Path | None = None,
    oof_scores_path: Path | None = DEFAULT_LGBM_OOF_PARQUET_PATH,
    settings: EngineSettings | None = None,
) -> PersistedBacktestRun:
    """Combine strategies via equal-risk weighting, apply risk caps, and persist.

    Late-starting OOS strategies (e.g., ``lgbm_ranker``, ``lazy_prices``, ``llm_pead``) receive
    zero allocation weight prior to their first OOS timestamp with zero back-filling.
    """
    norm_names = list(dict.fromkeys(s.strip() for s in strategy_names if s.strip()))
    if not norm_names:
        raise ValueError("strategy_names must contain at least one strategy")

    cfg = settings or EngineSettings()
    start_ts = _date_to_utc_start(cfg.history_start)
    end_ts = _date_to_utc_start(cfg.holdout_start) - timedelta(microseconds=1)
    enforce_holdout_guard(end_ts, holdout_start=cfg.holdout_start, allow_holdout=allow_holdout)

    # Resolve strategies first (rejects forbidden strategies immediately before DB bar loads)
    resolved: list[tuple[Strategy, pd.Timestamp | None]] = [
        _resolve_strategy_for_combination(
            engine,
            name,
            start_ts=start_ts,
            end_ts=end_ts,
            oof_scores_path=oof_scores_path,
        )
        for name in norm_names
    ]
    strats = [s for s, _ in resolved]

    core_syms = load_core_symbols()
    bars = load_adjusted_bars(engine, symbols=core_syms, start=start_ts, end=end_ts)
    all_req_feats: list[str] = []
    for s in strats:
        all_req_feats.extend(s.required_features())
    unique_feats = list(dict.fromkeys(all_req_feats))
    feats = (
        load_stored_features(
            engine,
            version=cfg.feature_set_version,
            start=start_ts,
            end=end_ts,
            columns=unique_feats,
        )
        if unique_feats
        else pd.DataFrame(index=bars.index)
    )

    cm = CostModel.from_yaml()
    strat_weights: dict[str, pd.DataFrame] = {}
    strat_returns: dict[str, pd.Series] = {}
    first_active_dates: dict[str, pd.Timestamp] = {}

    bar_ts_level = bars.index.get_level_values("ts")
    feat_ts_level = feats.index.get_level_values("ts") if not feats.empty else None

    for strat, first_oos_ts in resolved:
        if first_oos_ts is not None:
            s_bars = bars.loc[bar_ts_level >= first_oos_ts]
            s_feats = (
                feats.loc[feat_ts_level >= first_oos_ts]
                if feat_ts_level is not None
                else pd.DataFrame(index=s_bars.index)
            )
            if s_bars.empty:
                raise ValueError(
                    f"Strategy {strat.name!r} first OOS timestamp {first_oos_ts.isoformat()} "
                    f"falls after backtest window end {end_ts.isoformat()}"
                )
            first_bar_ts = pd.Timestamp(s_bars.index.get_level_values("ts").min())
            first_active_dates[strat.name] = first_bar_ts
        else:
            s_bars = bars
            s_feats = feats

        tw_fn = getattr(strat, "target_weights", None)
        w_df = tw_fn(s_bars, s_feats) if callable(tw_fn) else pd.DataFrame(index=s_bars.index)
        rm_fn = getattr(strat, "rebalance_mask", None)
        rm = rm_fn(s_bars, s_feats) if callable(rm_fn) else None
        mode = getattr(strat, "rebalance_mode", "always")
        bt = run_daily_backtest(
            s_bars,
            w_df,
            cost_model=cm,
            initial_equity=initial_equity,
            rebalance_mask=rm,
            rebalance_mode="entry_exit" if mode == "entry_exit" else "always",
        )
        strat_weights[strat.name] = w_df
        strat_returns[strat.name] = bt.returns_net

    combined = combine_strategies(
        strat_weights,
        strat_returns,
        vol_window=vol_window,
        min_periods=min_periods,
        vol_floor_ann=vol_floor_ann,
        max_strategy_weight=max_strategy_weight,
        first_active_dates=first_active_dates or None,
    )

    risk_layer = RiskLayer.from_yaml()
    # First pass applies exposure limits to get causal drawdown trajectory; second pass applies
    # drawdown pause switch using lagged drawdown (close(t-1) -> open(t) sizing).
    capped_pass1 = apply_risk_layer_to_weight_matrix(combined.target_weights, risk_layer)
    bt_pass1 = run_daily_backtest(bars, capped_pass1, cost_model=cm, initial_equity=initial_equity)
    risk_weights = apply_risk_layer_to_weight_matrix(
        combined.target_weights,
        risk_layer,
        drawdown_series=bt_pass1.drawdown_net,
    )
    output = run_daily_backtest(bars, risk_weights, cost_model=cm, initial_equity=initial_equity)

    spy_rets = _extract_spy_returns(bars)
    metrics = compute_backtest_metrics(output, spy_returns=spy_rets, n_trials=max(1, len(strats)))

    strategy_label = resolve_portfolio_strategy_label(norm_names, run_name=run_name)
    git_hash = get_git_hash()
    run_id = uuid.uuid4()
    active_mean_allocs: dict[str, float] = {}
    for col in combined.strategy_allocations.columns:
        s_col = combined.strategy_allocations[col]
        if col in first_active_dates:
            s_col = s_col.loc[s_col.index >= first_active_dates[col]]
        active_mean_allocs[col] = float(s_col.mean()) if not s_col.empty else 0.0

    stored_params: dict[str, Any] = {
        "strategies": norm_names,
        "first_oos_dates": {k: str(v.date()) for k, v in sorted(first_active_dates.items())},
        "exclude_in_sample_tuned": True,
        "vol_window": vol_window,
        "min_periods": min_periods,
        "vol_floor_ann": vol_floor_ann,
        "max_strategy_weight": max_strategy_weight,
        "initial_equity": initial_equity,
        "risk_config": {
            "max_gross_exposure": risk_layer.config.max_gross_exposure,
            "max_net_exposure": risk_layer.config.max_net_exposure,
            "max_symbol_weight": risk_layer.config.max_symbol_weight,
            "max_sector_weight": risk_layer.config.max_sector_weight,
            "halve_exposure_at": risk_layer.config.halve_exposure_at,
            "pause_entries_at": risk_layer.config.pause_entries_at,
        },
        "mean_strategy_allocations": {
            col: float(combined.strategy_allocations[col].mean())
            for col in combined.strategy_allocations.columns
        },
        "mean_active_strategy_allocations": active_mean_allocs,
    }
    cost_cfg_dict = cm.config.to_dict()

    base_reports = reports_root or (_find_repo_root() / "reports" / "runs")
    run_dir = base_reports / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    equity_png = save_equity_plot(
        output,
        metrics,
        run_dir / "equity.png",
        strategy_name=strategy_label,
        git_hash=git_hash,
    )
    trades_pq = run_dir / "trades.parquet"
    rt_pq = run_dir / "round_trips.parquet"
    output.trades_net.to_parquet(trades_pq, index=False)
    output.round_trips_net.to_parquet(rt_pq, index=False)

    cfg_json_path = run_dir / "config.json"
    cfg_json_path.write_text(
        json.dumps(
            {
                "run_id": str(run_id),
                "strategy": strategy_label,
                "params": stored_params,
                "cost_config": cost_cfg_dict,
                "start": start_ts.isoformat(),
                "end": end_ts.isoformat(),
                "git_hash": git_hash,
                "feature_set_version": cfg.feature_set_version,
                "seed": seed,
                "metrics": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    eq_json = _serialize_equity_curve_json(output, str(equity_png))
    session_factory = create_session_factory(engine)
    with session_scope(session_factory) as session:
        session.add(
            BacktestRun(
                id=run_id,
                strategy=strategy_label,
                params=stored_params,
                cost_config=cost_cfg_dict,
                start=start_ts,
                end=end_ts,
                git_hash=git_hash,
                feature_set_version=cfg.feature_set_version,
                seed=seed,
                status="completed",
            )
        )
        session.flush()
        session.add(
            BacktestResult(
                run_id=run_id,
                metrics=metrics,
                equity_curve=eq_json,
                trades_path=str(trades_pq),
            )
        )

    logger.info(
        "combined_portfolio_backtest_completed",
        run_id=str(run_id),
        strategy=strategy_label,
        strategies=norm_names,
        net_cagr=metrics["net"]["cagr"],
        net_sharpe=metrics["net"]["sharpe"],
        net_max_dd=metrics["net"]["max_drawdown"],
    )
    return PersistedBacktestRun(
        run_id=run_id,
        strategy=strategy_label,
        git_hash=git_hash,
        start=start_ts,
        end=end_ts,
        feature_set_version=cfg.feature_set_version,
        seed=seed,
        metrics=metrics,
        artefact_dir=run_dir,
        equity_png_path=equity_png,
        trades_path=trades_pq,
        round_trips_path=rt_pq,
        config_json_path=cfg_json_path,
        output=output,
    )
