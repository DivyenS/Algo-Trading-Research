"""Point-in-time S&P 500 research pipeline (features, rules, lgbm v1, lazy_prices).

All research runs on ``[HISTORY_START, HOLDOUT_START)`` (``2016-01-01..2024-12-31``)
with frozen strategy parameters from ``config/strategies.yaml`` and identical ``lgbm_ranker``
hyperparameters/CV. ``RiskLayer.from_db(engine)`` caps (10% symbol, 30% sector incl.
``Unknown``, 1.5 gross, 1.0 net, drawdown halve/pause) always win.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from common.logging import get_logger
from common.sp500 import SP500AliasConfig, SP500Membership
from common.time_utils import to_ny
from engine.backtest.runner import (
    PersistedBacktestRun,
    enforce_holdout_guard,
    get_git_hash,
    run_and_persist_backtest,
)
from engine.costs import CostModel
from engine.feature_store import (
    FeatureBuildSummary,
    build_and_store_features,
    load_adjusted_bars,
    load_stored_features,
)
from engine.ml.lgbm_ranker import train_and_register_lgbm_ranker
from engine.risk.layer import RiskLayer
from engine.settings import EngineSettings
from engine.strategies import Strategy
from engine.strategies._helpers import load_etf_symbols
from engine.strategies.bb_rsi2_meanrev import BbRsi2MeanRevStrategy
from engine.strategies.donchian_turtle import DonchianTurtleStrategy
from engine.strategies.lazy_prices import (
    LazyPricesStrategy,
    compute_lazy_prices_similarities,
    load_10k_sections_from_db,
)
from engine.strategies.trend_ma_adx import TrendMaAdxStrategy
from engine.strategies.xs_momentum import XsMomentumStrategy

logger = get_logger("engine.sp500_research")

SP500_UNIVERSE_NAME = "sp500_pit"
SP500_LGBM_OOF_STRATEGY = "lgbm_ranker_oof_sp500_v1"
SP500_LGBM_OOF_PARQUET = Path("data/ml/lgbm_oof_scores_sp500_v1.parquet")


def load_sp500_membership(data_dir: Path = Path("data/sp500")) -> SP500Membership:
    """Load the refreshed canonical S&P 500 PIT membership table with alias resolution."""
    csv_path = data_dir / "sp_500_historical_components.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run `python -m ingestion ingest-sp500` first."
        )
    alias_cfg = SP500AliasConfig.from_yaml()
    return SP500Membership.from_csv(csv_path, alias_config=alias_cfg)


def build_pit_membership_mask(
    index: pd.Index[Any],
    membership: SP500Membership,
) -> pd.Series[bool]:
    """Return a boolean Series indexed by ``(symbol, ts)`` indicating active PIT membership.

    Causal: for every timestamp ``ts``, checks ``symbol in membership.members_as_of(d)``
    where ``d = to_ny(ts).date()`` and ``members_as_of`` uses ``snapshot <= d``.
    """
    if not isinstance(index, pd.MultiIndex) or list(index.names) != ["symbol", "ts"]:
        raise ValueError("index must be a MultiIndex(names=['symbol', 'ts'])")

    syms = index.get_level_values("symbol").astype(str).tolist()
    ts_vals = index.get_level_values("ts")
    unique_ts = sorted(set(ts_vals))
    members_by_ts: dict[pd.Timestamp, frozenset[str]] = {
        pd.Timestamp(t): membership.members_as_of(to_ny(pd.Timestamp(t).to_pydatetime()).date())
        for t in unique_ts
    }
    mask_vals = [
        sym in members_by_ts[pd.Timestamp(t)] for sym, t in zip(syms, ts_vals, strict=True)
    ]
    return pd.Series(mask_vals, index=index, dtype=bool, name="sp500_member")


def build_sp500_v1_features(
    engine: Engine,
    membership: SP500Membership,
    *,
    start: date = date(2016, 1, 1),
    end: date = date(2024, 12, 31),
    holdout_start: date = date(2025, 1, 1),
    allow_holdout: bool = False,
) -> FeatureBuildSummary:
    """Build and store ``FEATURE_SET_VERSION=1`` for ``universe='sp500_pit'``.

    Core-53 rows (``universe='core'``) remain 100% untouched. Cross-sectional transforms
    (``cs_rank``, ``cs_zscore``, ``cs_winsorise``, ``cs_sector_neutralise``) are masked
    to active S&P 500 members at each timestamp ``t``.
    """
    start_dt = datetime(start.year, start.month, start.day, 0, 0, tzinfo=UTC)
    end_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=UTC)
    enforce_holdout_guard(end_dt, holdout_start=holdout_start, allow_holdout=allow_holdout)

    sp500_syms = membership.all_tickers_between(start, end)
    etfs = sorted(load_etf_symbols())
    load_syms = sorted(set(sp500_syms) | set(etfs))

    bars = load_adjusted_bars(engine, symbols=load_syms, start=start_dt, end=end_dt)
    mask = build_pit_membership_mask(bars.index, membership)
    return build_and_store_features(
        engine,
        version=1,
        universe=SP500_UNIVERSE_NAME,
        symbols=load_syms,
        start=start_dt,
        end=end_dt,
        membership_mask=mask,
        use_db_sectors=True,
    )


def run_sp500_frozen_rule_strategies(
    engine: Engine,
    membership: SP500Membership,
    *,
    start: date = date(2016, 1, 1),
    end: date = date(2024, 12, 31),
    reports_root: Path = Path("reports/runs"),
    settings: EngineSettings | None = None,
    seed: int = 42,
) -> dict[str, PersistedBacktestRun]:
    """Run all 4 frozen rule strategies on ``sp500_pit`` with ``RiskLayer.from_db``.

    Parameters are frozen from ``config/strategies.yaml`` (no re-tuning); ``xs_momentum``
    uses ``top_quantile=0.10`` as in the PIT study design.
    """
    cfg = settings or EngineSettings()
    start_dt = datetime(start.year, start.month, start.day, 0, 0, tzinfo=UTC)
    end_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=UTC)
    enforce_holdout_guard(end_dt, holdout_start=cfg.holdout_start, allow_holdout=False)

    sp500_syms = membership.all_tickers_between(start, end)
    load_syms = sorted(set(sp500_syms) | {"SPY"})
    bars = load_adjusted_bars(engine, symbols=load_syms, start=start_dt, end=end_dt)

    req_cols = [
        "sma_50",
        "sma_200",
        "adx_14",
        "rvol_20",
        "mom_12_1",
        "bb_lower_20_2",
        "bb_mid_20",
        "rsi_2",
        "atr_14",
        "donchian_high_20",
        "donchian_low_20",
        "donchian_high_10",
        "donchian_low_10",
        "atr_20",
    ]
    feats = load_stored_features(
        engine,
        version=1,
        universe=SP500_UNIVERSE_NAME,
        symbols=load_syms,
        start=start_dt,
        end=end_dt,
        columns=req_cols,
    )

    risk_layer = RiskLayer.from_db(engine)
    cm = CostModel.from_yaml()
    etfs = load_etf_symbols()

    # Instantiate frozen-parameter strategies from config/strategies.yaml with PIT membership
    tma = replace(
        TrendMaAdxStrategy.from_yaml(),
        name="trend_ma_adx_sp500",
        membership_by_date=membership.members_as_of,
    )
    xs = replace(
        XsMomentumStrategy.from_yaml(),
        name="xs_momentum_sp500",
        top_quantile=0.10,
        trade_etfs=False,
        etf_symbols=etfs,
        membership_by_date=membership.members_as_of,
    )
    bb = replace(
        BbRsi2MeanRevStrategy.from_yaml(),
        name="bb_rsi2_meanrev_sp500",
        membership_by_date=membership.members_as_of,
    )
    don = replace(
        DonchianTurtleStrategy.from_yaml(),
        name="donchian_turtle_sp500",
        membership_by_date=membership.members_as_of,
    )

    rule_specs: list[tuple[str, Strategy]] = [
        ("trend_ma_adx", tma),
        ("xs_momentum", xs),
        ("bb_rsi2_meanrev", bb),
        ("donchian_turtle", don),
    ]
    results: dict[str, PersistedBacktestRun] = {}
    for key, strat in rule_specs:
        extra_params: dict[str, Any] = {
            "universe": SP500_UNIVERSE_NAME,
            "base_strategy": key,
            "frozen_config": True,
            "risk_layer_applied": True,
        }
        if key == "xs_momentum":
            extra_params["top_quantile"] = 0.10
        run = run_and_persist_backtest(
            engine,
            strat.name,
            strategy=strat,
            params=extra_params,
            cost_model=cm,
            start=start,
            end=end,
            initial_equity=100_000.0,
            feature_set_version=1,
            universe=SP500_UNIVERSE_NAME,
            seed=seed,
            n_trials=1,
            allow_holdout=False,
            reports_root=reports_root,
            settings=cfg,
            bars_override=bars,
            feats_override=feats,
            risk_layer=risk_layer,
        )
        results[key] = run
        logger.info(
            "sp500_rule_strategy_done",
            strategy=strat.name,
            run_id=str(run.run_id),
            net_cagr=run.metrics["net"]["cagr"],
            net_sharpe=run.metrics["net"]["sharpe"],
            max_dd=run.metrics["net"]["max_drawdown"],
            avg_exp=run.metrics["net"]["avg_exposure"],
        )
    return results


def run_sp500_lgbm_ranker_v1(
    engine: Engine,
    membership: SP500Membership,
    *,
    start: date = date(2016, 1, 1),
    end: date = date(2024, 12, 31),
    tracking_uri: str,
    reports_dir: Path = Path("reports"),
    model_card_path: Path = Path("docs/model_cards/lgbm_ranker_sp500_v1.md"),
    seed: int = 42,
) -> dict[str, Any]:
    """Retrain ``lgbm_ranker`` (v1 features) on ``sp500_pit`` with identical hyperparams & CV.

    Logs a new MLflow version tagged ``universe=sp500_pit`` and ``feature_set_version=1``,
    WITHOUT moving ``@production``.
    """
    start_dt = datetime(start.year, start.month, start.day, 0, 0, tzinfo=UTC)
    end_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=UTC)
    sp500_syms = membership.all_tickers_between(start, end)
    load_syms = sorted(set(sp500_syms) | {"SPY"})

    bars = load_adjusted_bars(engine, symbols=load_syms, start=start_dt, end=end_dt)
    feats = load_stored_features(
        engine,
        version=1,
        universe=SP500_UNIVERSE_NAME,
        symbols=load_syms,
        start=start_dt,
        end=end_dt,
    )
    mask = build_pit_membership_mask(bars.index, membership)
    risk_layer = RiskLayer.from_db(engine)

    # Ensure model card exists before MLflow logs it as an artefact
    model_card_path.parent.mkdir(parents=True, exist_ok=True)
    if not model_card_path.is_file():
        model_card_path.write_text(
            "# Model Card: `lgbm_ranker` (v1 features, `sp500_pit` universe)\n\n"
            "Populated upon training completion.\n",
            encoding="utf-8",
        )

    res = train_and_register_lgbm_ranker(
        engine,
        start=start,
        end=end,
        tracking_uri=tracking_uri,
        reports_dir=reports_dir,
        model_card_path=model_card_path,
        feature_set_version=1,
        universe=SP500_UNIVERSE_NAME,
        n_splits=5,
        top_n=10,
        top_quantile=0.10,
        membership_mask=mask,
        membership_by_date=membership.members_as_of,
        bars_override=bars,
        features_override=feats,
        risk_layer=risk_layer,
        seed=seed,
        promote_alias=None,  # do not promote to @production without a manual review
        oof_signal_strategy=SP500_LGBM_OOF_STRATEGY,
        backtest_strategy_name="lgbm_ranker_sp500_v1",
        report_filename="lgbm_ranker_sp500_v1.md",
        oof_scores_path=SP500_LGBM_OOF_PARQUET,
        persist_backtest=True,
    )
    return res


def run_sp500_lazy_prices(
    engine: Engine,
    membership: SP500Membership,
    *,
    start: date = date(2016, 1, 1),
    end: date = date(2024, 12, 31),
    reports_root: Path = Path("reports/runs"),
    settings: EngineSettings | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run ``lazy_prices`` (configured embedding backend + TF-IDF baseline) on ``sp500_pit``."""
    cfg = settings or EngineSettings()
    start_dt = datetime(start.year, start.month, start.day, 0, 0, tzinfo=UTC)
    end_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=UTC)
    enforce_holdout_guard(end_dt, holdout_start=cfg.holdout_start, allow_holdout=False)

    sp500_syms = membership.all_tickers_between(start, end)
    load_syms = sorted(set(sp500_syms) | {"SPY"})
    bars = load_adjusted_bars(engine, symbols=load_syms, start=start_dt, end=end_dt)

    sec_df, emb_map = load_10k_sections_from_db(
        engine, start=start_dt, end=end_dt, embedding_model="local_hashing_v1"
    )
    sp500_set = set(sp500_syms)
    if not sec_df.empty:
        sec_df = sec_df.loc[sec_df["symbol"].isin(sp500_set)].copy()
    sims_df = compute_lazy_prices_similarities(sec_df, embeddings_map=emb_map)
    if sims_df.empty:
        raise ValueError("No 10-K YoY filing pairs found in DB for sp500_pit lazy_prices.")

    first_ts = pd.Timestamp(sims_df["available_at"].min())
    first_ts = first_ts.tz_convert("UTC") if first_ts.tzinfo else first_ts.tz_localize("UTC")
    active_bars = bars.loc[bars.index.get_level_values("ts") >= first_ts]
    risk_layer = RiskLayer.from_db(engine)
    cm = CostModel.from_yaml()

    runs: dict[str, PersistedBacktestRun] = {}
    for variant, strat_name, score_col in [
        ("embedding", "lazy_prices_sp500", "embedding_similarity"),
        ("tfidf_baseline", "lazy_prices_sp500_tfidf", "tfidf_similarity"),
    ]:
        strat = LazyPricesStrategy(
            similarities_df=sims_df,
            score_column=score_col,  # type: ignore[arg-type]
            min_cross_section=5,
            strategy_name=strat_name,
            membership_by_date=membership.members_as_of,
        )
        run = run_and_persist_backtest(
            engine,
            strat_name,
            strategy=strat,
            params={
                "universe": SP500_UNIVERSE_NAME,
                "variant": variant,
                "score_column": score_col,
                "first_signal_date": str(first_ts.date()),
                "yoy_pairs_count": len(sims_df),
                "unique_symbols_with_yoy_pairs": int(sims_df["symbol"].nunique()),
                "risk_layer_applied": True,
            },
            cost_model=cm,
            start=first_ts.to_pydatetime(),
            end=end,
            initial_equity=100_000.0,
            feature_set_version=1,
            universe=SP500_UNIVERSE_NAME,
            seed=seed,
            n_trials=2,
            allow_holdout=False,
            reports_root=reports_root,
            settings=cfg,
            bars_override=active_bars,
            risk_layer=risk_layer,
        )
        runs[variant] = run

    return {
        "yoy_pairs": len(sims_df),
        "unique_symbols": int(sims_df["symbol"].nunique()),
        "sections_loaded": len(sec_df),
        "embeddings_loaded": len(emb_map),
        "first_signal_date": str(first_ts.date()),
        "runs": runs,
    }


def _fmt_pct(v: Any) -> str:
    if v is None or not pd.notna(v):
        return "N/A"
    return f"{float(v) * 100.0:.2f}%"


def _fmt_num(v: Any, dp: int = 2) -> str:
    if v is None or not pd.notna(v):
        return "N/A"
    return f"{float(v):.{dp}f}"


def _load_latest_run_metrics(
    engine: Engine, strategy_names: Sequence[str]
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with engine.connect() as conn:
        for name in strategy_names:
            row = conn.execute(
                text(
                    """
                    SELECT r.id, r.strategy, r.start, r."end", r.params, res.metrics
                    FROM backtest_runs r
                    JOIN backtest_results res ON res.run_id = r.id
                    WHERE r.strategy = :name AND r.status = 'completed'
                    ORDER BY r.created_at DESC
                    LIMIT 1
                    """
                ),
                {"name": name},
            ).first()
            if row is not None:
                out[name] = {
                    "run_id": str(row.id),
                    "strategy": str(row.strategy),
                    "start": str(row.start)[:10],
                    "end": str(row.end)[:10],
                    "params": dict(row.params or {}),
                    "metrics": dict(row.metrics or {}),
                }
    return out


def write_sp500_universe_report(
    engine: Engine,
    *,
    audit_path: Path = Path("data/sp500/ingestion_audit.json"),
    output_path: Path = Path("reports/sp500_universe.md"),
    extra_notes: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``reports/sp500_universe.md`` comparing core-53 vs ``sp500_pit`` strategies."""
    audit: dict[str, Any] = (
        json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    )
    pairs = [
        ("trend_ma_adx", "trend_ma_adx", "trend_ma_adx_sp500"),
        ("xs_momentum", "xs_momentum", "xs_momentum_sp500"),
        ("bb_rsi2_meanrev", "bb_rsi2_meanrev", "bb_rsi2_meanrev_sp500"),
        ("donchian_turtle", "donchian_turtle", "donchian_turtle_sp500"),
        ("lgbm_ranker (v1 OOF)", "lgbm_ranker", "lgbm_ranker_sp500_v1"),
        ("lazy_prices (emb)", "lazy_prices", "lazy_prices_sp500"),
        ("lazy_prices (TF-IDF)", "lazy_prices_tfidf", "lazy_prices_sp500_tfidf"),
    ]
    all_names = [n for _, c, s in pairs for n in (c, s)]
    runs = _load_latest_run_metrics(engine, all_names)

    side_rows: list[str] = []
    gap_rows: list[str] = []
    cap_rows: list[str] = []
    for label, core_name, sp_name in pairs:
        c_run = runs.get(core_name)
        s_run = runs.get(sp_name)
        for univ_lbl, r in (("Core-53", c_run), ("sp500_pit", s_run)):
            if r is None:
                continue
            m = r["metrics"]["net"]
            side_rows.append(
                f"| {label} | {univ_lbl} | {r['run_id'][:8]} | `{r['start']}..{r['end']}` | "
                f"{_fmt_pct(m.get('cagr'))} | {_fmt_pct(m.get('annualised_volatility'))} | "
                f"{_fmt_num(m.get('sharpe'))} | {_fmt_num(m.get('sortino'))} | "
                f"{_fmt_pct(m.get('max_drawdown'))} | {_fmt_num(m.get('turnover'))}x | "
                f"{_fmt_pct(m.get('avg_exposure'))} | {_fmt_num(m.get('beta_to_spy'))} | "
                f"{_fmt_num(m.get('deflated_sharpe_ratio'), 3)} |"
            )
        if c_run and s_run:
            cm = c_run["metrics"]["net"]
            sm = s_run["metrics"]["net"]
            cagr_gap = (float(cm["cagr"]) - float(sm["cagr"])) * 100.0
            sh_gap = float(cm["sharpe"]) - float(sm["sharpe"])
            dd_gap = (float(cm["max_drawdown"]) - float(sm["max_drawdown"])) * 100.0
            gap_rows.append(
                f"| {label} | {float(cm['cagr']) * 100:.2f}% | {float(sm['cagr']) * 100:.2f}% | "
                f"**{cagr_gap:+.2f}%** | {float(cm['sharpe']):.2f} | {float(sm['sharpe']):.2f} | "
                f"**{sh_gap:+.2f}** | {dd_gap:+.2f}% |"
            )
        if s_run:
            rc = s_run["params"].get("risk_cap_stats") or {}
            cap_rows.append(
                f"| {label} | {_fmt_pct(s_run['metrics']['net'].get('avg_exposure'))} | "
                f"{rc.get('pct_days_caps_bind', 0.0):.2f}% | "
                f"{rc.get('pct_days_max_symbol_weight', 0.0):.2f}% | "
                f"{rc.get('pct_days_max_sector_weight', 0.0):.2f}% | "
                f"{rc.get('pct_days_max_gross_exposure', 0.0):.2f}% | "
                f"{rc.get('pct_days_max_net_exposure', 0.0):.2f}% | "
                f"{rc.get('pct_days_drawdown_halve_exposure', 0.0):.2f}% | "
                f"{rc.get('pct_days_drawdown_pause_entries', 0.0):.2f}% |"
            )

    sec_dist = audit.get("sector_distribution") or {}
    sec_lines = [f"| {k} | {v} |" for k, v in sorted(sec_dist.items())]
    missing_list = audit.get("research_missing_tickers") or []
    partial_list = audit.get("research_partial_tickers") or []
    unknown_list = audit.get("unknown_sector_tickers") or []

    bars_daily_total = audit.get("db_bars_daily_total")
    bars_adj_total = audit.get("db_bars_daily_adj_sp500")
    ca_total = audit.get("db_corporate_actions_total")
    bars_daily_str = f"{bars_daily_total:,}" if isinstance(bars_daily_total, int) else "N/A"
    bars_adj_str = f"{bars_adj_total:,}" if isinstance(bars_adj_total, int) else "N/A"
    ca_str = f"{ca_total:,}" if isinstance(ca_total, int) else "N/A"
    unknown_str = ", ".join(unknown_list) if unknown_list else "None"
    side_header = (
        "| Strategy | Universe | Run ID | Period | Net CAGR | Ann Vol | Sharpe "
        "| Sortino | Max DD | Turnover | Avg Exp | SPY Beta | DSR |"
    )
    gap_header = (
        "| Strategy | Core-53 CAGR | `sp500_pit` CAGR | CAGR Gap "
        "| Core-53 Sharpe | `sp500_pit` Sharpe | Sharpe Gap | Max DD Gap |"
    )
    cap_header = (
        "| Strategy (`sp500_pit`) | Avg Gross Exp | % Days Any Cap Binds "
        "| Symbol 10% | Sector 30% | Gross 1.5 | Net 1.0 | DD Halve (-10%) | DD Pause (-20%) |"
    )

    lines = [
        "# Point-in-Time S&P 500 Universe Report",
        "",
        "## Verdict",
        "",
        "> **Use the `sp500_pit` numbers.** The legacy Core-53 universe",
        "> (`config/universe.yaml`) was hand-selected in 2026 with hindsight and suffers from",
        "> severe survivorship bias. Every strategy below is evaluated with frozen parameters",
        "> from `config/strategies.yaml` (no re-tuning), strict point-in-time membership",
        "> (`snapshot <= t`, forced exit on removal), member-only cross-sectional features, and",
        "> `RiskLayer.from_db` caps (10% symbol, 30% sector including `Unknown`, 1.5 gross,",
        "> 1.0 net, drawdown halve/pause).",
        "",
        "## 1. Universe, Data Ingestion, Alias, and Sector Audit",
        "",
        f"- Git Commit: `{get_git_hash()}`",
        "- Research Window (Pre-Holdout): 2016-01-01 to 2024-12-31 (`< HOLDOUT_START`)",
        f"- Ingested Market Data Span: `{audit.get('start_date', '2016-01-01')}` to "
        f"`{audit.get('end_date', 'N/A')}` (latest membership snapshot: "
        f"`{audit.get('latest_snapshot_date', 'N/A')}`)",
        "- Membership Source: `fja05680/sp500` historical snapshots + live Wikipedia "
        "`#constituents` snapshot + `config/sp500_aliases.yaml`",
        f"- Canonical Historical S&P 500 Tickers (2016-2026): "
        f"`{audit.get('total_canonical_sp500_tickers', 'N/A')}` "
        f"(research window 2016-2024: `{audit.get('research_window_tickers', 'N/A')}`, "
        f"current active S&P 500 members covered by 17:00 NY `daily-update`: "
        f"`{audit.get('current_active_sp500_members', 'N/A')}`)",
        f"- Raw DB Storage: `bars_daily` total rows = `{bars_daily_str}`, "
        f"`bars_daily_adj` S&P 500 rows = `{bars_adj_str}`, "
        f"`corporate_actions` total rows = `{ca_str}`, "
        f"DQ errors = `{audit.get('dq_errors_count', 'N/A')}`",
        f"- Ticker Rename & Reuse Handling (`config/sp500_aliases.yaml`): "
        f"`{audit.get('canonical_renames_count', 0)}` canonical 1:1 renames (e.g. `FI -> FISV`, "
        f"`FB -> META`, `MMC -> MRSH`, `BK -> BNY`), "
        f"`{len(audit.get('stitched_renames') or [])}` stitched 1:1 renames "
        "(`TSO->ANDV`, `CDAY->DAY`, `MYL->VTRS`, `DISCA->WBD`, `COG->CTRA`, `CBS->VIAC`), "
        f"`{audit.get('reused_tickers_rules_count', 0)}` reused-ticker guards "
        "(e.g. `SNDK` split into `SNDK_2016` <= 2016-05-12 vs `SNDK` >= 2025-02-13; "
        "unrelated post-delisting bars dropped for `STI`, `TE`, `SE`, `MON`, `PX`, `XL`, `LB`; "
        "pre-merger Contura Energy dropped from `CTRA`; mismatched `PARA` excluded).",
        f"- Usable Alpaca SIP Coverage (2016-2024): "
        f"`{audit.get('research_usable_tickers', 'N/A')} / "
        f"{audit.get('research_window_tickers', 'N/A')}` "
        f"(missing: `{audit.get('research_missing_tickers_count', 0)}`, "
        f"partial >15d gap: `{audit.get('research_partial_tickers_count', 0)}`)",
        f"- SEC EDGAR CIK & SIC Sector Coverage (2016-2026): "
        f"CIK mapped = `{audit.get('cik_mapped_count', 'N/A')}` "
        f"({audit.get('cik_coverage_pct', 0.0):.2f}%), "
        f"SIC sector mapped = `{audit.get('sector_mapped_count', 'N/A')}` "
        f"({audit.get('sector_coverage_pct', 0.0):.2f}%; research window: "
        f"{audit.get('research_sector_coverage_pct', 0.0):.2f}%), "
        f"`Unknown` = `{len(unknown_list)}` (`{unknown_str}`).",
        "",
        "### Sector Breakdown (SEC EDGAR 4-Digit SIC -> `config/sic_sectors.yaml`)",
        "",
        "| Sector | Tickers |",
        "|---|---:|",
        *sec_lines,
        "",
        "## 2. Core-53 vs `sp500_pit` Side-by-Side (After Costs, 2016-2024)",
        "",
        side_header,
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *side_rows,
        "",
        "## 3. Quantified Survivorship-Bias Gap (`Core-53` minus `sp500_pit`)",
        "",
        gap_header,
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *gap_rows,
        "",
        "## 4. Aggregate Exposure & Risk-Layer Cap Binding on `sp500_pit`",
        "",
        cap_header,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *cap_rows,
        "",
    ]

    if extra_notes:
        lines.extend(["## 5. ML (`lgbm_ranker` v1) & 10-K (`lazy_prices`) Coverage Details", ""])
        for k, v in extra_notes.items():
            lines.append(f"- **{k}:** {v}")
        lines.append("")

    lines.extend(
        [
            "## 6. Remaining Missing & Partial Tickers (2016-2024 Research Window)",
            "",
            f"- Missing / Zero-Usable-Bar Tickers ({len(missing_list)}): "
            + (", ".join(f"`{s}`" for s in missing_list) if missing_list else "None."),
            "",
        ]
    )
    if partial_list:
        lines.extend(
            [
                "### Partial Coverage Tickers (>15d Gap vs Membership Span, "
                f"{len(partial_list)} tickers)",
                "",
                "| Symbol | Member Span | Alpaca Bar Span | Rows |",
                "|---|---|---|---:|",
            ]
        )
        for p in partial_list[:50]:
            lines.append(
                f"| `{p['symbol']}` | `{p['member_start']}..{p['member_end']}` | "
                f"`{p['bar_min']}..{p['bar_max']}` | {p['rows']} |"
            )
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
