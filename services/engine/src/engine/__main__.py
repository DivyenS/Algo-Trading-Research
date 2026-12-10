"""CLI entrypoint for the engine service (``python -m engine <command>``)."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from common.db import create_db_engine
from common.logging import bind_run_id, configure_logging
from engine.backtest.runner import run_and_persist_backtest
from engine.feature_store import build_and_store_features
from engine.meta.model import train_and_register_meta_labeller
from engine.ml.hmm_regime import train_and_register_hmm_regime
from engine.ml.lgbm_ranker import train_and_register_lgbm_ranker
from engine.ml.seq_triple_barrier import persist_seq_triple_barrier_from_mlflow
from engine.portfolio.runner import (
    DEFAULT_COMBINED_STRATEGIES,
    run_combined_portfolio_backtest,
)
from engine.reports.rule_reports import run_all_rule_backtests_and_reports, run_sizing_comparison
from engine.settings import EngineSettings
from engine.sp500 import run_sp500_xs_momentum_study
from engine.sp500_research import (
    build_sp500_v1_features,
    load_sp500_membership,
    run_sp500_frozen_rule_strategies,
    run_sp500_lazy_prices,
    run_sp500_lgbm_ranker_v1,
    write_sp500_universe_report,
)
from engine.strategies import list_strategies


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``python -m engine``."""
    parser = argparse.ArgumentParser(prog="engine", description="Research & signal engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    feat = sub.add_parser("features", help="Build and store feature matrix into features table")
    feat.add_argument("--version", type=int, default=None, help="FEATURE_SET_VERSION")
    feat.add_argument("--symbols", type=str, default=None, help="Optional comma-separated symbols")

    bt = sub.add_parser(
        "backtest",
        help="Run a strategy backtest, persist to DB, and write reports/runs/<run_id>/ artefacts",
    )
    bt.add_argument(
        "--strategy",
        "-s",
        type=str,
        required=True,
        help=f"Registered strategy name (available: {', '.join(list_strategies())})",
    )
    bt.add_argument(
        "--start", type=str, default=None, help="Start date YYYY-MM-DD (default HISTORY_START)"
    )
    bt.add_argument(
        "--end", type=str, default=None, help="End date YYYY-MM-DD (default < HOLDOUT_START)"
    )
    bt.add_argument("--symbols", type=str, default=None, help="Optional comma-separated symbols")
    bt.add_argument("--initial-equity", type=float, default=100_000.0, help="Starting capital USD")
    bt.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    bt.add_argument("--n-trials", type=int, default=1, help="Number of trials for Deflated Sharpe")
    bt.add_argument("--version", type=int, default=None, help="FEATURE_SET_VERSION")
    bt.add_argument(
        "--allow-holdout",
        action="store_true",
        help="Allow running on >= HOLDOUT_START (reserved for final evaluation only)",
    )

    rule_p = sub.add_parser(
        "rule-reports",
        help="Run all 5 pre-holdout strategy backtests and sizing comparison reports",
    )
    rule_p.add_argument(
        "--reports-dir", type=str, default="reports", help="Output reports directory"
    )
    rule_p.add_argument(
        "--bootstrap-paths",
        type=int,
        default=3000,
        help="Bootstrap paths for the sizing comparison",
    )

    pb = sub.add_parser(
        "portfolio-backtest",
        help="Run equal-risk combined portfolio with risk caps and store results",
    )
    pb.add_argument(
        "--strategies",
        type=str,
        default=None,
        help=(
            "Comma-separated strategies to combine "
            f"(default: {','.join(DEFAULT_COMBINED_STRATEGIES)}). "
            "Late-starting OOS strategies (lgbm_ranker, lazy_prices, llm_pead) receive 0 weight "
            "before their first OOS date. seq_triple_barrier & meta_labeller are excluded."
        ),
    )
    pb.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional BacktestRun.strategy label (default auto-selected from strategy set)",
    )
    pb.add_argument("--seed", type=int, default=42, help="Random seed")

    seq_p = sub.add_parser(
        "persist-seq-backtest",
        help=(
            "Persist seq_triple_barrier 2023-2024 validation backtest from registered MLflow "
            "ONNX model (tagged in_sample_tuned=True, CPU-only)"
        ),
    )
    seq_p.add_argument("--tracking-uri", type=str, default=None, help="MLflow tracking URI")
    seq_p.add_argument(
        "--model-uri",
        type=str,
        default="models:/seq_triple_barrier@production",
        help="MLflow model URI",
    )
    seq_p.add_argument("--seed", type=int, default=42, help="Random seed")

    sp = sub.add_parser(
        "sp500-momentum",
        help="Run point-in-time S&P 500 xs_momentum study",
    )
    sp.add_argument("--data-dir", type=str, default="data/sp500", help="Cached S&P 500 data dir")
    sp.add_argument("--reports-dir", type=str, default="reports", help="Output reports directory")
    sp.add_argument("--force-download", action="store_true", help="Re-download Alpaca S&P 500 bars")

    sp_feat = sub.add_parser(
        "sp500-features",
        help="Build FEATURE_SET_VERSION=1 for universe=sp500_pit (leaving core untouched)",
    )
    sp_feat.add_argument("--data-dir", type=str, default="data/sp500")

    sp_res = sub.add_parser(
        "sp500-research",
        help="Run frozen rule strategies, lgbm v1, lazy_prices, and report on sp500_pit",
    )
    sp_res.add_argument(
        "--step",
        choices=["rules", "lgbm", "lazy_prices", "report", "all"],
        default="all",
        help="Which research step to execute",
    )
    sp_res.add_argument("--data-dir", type=str, default="data/sp500")
    sp_res.add_argument("--reports-dir", type=str, default="reports")
    sp_res.add_argument("--tracking-uri", type=str, default=None)
    sp_res.add_argument("--seed", type=int, default=42)

    hmm = sub.add_parser(
        "train-hmm",
        help="Fit Gaussian HMM (3 vs 4 states by BIC), save regimes, register in MLflow",
    )
    hmm.add_argument("--seed", type=int, default=42, help="Random seed")
    hmm.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (defaults to MLFLOW_TRACKING_URI)",
    )
    hmm.add_argument(
        "--model-card",
        type=str,
        default="docs/model_cards/hmm_regime.md",
        help="Path to HMM model card",
    )

    lgbm_p = sub.add_parser(
        "train-lgbm",
        help="Run purged walk-forward CV, SHAP report, and register lgbm_ranker in MLflow",
    )
    lgbm_p.add_argument("--seed", type=int, default=42, help="Random seed")
    lgbm_p.add_argument("--tracking-uri", type=str, default=None, help="MLflow tracking URI")
    lgbm_p.add_argument("--reports-dir", type=str, default="reports", help="Reports directory")
    lgbm_p.add_argument(
        "--model-card",
        type=str,
        default="docs/model_cards/lgbm_ranker.md",
        help="Path to lgbm_ranker model card",
    )

    meta_p = sub.add_parser(
        "train-meta",
        help="Run pooled meta-labelling CV, ablation report, DB scores, and MLflow registration",
    )
    meta_p.add_argument("--seed", type=int, default=42, help="Random seed")
    meta_p.add_argument("--p-min", type=float, default=0.55, help="Minimum probability threshold")
    meta_p.add_argument("--tracking-uri", type=str, default=None, help="MLflow tracking URI")
    meta_p.add_argument("--reports-dir", type=str, default="reports", help="Reports directory")
    meta_p.add_argument(
        "--model-card",
        type=str,
        default="docs/model_cards/meta_labeller.md",
        help="Path to meta_labeller model card",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute an engine CLI subcommand."""
    args = build_parser().parse_args(argv)
    settings = EngineSettings()
    configure_logging("engine", settings.log_level)
    bind_run_id()

    engine = create_db_engine(settings)
    try:
        if args.command == "features":
            ver = args.version if args.version is not None else settings.feature_set_version
            syms = (
                [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
                if args.symbols
                else None
            )
            summary = build_and_store_features(engine, version=ver, symbols=syms)
            print(
                f"Features v{summary.version} stored: symbols={summary.symbols_count}, "
                f"rows={summary.rows_stored}, cols={summary.feature_count}, "
                f"hash={summary.frame_hash[:16]}, compute={summary.compute_seconds:.2f}s, "
                f"persist={summary.persist_seconds:.2f}s, total={summary.total_seconds:.2f}s"
            )
            return 0

        if args.command == "backtest":
            syms = (
                [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
                if args.symbols
                else None
            )
            start_d = date.fromisoformat(args.start) if args.start else None
            end_d = date.fromisoformat(args.end) if args.end else None
            result = run_and_persist_backtest(
                engine,
                args.strategy,
                symbols=syms,
                start=start_d,
                end=end_d,
                initial_equity=args.initial_equity,
                feature_set_version=args.version,
                seed=args.seed,
                n_trials=args.n_trials,
                allow_holdout=args.allow_holdout,
                settings=settings,
            )
            net = result.metrics["net"]
            gross = result.metrics["gross"]
            costs = result.metrics["costs"]
            gross_vol = gross["annualised_volatility"] * 100
            net_vol = net["annualised_volatility"] * 100
            print(
                f"Backtest {result.strategy} [{result.run_id}] (git={result.git_hash}, "
                f"{result.start.date()}..{result.end.date()})\n"
                f"  GROSS: CAGR={gross['cagr'] * 100:.2f}%  Vol={gross_vol:.2f}%  "
                f"Sharpe={gross['sharpe']:.2f}  MaxDD={gross['max_drawdown'] * 100:.2f}%\n"
                f"  NET:   CAGR={net['cagr'] * 100:.2f}%  Vol={net_vol:.2f}%  "
                f"Sharpe={net['sharpe']:.2f}  Sortino={net['sortino']:.2f}  "
                f"MaxDD={net['max_drawdown'] * 100:.2f}% ({net['max_drawdown_duration']}d)  "
                f"DSR={net['deflated_sharpe_ratio']:.3f}\n"
                f"  COSTS: trade=${costs['total_trade_costs']:.2f}  "
                f"borrow=${costs['total_borrow_costs']:.2f}  "
                f"total=${costs['total_costs']:.2f}\n"
                f"  ARTEFACTS: {result.artefact_dir}"
            )
            return 0

        if args.command == "rule-reports":
            rep_dir = Path(args.reports_dir)
            runs = run_all_rule_backtests_and_reports(
                engine, reports_dir=rep_dir, settings=settings
            )
            for name, run in runs.items():
                net_m = run.metrics["net"]
                print(
                    f"[{name:16s}] run_id={run.run_id}  Net CAGR={net_m['cagr'] * 100:6.2f}%  "
                    f"Sharpe={net_m['sharpe']:5.2f}  MaxDD={net_m['max_drawdown'] * 100:6.2f}%  "
                    f"DSR={net_m['deflated_sharpe_ratio']:.3f}"
                )
            sizing_rows = run_sizing_comparison(
                engine,
                output_path=rep_dir / "sizing_comparison.md",
                settings=settings,
                n_bootstrap_paths=args.bootstrap_paths,
            )
            out_md = rep_dir / "sizing_comparison.md"
            print(f"sizing comparison written ({len(sizing_rows)} methods): {out_md}")
            return 0

        if args.command == "portfolio-backtest":
            strat_list = (
                [s.strip() for s in args.strategies.split(",") if s.strip()]
                if args.strategies
                else list(DEFAULT_COMBINED_STRATEGIES)
            )
            res = run_combined_portfolio_backtest(
                engine,
                strategy_names=strat_list,
                run_name=args.name,
                seed=args.seed,
                settings=settings,
            )
            net_m = res.metrics["net"]
            gross_m = res.metrics["gross"]
            avg_gross = net_m["avg_exposure"] * 100
            print(
                f"Combined Portfolio [{res.strategy}] [{res.run_id}] (git={res.git_hash}, "
                f"{res.start.date()}..{res.end.date()})\n"
                f"  STRATEGIES: {', '.join(strat_list)}\n"
                f"  GROSS: CAGR={gross_m['cagr'] * 100:.2f}%  Sharpe={gross_m['sharpe']:.2f}  "
                f"MaxDD={gross_m['max_drawdown'] * 100:.2f}%\n"
                f"  NET:   CAGR={net_m['cagr'] * 100:.2f}%  Sharpe={net_m['sharpe']:.2f}  "
                f"Sortino={net_m['sortino']:.2f}  MaxDD={net_m['max_drawdown'] * 100:.2f}%  "
                f"AvgGross={avg_gross:.1f}%  DSR={net_m['deflated_sharpe_ratio']:.3f}"
            )
            return 0

        if args.command == "persist-seq-backtest":
            uri = args.tracking_uri or settings.mlflow_tracking_uri
            seq_res = persist_seq_triple_barrier_from_mlflow(
                engine,
                tracking_uri=uri,
                model_uri=args.model_uri,
                seed=args.seed,
            )
            net_m = seq_res.metrics["net"]
            gross_m = seq_res.metrics["gross"]
            print(
                f"Persisted seq_triple_barrier [{seq_res.run_id}] (in_sample_tuned=True, "
                f"{seq_res.start.date()}..{seq_res.end.date()})\n"
                f"  GROSS: CAGR={gross_m['cagr'] * 100:.2f}%  Sharpe={gross_m['sharpe']:.2f}\n"
                f"  NET:   CAGR={net_m['cagr'] * 100:.2f}%  Sharpe={net_m['sharpe']:.2f}  "
                f"Sortino={net_m['sortino']:.2f}  MaxDD={net_m['max_drawdown'] * 100:.2f}%  "
                f"AvgGross={net_m['avg_exposure'] * 100:.2f}%"
            )
            return 0

        if args.command == "sp500-momentum":
            sp_summary = run_sp500_xs_momentum_study(
                engine,
                data_dir=Path(args.data_dir),
                reports_dir=Path(args.reports_dir),
                settings=settings,
                force_download=args.force_download,
            )
            c_n = sp_summary["core_net"]
            s20_n = sp_summary["sp500_top20_net"]
            s10_n = sp_summary["sp500_top10_net"]
            c_cagr, c_sh, c_dd = c_n["cagr"] * 100, c_n["sharpe"], c_n["max_drawdown"] * 100
            s20_cagr = s20_n["cagr"] * 100
            s20_sh = s20_n["sharpe"]
            s20_dd = s20_n["max_drawdown"] * 100
            s10_cagr = s10_n["cagr"] * 100
            s10_sh = s10_n["sharpe"]
            s10_dd = s10_n["max_drawdown"] * 100
            print(
                f"S&P 500 PIT xs_momentum study complete -> {sp_summary['report_path']}\n"
                f"  Tickers requested={sp_summary['requested_sp500_tickers']}, "
                f"missing={sp_summary['missing_count']}, partial={sp_summary['partial_count']}\n"
                f"  Core 53 (Top 20%):     Net CAGR={c_cagr:.2f}%  "
                f"Sharpe={c_sh:.2f}  MaxDD={c_dd:.2f}%\n"
                f"  S&P 500 PIT (Top 20%): Net CAGR={s20_cagr:.2f}%  "
                f"Sharpe={s20_sh:.2f}  MaxDD={s20_dd:.2f}%\n"
                f"  S&P 500 PIT (Top 10%): Net CAGR={s10_cagr:.2f}%  "
                f"Sharpe={s10_sh:.2f}  MaxDD={s10_dd:.2f}%  "
                f"(run_id={sp_summary['sp500_top10_run_id']})"
            )
            return 0

        if args.command == "train-hmm":
            end_d = date(settings.holdout_start.year - 1, 12, 31)
            uri = args.tracking_uri or settings.mlflow_tracking_uri
            hmm_res = train_and_register_hmm_regime(
                engine,
                start=settings.history_start,
                end=end_d,
                tracking_uri=uri,
                model_card_path=Path(args.model_card),
                feature_set_version=settings.feature_set_version,
                seed=args.seed,
            )
            logged_info = hmm_res["logged"]
            print(
                f"hmm_regime trained & registered: n_states={hmm_res['n_states']}, "
                f"model_version={hmm_res['model_version']}, rows_stored={hmm_res['rows_stored']}, "
                f"mlflow_run={logged_info.run_id}, alias={logged_info.alias}"
            )
            for row in hmm_res["bic_comparison"]:
                print(
                    f"  K={int(row['n_states'])}: LL={row['log_likelihood']:.2f}  "
                    f"BIC={row['bic']:.2f}"
                )
            for st in hmm_res["state_summary"]:
                print(
                    f"  State {st['state']}: spy_ret={st['mean_spy_ret_1d'] * 100:+.3f}%/d  "
                    f"rvol20={st['mean_spy_rvol_20'] * 100:.1f}%  "
                    f"breadth={st['mean_breadth_above_sma50'] * 100:.1f}%  "
                    f"persist={st['persistence']:.3f}"
                )
            print("  Learned strategy weights:", hmm_res["state_strategy_weights"])
            return 0

        if args.command == "train-lgbm":
            end_d = date(settings.holdout_start.year - 1, 12, 31)
            uri = args.tracking_uri or settings.mlflow_tracking_uri
            lgbm_res = train_and_register_lgbm_ranker(
                engine,
                start=settings.history_start,
                end=end_d,
                tracking_uri=uri,
                reports_dir=Path(args.reports_dir),
                model_card_path=Path(args.model_card),
                feature_set_version=settings.feature_set_version,
                seed=args.seed,
            )
            li = lgbm_res["logged"]
            r_ic = lgbm_res["ranker_ic"]
            g_ic = lgbm_res["regression_ic"]
            rn = lgbm_res["ranker_net"]
            gn = lgbm_res["regression_net"]
            print(
                f"lgbm_ranker trained & registered: v{li.model_version} (@{li.alias}), "
                f"mlflow_run={li.run_id}, backtest_run={lgbm_res['persisted_run_id']}, "
                f"first_oos={lgbm_res['first_oos_date']}, "
                f"oof_scores_stored={lgbm_res['oof_scores_stored']:,}\n"
                f"  LambdaRank OOF: IC={r_ic['mean_ic']:+.4f} (t={r_ic['ic_tstat']:+.2f}), "
                f"D10-D1={lgbm_res['d10_d1_ranker'] * 100:+.3f}%, "
                f"Net CAGR={rn['cagr'] * 100:.2f}%, Sharpe={rn['sharpe']:.2f}, "
                f"MaxDD={rn['max_drawdown'] * 100:.2f}%\n"
                f"  Regression OOF: IC={g_ic['mean_ic']:+.4f} (t={g_ic['ic_tstat']:+.2f}), "
                f"D10-D1={lgbm_res['d10_d1_reg'] * 100:+.3f}%, "
                f"Net CAGR={gn['cagr'] * 100:.2f}%, Sharpe={gn['sharpe']:.2f}, "
                f"MaxDD={gn['max_drawdown'] * 100:.2f}%\n"
                f"  Report: {lgbm_res['report_path']}"
            )
            return 0

        if args.command == "sp500-features":
            end_d = date(settings.holdout_start.year - 1, 12, 31)
            mem = load_sp500_membership(Path(args.data_dir))
            summary = build_sp500_v1_features(
                engine,
                mem,
                start=settings.history_start,
                end=end_d,
                holdout_start=settings.holdout_start,
            )
            print(
                f"Built features v{summary.version} (universe={summary.universe}): "
                f"symbols={summary.symbols_count}, rows={summary.rows_stored:,}, "
                f"features={summary.feature_count}, hash={summary.frame_hash[:16]}..., "
                f"total={summary.total_seconds}s"
            )
            return 0

        if args.command == "sp500-research":
            end_d = date(settings.holdout_start.year - 1, 12, 31)
            data_dir = Path(args.data_dir)
            reports_dir = Path(args.reports_dir)
            mem = load_sp500_membership(data_dir)
            uri = args.tracking_uri or settings.mlflow_tracking_uri

            if args.step in ("rules", "all"):
                rule_runs = run_sp500_frozen_rule_strategies(
                    engine,
                    mem,
                    start=settings.history_start,
                    end=end_d,
                    reports_root=reports_dir / "runs",
                    settings=settings,
                    seed=args.seed,
                )
                for run in rule_runs.values():
                    mn = run.metrics["net"]
                    print(
                        f"  {run.strategy} ({run.run_id}): Net CAGR={mn['cagr'] * 100:.2f}%, "
                        f"Sharpe={mn['sharpe']:.2f}, MaxDD={mn['max_drawdown'] * 100:.2f}%, "
                        f"AvgExp={mn['avg_exposure'] * 100:.1f}%"
                    )

            if args.step in ("lgbm", "all"):
                lgbm_res = run_sp500_lgbm_ranker_v1(
                    engine,
                    mem,
                    start=settings.history_start,
                    end=end_d,
                    tracking_uri=uri,
                    reports_dir=reports_dir,
                    seed=args.seed,
                )
                rn = lgbm_res["ranker_net"]
                ic = lgbm_res["ranker_ic"]
                print(
                    f"  lgbm_ranker_sp500_v1 (run={lgbm_res['persisted_run_id']}, "
                    f"mlflow_v={lgbm_res['logged'].model_version}, "
                    f"alias={lgbm_res['logged'].alias}): "
                    f"IC={ic['mean_ic']:+.4f} (t={ic['ic_tstat']:+.2f}), "
                    f"Net CAGR={rn['cagr'] * 100:.2f}%, Sharpe={rn['sharpe']:.2f}, "
                    f"MaxDD={rn['max_drawdown'] * 100:.2f}%"
                )

            if args.step in ("lazy_prices", "all"):
                lp_res = run_sp500_lazy_prices(
                    engine,
                    mem,
                    start=settings.history_start,
                    end=end_d,
                    reports_root=reports_dir / "runs",
                    settings=settings,
                    seed=args.seed,
                )
                for var, run in lp_res["runs"].items():
                    mn = run.metrics["net"]
                    print(
                        f"  {run.strategy} [{var}] ({run.run_id}): "
                        f"Net CAGR={mn['cagr'] * 100:.2f}%, Sharpe={mn['sharpe']:.2f}, "
                        f"MaxDD={mn['max_drawdown'] * 100:.2f}% "
                        f"(pairs={lp_res['yoy_pairs']}, syms={lp_res['unique_symbols']})"
                    )

            if args.step in ("report", "all"):
                rpt = write_sp500_universe_report(
                    engine,
                    audit_path=data_dir / "ingestion_audit.json",
                    output_path=reports_dir / "sp500_universe.md",
                )
                print(f"Wrote {rpt}")
            return 0

        if args.command == "train-meta":
            end_d = date(settings.holdout_start.year - 1, 12, 31)
            uri = args.tracking_uri or settings.mlflow_tracking_uri
            meta_res = train_and_register_meta_labeller(
                engine,
                start=settings.history_start,
                end=end_d,
                tracking_uri=uri,
                reports_dir=Path(args.reports_dir),
                model_card_path=Path(args.model_card),
                feature_set_version=settings.feature_set_version,
                p_min=args.p_min,
                seed=args.seed,
            )
            li = meta_res["logged"]
            cv = meta_res["cv"]
            print(
                f"meta_labeller trained & registered: v{li.model_version} (@{li.alias}), "
                f"run_id={li.run_id}\n"
                f"  Events={meta_res['n_events']:,}, "
                f"signals_stored={meta_res['signals_stored']:,}, "
                f"meta_scores_stored={meta_res['meta_scores_stored']:,}\n"
                f"  PurgedKFold OOF: Brier {cv.brier_raw:.4f} -> {cv.brier_cal:.4f}, "
                f"ROC-AUC={cv.roc_auc_cal:.4f}, P={cv.precision:.3f}, "
                f"R={cv.recall:.3f}, F1={cv.f1:.3f}\n"
                f"  Report: {meta_res['report_path']}"
            )
            return 0

        return 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
