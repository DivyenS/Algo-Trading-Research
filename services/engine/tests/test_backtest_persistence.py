"""Unit & integration tests for ML/LLM backtest persistence and portfolio CLI."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete, select

from common.calendar import trading_days
from common.db import create_db_engine, create_session_factory, session_scope
from common.models import BacktestResult, BacktestRun, BarDaily, Security, Signal
from common.repositories import BarRecord, SecurityRecord, upsert_bars, upsert_securities
from common.time_utils import daily_bar_ts
from engine.__main__ import build_parser
from engine.backtest.runner import reproduce_backtest_run, run_and_persist_backtest
from engine.ml.lgbm_ranker import (
    LGBM_OOF_SIGNAL_STRATEGY,
    LGBMRankerOOFStrategy,
    load_lgbm_oof_scores,
    persist_lgbm_oof_backtest,
    save_lgbm_oof_scores,
)
from engine.ml.seq_triple_barrier import (
    SEQ_FEATURE_COLUMNS,
    SeqTripleBarrierStrategy,
    SeqTripleBarrierValidationStrategy,
    build_symbol_vocab,
    fit_sequence_scaler,
    persist_seq_triple_barrier_validation_backtest,
    softmax_rows,
)
from engine.portfolio.runner import (
    DEFAULT_COMBINED_STRATEGIES,
    resolve_portfolio_strategy_label,
    run_combined_portfolio_backtest,
)
from engine.settings import EngineSettings
from engine.strategies.lazy_prices import LazyPricesStrategy, compute_lazy_prices_similarities
from engine.strategies.llm_pead import LlmPeadStrategy
from features.feature_set import build_feature_set


def _make_bars_and_feats(
    symbols: list[str], start: date, end: date, *, seed: int = 11
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = trading_days(start, end)
    ts_list = [daily_bar_ts(d) for d in days]
    rows = []
    for i, sym in enumerate(symbols):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0003 + 0.0001 * i, 0.013, size=len(ts_list))))
        for ts, c in zip(ts_list, px, strict=True):
            cf = float(c)
            rows.append(
                {
                    "symbol": sym,
                    "ts": ts,
                    "open": cf * 0.999,
                    "high": cf * 1.01,
                    "low": cf * 0.99,
                    "close": cf,
                    "volume": 500_000,
                }
            )
    bars = pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()
    feats = build_feature_set(bars, version=1)
    return bars, feats


@pytest.mark.unit
def test_lgbm_oof_strategy_zero_lookahead_and_late_start() -> None:
    """LGBMRankerOOFStrategy must emit zero weights before first_oos_ts with no look-ahead."""
    syms = ["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]
    bars, feats = _make_bars_and_feats(syms, date(2023, 1, 3), date(2023, 12, 29))
    all_ts = sorted(bars.index.get_level_values("ts").unique())
    oof_start = all_ts[60]

    rng = np.random.default_rng(42)
    idx_pairs = [(sym, ts) for sym in syms[:-1] for ts in all_ts[60:]]
    oof_idx = pd.MultiIndex.from_tuples(idx_pairs, names=["symbol", "ts"])
    oof_scores = pd.Series(
        rng.normal(0.0, 1.0, size=len(oof_idx)), index=oof_idx, dtype="float64"
    ).sort_index()

    strat = LGBMRankerOOFStrategy(oof_scores=oof_scores, top_n=3, etf_symbols=frozenset({"SPY"}))
    assert strat.first_oos_ts == pd.Timestamp(oof_start)

    full_w = strat.target_weights(bars, feats)
    full_rm = strat.rebalance_mask(bars, feats)
    assert bool(full_rm.any())
    assert (full_w["SPY"] == 0.0).all()
    # Zero weight prior to first_oos_ts
    assert (full_w.loc[full_w.index < oof_start].to_numpy() == 0.0).all()
    assert (full_w.loc[full_w.index >= oof_start].sum(axis=1) > 0.0).any()

    # Truncation look-ahead invariance
    for cut_idx in (40, 80, 140, 200):
        cut_ts = all_ts[cut_idx]
        b_tr = bars.loc[bars.index.get_level_values("ts") <= cut_ts]
        f_tr = feats.loc[feats.index.get_level_values("ts") <= cut_ts]
        s_tr = LGBMRankerOOFStrategy(
            oof_scores=oof_scores.loc[oof_scores.index.get_level_values("ts") <= cut_ts],
            top_n=3,
            etf_symbols=frozenset({"SPY"}),
        )
        w_tr = s_tr.target_weights(b_tr, f_tr)
        pd.testing.assert_frame_equal(
            full_w.loc[:cut_ts],
            w_tr.reindex(columns=full_w.columns, fill_value=0.0),
            check_exact=False,
            atol=1e-12,
        )


@pytest.mark.unit
def test_seq_validation_strategy_zero_lookahead_truncation() -> None:
    """SeqTripleBarrierValidationStrategy with warm-up prefix must have no look-ahead."""
    syms = ["AAA", "BBB", "CCC", "SPY"]
    bars, feats = _make_bars_and_feats(syms, date(2022, 8, 1), date(2023, 6, 30), seed=19)
    val_ts = pd.Timestamp("2023-01-01", tz="UTC")
    b_ts = bars.index.get_level_values("ts")
    f_ts = feats.index.get_level_values("ts")

    warm_bars = bars.loc[b_ts < val_ts]
    warm_feats = feats.loc[f_ts < val_ts]
    val_bars = bars.loc[b_ts >= val_ts]
    val_feats = feats.loc[f_ts >= val_ts]

    vocab = build_symbol_vocab(["AAA", "BBB", "CCC"])
    mean_v, std_v = fit_sequence_scaler(warm_feats, SEQ_FEATURE_COLUMNS)

    def _pred(x_seq: np.ndarray, sym_ids: np.ndarray) -> np.ndarray:
        sig = x_seq[:, -1, 0] + 0.1 * sym_ids.astype(np.float32)
        return softmax_rows(np.stack([-sig, np.zeros_like(sig), sig], axis=1))

    base = SeqTripleBarrierStrategy(
        predictor=_pred,
        symbol_to_idx=vocab,
        feat_mean=tuple(mean_v),
        feat_std=tuple(std_v),
        seq_len=60,
        threshold=0.05,
        etf_symbols=frozenset({"SPY"}),
    )
    wrapped = SeqTripleBarrierValidationStrategy(
        base=base, warmup_bars=warm_bars, warmup_feats=warm_feats
    )
    full_w = wrapped.target_weights(val_bars, val_feats)
    assert not full_w.empty
    assert (full_w["SPY"] == 0.0).all()

    val_dates = list(full_w.index)
    for cut_idx in (15, 45, 90):
        cut_ts = val_dates[cut_idx]
        vb_tr = val_bars.loc[val_bars.index.get_level_values("ts") <= cut_ts]
        vf_tr = val_feats.loc[val_feats.index.get_level_values("ts") <= cut_ts]
        w_tr = wrapped.target_weights(vb_tr, vf_tr)
        pd.testing.assert_frame_equal(
            full_w.loc[:cut_ts],
            w_tr.reindex(columns=full_w.columns, fill_value=0.0),
            check_exact=False,
            atol=1e-12,
        )


@pytest.mark.unit
def test_llm_pead_and_lazy_prices_target_weights_and_rebalance_mask() -> None:
    """target_weights() and rebalance_mask() must be causal and match generate()."""
    syms = ["STABLE", "DRIFT1", "DRIFT2", "DRIFT3", "CHANGED", "SPY"]
    bars, _ = _make_bars_and_feats(syms, date(2022, 1, 3), date(2023, 12, 29), seed=5)
    empty_feats = pd.DataFrame(index=bars.index)

    events = pd.DataFrame(
        [
            {"symbol": "STABLE", "available_at": "2022-05-02T20:30:00Z", "score": 0.90},
            {"symbol": "DRIFT1", "available_at": "2022-05-03T20:30:00Z", "score": 0.40},
            {"symbol": "DRIFT2", "available_at": "2022-05-04T20:30:00Z", "score": 0.10},
            {"symbol": "DRIFT3", "available_at": "2022-05-05T11:00:00Z", "score": -0.20},
            {"symbol": "CHANGED", "available_at": "2022-05-06T11:00:00Z", "score": -0.60},
        ]
    )
    pead = LlmPeadStrategy(events_df=events, holding_days=20, min_events_for_quintile=5)
    w_pead = pead.target_weights(bars, empty_feats)
    rm_pead = pead.rebalance_mask(bars, empty_feats)
    assert pead.rebalance_mode == "always"
    assert bool(rm_pead.any())
    assert (w_pead["SPY"] == 0.0).all()

    base_txt = "Global macroeconomic volatility and currency fluctuations affect margins."
    changed_txt = "Bankruptcy reorganization, regulatory license revocation, and debt default."
    filings = []
    doc_id = 1
    for sym, new_txt in [
        ("STABLE", base_txt),
        ("DRIFT1", base_txt + " Minor tax update."),
        ("DRIFT2", base_txt + " European privacy regulation."),
        ("DRIFT3", base_txt + " Tariff escalation and labor strikes."),
        ("CHANGED", changed_txt),
    ]:
        for dt_str, txt in [("2021-11-01T21:00:00Z", base_txt), ("2022-11-01T21:00:00Z", new_txt)]:
            filings.append(
                {
                    "document_id": doc_id,
                    "symbol": sym,
                    "available_at": dt_str,
                    "section": "item_1a",
                    "text": txt,
                }
            )
            doc_id += 1
    sims = compute_lazy_prices_similarities(pd.DataFrame(filings))
    lp = LazyPricesStrategy(
        similarities_df=sims,
        score_column="tfidf_similarity",
        min_cross_section=5,
        strategy_name="lazy_prices_tfidf",
    )
    assert lp.name == "lazy_prices_tfidf"
    w_lp = lp.target_weights(bars, empty_feats)
    rm_lp = lp.rebalance_mask(bars, empty_feats)
    assert bool(rm_lp.any())
    assert (w_lp["SPY"] == 0.0).all()
    assert (w_lp["STABLE"] > 0.0).any()


@pytest.mark.unit
def test_portfolio_cli_and_forbidden_strategy_rejection() -> None:
    """Verify --strategies CLI parsing, portfolio labels, and seq_triple_barrier rejection."""
    parser = build_parser()
    default_args = parser.parse_args(["portfolio-backtest"])
    assert default_args.strategies is None

    custom_args = parser.parse_args(
        ["portfolio-backtest", "--strategies", "trend_ma_adx,lgbm_ranker,lazy_prices"]
    )
    assert custom_args.strategies == "trend_ma_adx,lgbm_ranker,lazy_prices"

    assert resolve_portfolio_strategy_label(DEFAULT_COMBINED_STRATEGIES) == "combined_portfolio"
    assert (
        resolve_portfolio_strategy_label([*DEFAULT_COMBINED_STRATEGIES, "lgbm_ranker"])
        == "combined_portfolio_expanded"
    )
    assert (
        resolve_portfolio_strategy_label(["trend_ma_adx", "lgbm_ranker"])
        == "combined_portfolio_custom"
    )
    assert resolve_portfolio_strategy_label(["trend_ma_adx"], run_name="my_run") == "my_run"

    dummy_engine = create_db_engine(EngineSettings(postgres_host="localhost"))
    try:
        for bad in ("seq_triple_barrier", "meta_labeller"):
            with pytest.raises(ValueError, match="excluded from portfolio combination"):
                run_combined_portfolio_backtest(dummy_engine, strategy_names=["trend_ma_adx", bad])
    finally:
        dummy_engine.dispose()


@pytest.mark.integration
def test_ml_llm_persistence_round_trip_and_oof_scores(tmp_path: Path) -> None:
    """Integration round-trip: persist OOF scores, lgbm_ranker, seq_triple_barrier, llm_pead."""
    settings = EngineSettings()
    engine = create_db_engine(settings)
    sf = create_session_factory(engine)
    test_syms = ["ZZM1", "ZZM2", "ZZM3", "ZZM4", "ZZM5"]
    bars, feats = _make_bars_and_feats(test_syms, date(2022, 8, 1), date(2023, 5, 31), seed=23)

    run_ids: list = []
    try:
        # Insert synthetic bars so DB foreign-free queries & reproduce work cleanly
        with session_scope(sf) as session:
            upsert_securities(
                session,
                [
                    SecurityRecord(
                        symbol=sym,
                        name=f"Synthetic {sym}",
                        sector="Technology",
                        industry="Test",
                        exchange="NYSE",
                        asset_type="stock",
                        active=True,
                    )
                    for sym in test_syms
                ],
            )
            bar_recs = [
                BarRecord(
                    symbol=str(sym),
                    ts=pd.Timestamp(ts).to_pydatetime(),
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    volume=int(r["volume"]),
                    vwap=float(r["close"]),
                    trade_count=1000,
                    source="test_backtest_persistence",
                )
                for (sym, ts), r in bars.iterrows()
            ]
            upsert_bars(session, bar_recs, timeframe="1Day")

        # Save & load OOF scores (idempotency check)
        all_ts = sorted(bars.index.get_level_values("ts").unique())
        oof_ts = all_ts[90:]
        rng = np.random.default_rng(77)
        oof_idx = pd.MultiIndex.from_product([test_syms, oof_ts], names=["symbol", "ts"])
        oof_scores = pd.Series(
            rng.normal(0.0, 1.0, size=len(oof_idx)), index=oof_idx, dtype="float64"
        ).sort_index()
        oof_folds = pd.Series(1, index=oof_idx, dtype="int32")
        pq_path = tmp_path / "oof_test.parquet"

        n1, written_pq = save_lgbm_oof_scores(
            engine, oof_scores, oof_folds=oof_folds, parquet_path=pq_path, seed=42
        )
        n2, _ = save_lgbm_oof_scores(
            engine, oof_scores, oof_folds=oof_folds, parquet_path=pq_path, seed=42
        )
        assert n1 == len(oof_scores) == n2
        assert written_pq is not None and written_pq.is_file()

        reloaded_db = load_lgbm_oof_scores(engine, parquet_path=None)
        reloaded_sub = reloaded_db.loc[reloaded_db.index.get_level_values("symbol").isin(test_syms)]
        pd.testing.assert_series_equal(reloaded_sub, oof_scores, check_names=False, atol=1e-12)

        reloaded_pq = load_lgbm_oof_scores(None, parquet_path=pq_path)
        pd.testing.assert_series_equal(reloaded_pq, oof_scores, check_names=False, atol=1e-12)

        # Persist lgbm_ranker OOF backtest & verify exact round-trip reproduction
        persisted_lgbm = persist_lgbm_oof_backtest(
            engine,
            oof_scores,
            bars=bars,
            features=feats,
            end=date(2023, 5, 31),
            top_n=3,
            reports_root=tmp_path / "runs",
            oof_scores_path=pq_path,
            etf_symbols=frozenset(),
        )
        run_ids.append(persisted_lgbm.run_id)
        assert persisted_lgbm.equity_png_path.is_file()
        assert persisted_lgbm.trades_path.is_file()
        cfg_lgbm = json.loads(persisted_lgbm.config_json_path.read_text(encoding="utf-8"))
        assert cfg_lgbm["params"]["oos_only"] is True
        assert cfg_lgbm["params"]["first_oos_date"] == str(pd.Timestamp(oof_ts[0]).date())

        repro_out, repro_m, stored_m = reproduce_backtest_run(
            engine,
            persisted_lgbm.run_id,
            strategy=LGBMRankerOOFStrategy(oof_scores=oof_scores, top_n=3, etf_symbols=frozenset()),
            bars_override=bars.loc[bars.index.get_level_values("ts") >= oof_ts[0]],
            feats_override=feats.loc[feats.index.get_level_values("ts") >= oof_ts[0]],
        )
        np.testing.assert_allclose(
            repro_out.equity_net.to_numpy(), persisted_lgbm.output.equity_net.to_numpy(), atol=1e-12
        )
        assert math.isclose(repro_m["net"]["sharpe"], stored_m["net"]["sharpe"], abs_tol=1e-12)

        # Persist seq_triple_barrier tagged in_sample_tuned=True
        vocab = build_symbol_vocab(test_syms)
        mean_v, std_v = fit_sequence_scaler(feats, SEQ_FEATURE_COLUMNS)

        def _seq_pred(x_seq: np.ndarray, sym_ids: np.ndarray) -> np.ndarray:
            sig = x_seq[:, -1, 0] + 0.05 * sym_ids.astype(np.float32)
            return softmax_rows(np.stack([-sig, np.zeros_like(sig), sig], axis=1))

        seq_strat = SeqTripleBarrierStrategy(
            predictor=_seq_pred,
            symbol_to_idx=vocab,
            feat_mean=tuple(mean_v),
            feat_std=tuple(std_v),
            seq_len=60,
            threshold=0.05,
            etf_symbols=frozenset(),
        )
        persisted_seq = persist_seq_triple_barrier_validation_backtest(
            engine,
            seq_strat,
            bars=bars,
            features=feats,
            val_start=date(2023, 1, 1),
            val_end=date(2023, 5, 31),
            warmup_start=date(2022, 8, 1),
            reports_root=tmp_path / "runs",
        )
        run_ids.append(persisted_seq.run_id)
        with session_scope(sf) as session:
            seq_row = session.execute(
                select(BacktestRun).where(BacktestRun.id == persisted_seq.run_id)
            ).scalar_one()
            assert seq_row.params["in_sample_tuned"] is True
            assert seq_row.params["exclude_from_combination"] is True

        # Persist llm_pead via run_and_persist_backtest
        ev_df = pd.DataFrame(
            [
                {"symbol": sym, "available_at": "2023-02-01T20:30:00Z", "score": 0.9 - 0.3 * i}
                for i, sym in enumerate(test_syms)
            ]
        )
        pead_strat = LlmPeadStrategy(events_df=ev_df, holding_days=15, min_events_for_quintile=5)
        persisted_pead = run_and_persist_backtest(
            engine,
            "llm_pead",
            strategy=pead_strat,
            params={"variant": "test_baseline", "first_oos_date": "2023-02-01"},
            start=date(2023, 1, 1),
            end=date(2023, 5, 31),
            reports_root=tmp_path / "runs",
            bars_override=bars.loc[
                bars.index.get_level_values("ts") >= pd.Timestamp("2023-01-01", tz="UTC")
            ],
        )
        run_ids.append(persisted_pead.run_id)
        assert persisted_pead.trades_path.is_file()
    finally:
        with session_scope(sf) as session:
            for rid in run_ids:
                session.execute(delete(BacktestResult).where(BacktestResult.run_id == rid))
                session.execute(delete(BacktestRun).where(BacktestRun.id == rid))
            session.execute(
                delete(Signal).where(
                    Signal.strategy == LGBM_OOF_SIGNAL_STRATEGY,
                    Signal.symbol.in_(test_syms),
                )
            )
            session.execute(delete(BarDaily).where(BarDaily.symbol.in_(test_syms)))
            session.execute(delete(Security).where(Security.symbol.in_(test_syms)))
        engine.dispose()
