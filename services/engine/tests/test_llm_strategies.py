"""Unit & look-ahead tests for llm_pead and lazy_prices strategies."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.calendar import trading_days
from common.time_utils import daily_bar_ts
from engine.strategies.lazy_prices import (
    LazyPricesStrategy,
    compute_lazy_prices_similarities,
    tfidf_pair_cosine,
)
from engine.strategies.llm_pead import (
    LlmPeadStrategy,
    compute_pead_event_study,
    plot_pead_event_study,
    score_earnings_extraction,
)
from features.lookahead import assert_no_lookahead


def _make_synthetic_bars(symbols: list[str], start: date, end: date) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    days = trading_days(start, end)
    ts_list = [daily_bar_ts(d) for d in days]
    rows = []
    for sym in symbols:
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, size=len(ts_list))))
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
                    "volume": 1_000_000,
                }
            )
    return pd.DataFrame(rows).set_index(["symbol", "ts"]).sort_index()


@pytest.mark.unit
def test_pead_composite_score_matches_config_weights() -> None:
    """Verify exact strategies.yaml weighted score calculation."""
    bull = {
        "guidance_direction": "raised",
        "tone": 0.8,
        "revenue_vs_prior_guidance": "above",
        "eps_vs_prior_guidance": "above",
    }
    expected_bull = 0.40 * 1.0 + 0.30 * 0.8 + 0.15 * 1.0 + 0.15 * 1.0
    assert score_earnings_extraction(bull) == pytest.approx(expected_bull, abs=1e-9)

    bear = {
        "guidance_direction": "lowered",
        "tone": -0.5,
        "revenue_vs_prior_guidance": "below",
        "eps_vs_prior_guidance": "in_line",
    }
    expected_bear = 0.40 * (-1.0) + 0.30 * (-0.5) + 0.15 * (-1.0) + 0.15 * 0.0
    assert score_earnings_extraction(bear) == pytest.approx(expected_bear, abs=1e-9)


@pytest.mark.unit
def test_llm_pead_zero_lookahead_and_event_study(tmp_path: Path) -> None:
    """look-ahead test + 0..60d CAR event study chart."""
    syms = ["AAPL", "MSFT", "NVDA", "JPM", "KO", "XOM", "SPY"]
    bars = _make_synthetic_bars(syms, date(2022, 1, 3), date(2023, 12, 29))

    events = pd.DataFrame(
        [
            {"symbol": "AAPL", "available_at": "2022-05-02T20:30:00Z", "score": 0.90},
            {"symbol": "MSFT", "available_at": "2022-05-03T20:30:00Z", "score": 0.55},
            {"symbol": "NVDA", "available_at": "2022-05-04T20:30:00Z", "score": 0.20},
            {"symbol": "JPM", "available_at": "2022-05-05T11:00:00Z", "score": -0.15},
            {"symbol": "KO", "available_at": "2022-05-06T11:00:00Z", "score": -0.60},
            {"symbol": "XOM", "available_at": "2022-08-01T11:00:00Z", "score": 0.85},
            {"symbol": "AAPL", "available_at": "2022-11-01T20:30:00Z", "score": 0.70},
            {"symbol": "MSFT", "available_at": "2023-02-01T20:30:00Z", "score": -0.75},
            {"symbol": "NVDA", "available_at": "2023-05-24T20:30:00Z", "score": 0.95},
            {"symbol": "JPM", "available_at": "2023-07-14T11:00:00Z", "score": 0.40},
        ]
    )
    strat = LlmPeadStrategy(events_df=events, holding_days=40, min_events_for_quintile=5)

    def _sig_mat(df: pd.DataFrame) -> pd.DataFrame:
        sig = strat.generate(df, pd.DataFrame(index=df.index))
        if sig.empty:
            return pd.DataFrame({"side": 0.0, "strength": 0.0}, index=df.index)
        return sig.set_index(["symbol", "ts"])[["side", "strength"]].reindex(df.index).fillna(0.0)

    base = _sig_mat(bars)
    assert (base["side"] > 0).any()  # make sure the test actually trades
    assert_no_lookahead(bars, _sig_mat, n_samples=30, seed=42, atol=1e-12)

    # Also verify adding a future event strictly after 2022-12-31 does NOT change 2022 signals
    future_ev = pd.concat(
        [
            events,
            pd.DataFrame([{"symbol": "KO", "available_at": "2023-09-01T20:00:00Z", "score": 0.99}]),
        ],
        ignore_index=True,
    )
    strat_future = LlmPeadStrategy(events_df=future_ev, holding_days=40, min_events_for_quintile=5)
    sig_future = strat_future.generate(bars, pd.DataFrame(index=bars.index))
    sig_base = strat.generate(bars, pd.DataFrame(index=bars.index))
    cut = pd.Timestamp("2023-01-01T00:00:00Z")
    pd.testing.assert_frame_equal(
        sig_base.loc[sig_base["ts"] < cut].reset_index(drop=True),
        sig_future.loc[sig_future["ts"] < cut].reset_index(drop=True),
    )

    # Event study CAR 0..60 + chart
    car = compute_pead_event_study(events, bars, benchmark_symbol="SPY", horizon=60)
    assert not car.empty
    assert car["day"].min() == 0
    assert car["day"].max() == 60
    chart = plot_pead_event_study(car, tmp_path / "llm_pead_car.png")
    assert chart.is_file() and chart.stat().st_size > 1000


@pytest.mark.unit
def test_lazy_prices_similarity_and_zero_lookahead() -> None:
    """Embedding + TF-IDF YoY similarity ranks non-changers highest (causal)."""
    syms = ["STABLE", "DRIFT1", "DRIFT2", "DRIFT3", "CHANGED"]
    bars = _make_synthetic_bars(syms, date(2022, 1, 3), date(2023, 12, 29))

    base_risk = (
        "Global macroeconomic volatility, foreign currency fluctuations, supply chain "
        "concentration, and competitive product pricing could adversely impact margins."
    )
    big_change = (
        "Pending federal bankruptcy reorganization, severe regulatory license revocation, "
        "accounting fraud investigation, debt default, and shutdowns threaten liquidity."
    )

    assert tfidf_pair_cosine(base_risk, base_risk) > 0.99
    assert tfidf_pair_cosine(base_risk, big_change) < 0.20

    filing_rows = []
    doc_id = 1
    for sym, new_txt in [
        ("STABLE", base_risk),
        ("DRIFT1", base_risk + " Minor tax update noted."),
        ("DRIFT2", base_risk + " New European privacy regulation and cloud outage exposure."),
        ("DRIFT3", base_risk + " Major tariff escalation, labor strikes, and litigation losses."),
        ("CHANGED", big_change),
    ]:
        for dt_str, txt in [("2021-11-01T21:00:00Z", base_risk), ("2022-11-01T21:00:00Z", new_txt)]:
            filing_rows.append(
                {
                    "document_id": doc_id,
                    "symbol": sym,
                    "available_at": dt_str,
                    "section": "item_1a",
                    "text": txt,
                }
            )
            doc_id += 1

    sims = compute_lazy_prices_similarities(pd.DataFrame(filing_rows))
    assert len(sims) == 5
    top_sym = sims.sort_values("embedding_similarity", ascending=False).iloc[0]["symbol"]
    bot_sym = sims.sort_values("embedding_similarity", ascending=True).iloc[0]["symbol"]
    assert top_sym == "STABLE"
    assert bot_sym == "CHANGED"

    strat = LazyPricesStrategy(similarities_df=sims, top_quintile=0.20, min_cross_section=5)

    def _sig_mat(df: pd.DataFrame) -> pd.DataFrame:
        sig = strat.generate(df, pd.DataFrame(index=df.index))
        if sig.empty:
            return pd.DataFrame({"side": 0.0, "strength": 0.0}, index=df.index)
        return sig.set_index(["symbol", "ts"])[["side", "strength"]].reindex(df.index).fillna(0.0)

    base_mat = _sig_mat(bars)
    # Only STABLE should be long after 2022-11 month-end rebalance
    active_syms = set(base_mat.loc[base_mat["side"] > 0].index.get_level_values("symbol"))
    assert active_syms == {"STABLE"}
    # Zero signals strictly before 2022-11-01 filing available_at!
    pre_filing = base_mat.loc[
        base_mat.index.get_level_values("ts") < pd.Timestamp("2022-11-01T00:00:00Z")
    ]
    assert (pre_filing["side"] == 0).all()

    assert_no_lookahead(bars, _sig_mat, n_samples=30, seed=42, atol=1e-12)
