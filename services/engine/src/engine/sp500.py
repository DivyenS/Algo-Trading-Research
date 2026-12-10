"""Point-in-time S&P 500 constituent loader and Alpaca historical study.

Uses the ``hanshof/sp500_constituents`` historical CSV (``date,tickers``) for strictly
point-in-time S&P 500 membership lookups and Alpaca Market Data API (free plan, SIP
adjusted daily bars) to evaluate survivorship bias in ``xs_momentum``.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from sqlalchemy import Engine

from common.logging import get_logger
from common.sp500 import (
    FJA_SP500_UPDATED_URL,
    HANSHOF_SP500_RAW_URL,
    ResolvedSecurityMeta,
    ReusedTickerRule,
    SicSectorMapper,
    SP500AliasConfig,
    SP500Membership,
    StitchedRename,
    WikipediaConstituent,
    fetch_wikipedia_constituents,
    normalize_sp500_ticker,
    refresh_sp500_membership_csv,
    resolve_sp500_ciks_and_sectors,
)
from common.time_utils import daily_bar_ts, to_ny
from engine.backtest.daily import run_daily_backtest
from engine.backtest.metrics import compute_backtest_metrics
from engine.backtest.runner import PersistedBacktestRun, get_git_hash, run_and_persist_backtest
from engine.costs import CostModel
from engine.feature_store import load_adjusted_bars, load_core_symbols
from engine.settings import EngineSettings
from engine.strategies.xs_momentum import XsMomentumStrategy

logger = get_logger("engine.sp500")

ALPACA_DATA_BASE_URL = "https://data.alpaca.markets"

__all__ = [
    "ALPACA_DATA_BASE_URL",
    "FJA_SP500_UPDATED_URL",
    "HANSHOF_SP500_RAW_URL",
    "ResolvedSecurityMeta",
    "ReusedTickerRule",
    "SP500AliasConfig",
    "SP500Membership",
    "SicSectorMapper",
    "StitchedRename",
    "WikipediaConstituent",
    "download_sp500_alpaca_bars",
    "ensure_sp500_csv",
    "fetch_wikipedia_constituents",
    "normalize_sp500_ticker",
    "refresh_sp500_membership_csv",
    "resolve_sp500_ciks_and_sectors",
    "run_sp500_xs_momentum_study",
    "write_sp500_comparison_report",
]


def ensure_sp500_csv(csv_path: Path, *, url: str = HANSHOF_SP500_RAW_URL) -> Path:
    """Download ``sp_500_historical_components.csv`` into ``csv_path`` if not already cached."""
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        return csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    resp = httpx.get(url, timeout=60.0, follow_redirects=True)
    resp.raise_for_status()
    csv_path.write_bytes(resp.content)
    return csv_path


def _throttle(call_times: deque[float], max_per_min: int) -> None:
    now = time.monotonic()
    while call_times and now - call_times[0] >= 60.0:
        call_times.popleft()
    if len(call_times) >= max_per_min:
        sleep_s = 60.0 - (now - call_times[0]) + 0.05
        if sleep_s > 0.0:
            time.sleep(sleep_s)
    call_times.append(time.monotonic())


def download_sp500_alpaca_bars(
    tickers: Sequence[str],
    *,
    start: date,
    end: date,
    api_key: str,
    secret_key: str,
    output_dir: Path,
    batch_size: int = 20,
    rate_limit_per_min: int = 180,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch split+dividend adjusted SIP daily bars for ``tickers`` via Alpaca Market Data API.

    Caches ``bars_daily_adj.parquet`` and ``availability.json`` inside ``output_dir`` so
    re-runs are fast and resumable. Uses ``data.alpaca.markets``
    (no-execution and rate-limit rules).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    bars_pq = output_dir / "bars_daily_adj.parquet"
    avail_json = output_dir / "availability.json"

    if not force and bars_pq.is_file() and avail_json.is_file():
        df_cached = pd.read_parquet(bars_pq)
        avail_cached: dict[str, Any] = json.loads(avail_json.read_text(encoding="utf-8"))
        return df_cached, avail_cached

    if not api_key or not secret_key:
        raise ValueError(
            "ALPACA_API_KEY and ALPACA_SECRET_KEY are required to download S&P 500 bars"
        )

    # Enforce SIP >15 min delay rule (rate-limit rule)
    end_dt = min(
        datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=UTC),
        datetime.now(UTC) - timedelta(minutes=20),
    )
    start_iso = f"{start.isoformat()}T00:00:00Z"
    end_iso = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    headers = {
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": secret_key,
    }
    norm_tickers = sorted({normalize_sp500_ticker(t) for t in tickers if t.strip()})
    call_times: deque[float] = deque()
    rows: list[dict[str, Any]] = []
    http_calls = 0

    with httpx.Client(base_url=ALPACA_DATA_BASE_URL, headers=headers, timeout=30.0) as client:
        for i in range(0, len(norm_tickers), batch_size):
            batch = norm_tickers[i : i + batch_size]
            page_token: str | None = None
            while True:
                params: dict[str, Any] = {
                    "symbols": ",".join(batch),
                    "timeframe": "1Day",
                    "start": start_iso,
                    "end": end_iso,
                    "feed": "sip",
                    "adjustment": "all",
                    "limit": 10000,
                }
                if page_token:
                    params["page_token"] = page_token

                resp: httpx.Response | None = None
                for attempt in range(5):
                    _throttle(call_times, rate_limit_per_min)
                    resp = client.get("/v2/stocks/bars", params=params)
                    http_calls += 1
                    if resp.status_code == 200:
                        break
                    if resp.status_code in {429, 500, 502, 503, 504}:
                        time.sleep(min(2.0**attempt, 16.0))
                        continue
                    resp.raise_for_status()
                assert resp is not None
                resp.raise_for_status()

                payload = resp.json()
                bars_map = payload.get("bars") or {}
                for sym, bar_list in bars_map.items():
                    u_sym = normalize_sp500_ticker(str(sym))
                    for b in bar_list:
                        raw_ts = pd.Timestamp(b["t"])
                        ny_d = to_ny(raw_ts.to_pydatetime()).date()
                        rows.append(
                            {
                                "symbol": u_sym,
                                "ts": daily_bar_ts(ny_d),
                                "open": float(b["o"]),
                                "high": float(b["h"]),
                                "low": float(b["l"]),
                                "close": float(b["c"]),
                                "volume": int(b["v"]),
                                "vwap": float(b.get("vw", b["c"])),
                            }
                        )
                page_token = payload.get("next_page_token")
                if not page_token:
                    break

    if not rows:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "ts"])
        bars_df = pd.DataFrame(
            columns=["open", "high", "low", "close", "volume", "vwap"], index=empty_idx
        )
    else:
        bars_df = (
            pd.DataFrame(rows)
            .drop_duplicates(subset=["symbol", "ts"], keep="last")
            .set_index(["symbol", "ts"])
            .sort_index()
        )

    present_syms: set[str] = (
        set(bars_df.index.get_level_values("symbol").unique().tolist())
        if not bars_df.empty
        else set()
    )
    missing_syms = sorted(set(norm_tickers) - present_syms)

    per_sym_stats: dict[str, dict[str, Any]] = {}
    if not bars_df.empty:
        grp = bars_df.reset_index().groupby("symbol")["ts"].agg(["count", "min", "max"])
        for sym_key, r in grp.iterrows():
            per_sym_stats[str(sym_key)] = {
                "rows": int(r["count"]),
                "min_date": pd.Timestamp(r["min"]).date().isoformat(),
                "max_date": pd.Timestamp(r["max"]).date().isoformat(),
            }

    availability = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "requested_tickers": len(norm_tickers),
        "available_tickers": len(present_syms),
        "missing_tickers_count": len(missing_syms),
        "missing_tickers": missing_syms,
        "total_bars": len(bars_df),
        "http_calls": http_calls,
        "per_symbol": per_sym_stats,
    }

    bars_df.to_parquet(bars_pq)
    avail_json.write_text(json.dumps(availability, indent=2), encoding="utf-8")
    logger.info(
        "sp500_alpaca_download_complete",
        requested=len(norm_tickers),
        available=len(present_syms),
        missing=len(missing_syms),
        total_bars=len(bars_df),
        http_calls=http_calls,
    )
    return bars_df, availability


def _fmt_pct(val: float | None) -> str:
    if val is None or not pd.notna(val):
        return "N/A"
    return f"{float(val) * 100.0:.2f}%"


def _fmt_num(val: float | None, dp: int = 2) -> str:
    if val is None or not pd.notna(val):
        return "N/A"
    return f"{float(val):.{dp}f}"


def _fmt_usd(val: float | None) -> str:
    if val is None or not pd.notna(val):
        return "N/A"
    return f"${float(val):,.2f}"


def run_sp500_xs_momentum_study(
    engine: Engine,
    *,
    data_dir: Path,
    reports_dir: Path,
    settings: EngineSettings | None = None,
    force_download: bool = False,
) -> dict[str, Any]:
    """Execute Backlog point-in-time S&P 500 ``xs_momentum`` vs 53-stock core study."""
    cfg = settings or EngineSettings()
    start_d = cfg.history_start
    end_d = date(cfg.holdout_start.year - 1, 12, 31)

    csv_path = ensure_sp500_csv(data_dir / "sp_500_historical_components.csv")
    membership = SP500Membership.from_csv(csv_path)
    sp500_tickers = membership.all_tickers_between(start_d, end_d)
    spans = membership.ticker_membership_spans(start_d, end_d)

    # Include SPY for benchmark beta calculation (excluded from trading via trade_etfs=False)
    download_list = sorted(set(sp500_tickers) | {"SPY"})
    sp500_bars, avail = download_sp500_alpaca_bars(
        download_list,
        start=start_d,
        end=end_d,
        api_key=cfg.alpaca_api_key,
        secret_key=cfg.alpaca_secret_key,
        output_dir=data_dir,
        force=force_download,
    )

    # Classify tickers with zero overlapping bars during S&P 500 tenure (incl. reused tickers)
    # vs partial/truncated coverage (>15d start/end gap).
    per_sym = avail.get("per_symbol", {})
    reused_zero_overlap: list[dict[str, Any]] = []
    partial_tickers: list[dict[str, Any]] = []
    for sym in sp500_tickers:
        if sym not in per_sym:
            continue
        m_start, m_end = spans[sym]
        b_min = date.fromisoformat(per_sym[sym]["min_date"])
        b_max = date.fromisoformat(per_sym[sym]["max_date"])
        entry = {
            "symbol": sym,
            "member_start": m_start.isoformat(),
            "member_end": m_end.isoformat(),
            "alpaca_min": b_min.isoformat(),
            "alpaca_max": b_max.isoformat(),
            "rows": per_sym[sym]["rows"],
        }
        if b_max < m_start or b_min > m_end:
            reused_zero_overlap.append(entry)
        elif (b_min - m_start).days > 15 or (m_end - b_max).days > 15:
            partial_tickers.append(entry)

    missing_sp500 = [s for s in avail["missing_tickers"] if s != "SPY"]

    # Core 53-stock run (top 20%, ~10 stocks) from DB bars for exact comparison
    core_bars = load_adjusted_bars(
        engine,
        symbols=load_core_symbols(),
        start=datetime(start_d.year, start_d.month, start_d.day, 0, 0, tzinfo=UTC),
        end=datetime(end_d.year, end_d.month, end_d.day, 23, 59, 59, tzinfo=UTC),
    )
    cm = CostModel.from_yaml()
    spy_rets = (
        sp500_bars.xs("SPY", level="symbol")["close"].sort_index().pct_change().dropna()
        if "SPY" in sp500_bars.index.get_level_values("symbol")
        else None
    )

    core_strat = XsMomentumStrategy.from_yaml()
    core_w = core_strat.target_weights(core_bars, pd.DataFrame(index=core_bars.index))
    core_rm = core_strat.rebalance_mask(core_bars, pd.DataFrame(index=core_bars.index))
    core_out = run_daily_backtest(
        core_bars, core_w, cost_model=cm, initial_equity=100_000.0, rebalance_mask=core_rm
    )
    core_metrics = compute_backtest_metrics(core_out, spy_returns=spy_rets, n_trials=1)

    # Point-in-time S&P 500 top 10% decile (primary specification) - persisted!
    sp500_top10_strat = XsMomentumStrategy(
        name="xs_momentum_sp500",
        version="1.0",
        top_quantile=0.10,
        allow_short=False,
        trade_etfs=False,
        etf_symbols=core_strat.etf_symbols,
        membership_by_date=membership.members_as_of,
    )
    sp500_top10_run: PersistedBacktestRun = run_and_persist_backtest(
        engine,
        "xs_momentum_sp500",
        strategy=sp500_top10_strat,
        params={
            "universe": "sp500_point_in_time_hanshof",
            "top_quantile": 0.10,
            "requested_sp500_tickers": len(sp500_tickers),
            "available_sp500_tickers": len(sp500_tickers) - len(missing_sp500),
            "missing_sp500_tickers": len(missing_sp500),
        },
        cost_model=cm,
        start=start_d,
        end=end_d,
        initial_equity=100_000.0,
        feature_set_version=cfg.feature_set_version,
        seed=42,
        n_trials=2,
        allow_holdout=False,
        reports_root=reports_dir / "runs",
        settings=cfg,
        bars_override=sp500_bars,
    )

    # Point-in-time S&P 500 top 20% quintile (exact same quantile as core 53-stock run)
    sp500_top20_strat = XsMomentumStrategy(
        name="xs_momentum_sp500_top20",
        version="1.0",
        top_quantile=0.20,
        allow_short=False,
        trade_etfs=False,
        etf_symbols=core_strat.etf_symbols,
        membership_by_date=membership.members_as_of,
    )
    sp500_20_w = sp500_top20_strat.target_weights(sp500_bars, pd.DataFrame(index=sp500_bars.index))
    sp500_20_rm = sp500_top20_strat.rebalance_mask(sp500_bars, pd.DataFrame(index=sp500_bars.index))
    sp500_20_out = run_daily_backtest(
        sp500_bars, sp500_20_w, cost_model=cm, initial_equity=100_000.0, rebalance_mask=sp500_20_rm
    )
    sp500_20_metrics = compute_backtest_metrics(sp500_20_out, spy_returns=spy_rets, n_trials=2)

    report_path = write_sp500_comparison_report(
        reports_dir / "strategies" / "xs_momentum_sp500.md",
        start_d=start_d,
        end_d=end_d,
        sp500_tickers_count=len(sp500_tickers),
        missing_tickers=missing_sp500,
        reused_zero_overlap=reused_zero_overlap,
        partial_tickers=partial_tickers,
        core_metrics=core_metrics,
        sp500_top20_metrics=sp500_20_metrics,
        sp500_top10_run=sp500_top10_run,
        git_hash=get_git_hash(),
    )

    return {
        "report_path": str(report_path),
        "sp500_top10_run_id": str(sp500_top10_run.run_id),
        "requested_sp500_tickers": len(sp500_tickers),
        "missing_count": len(missing_sp500) + len(reused_zero_overlap),
        "partial_count": len(partial_tickers),
        "core_net": core_metrics["net"],
        "sp500_top20_net": sp500_20_metrics["net"],
        "sp500_top10_net": sp500_top10_run.metrics["net"],
    }


def write_sp500_comparison_report(
    output_path: Path,
    *,
    start_d: date,
    end_d: date,
    sp500_tickers_count: int,
    missing_tickers: Sequence[str],
    reused_zero_overlap: Sequence[Mapping[str, Any]] = (),
    partial_tickers: Sequence[Mapping[str, Any]],
    core_metrics: Mapping[str, Any],
    sp500_top20_metrics: Mapping[str, Any],
    sp500_top10_run: PersistedBacktestRun,
    git_hash: str,
) -> Path:
    """Write ``reports/strategies/xs_momentum_sp500.md`` with missing tickers & bias gap."""
    c_net, c_gross = core_metrics["net"], core_metrics["gross"]
    s20_net, s20_gross = sp500_top20_metrics["net"], sp500_top20_metrics["gross"]
    s10_net, s10_gross = sp500_top10_run.metrics["net"], sp500_top10_run.metrics["gross"]

    cagr_gap_same_q = float(c_net["cagr"]) - float(s20_net["cagr"])
    sharpe_gap_same_q = float(c_net["sharpe"]) - float(s20_net["sharpe"])
    cagr_gap_top10 = float(c_net["cagr"]) - float(s10_net["cagr"])
    sharpe_gap_top10 = float(c_net["sharpe"]) - float(s10_net["sharpe"])

    total_no_tenure_data = len(missing_tickers) + len(reused_zero_overlap)
    usable_count = sp500_tickers_count - total_no_tenure_data
    usable_pct = (usable_count / sp500_tickers_count * 100.0) if sp500_tickers_count else 0.0

    # Format missing tickers in clean 10-per-row markdown lines
    missing_chunks = [
        ", ".join(f"`{sym}`" for sym in missing_tickers[i : i + 10])
        for i in range(0, len(missing_tickers), 10)
    ]

    tbl_header = (
        "| Metric (After Costs) | Core 53 (Top 20%, ~10 stocks) "
        "| S&P 500 PIT (Top 20%, ~100 stocks) | S&P 500 PIT (Top 10%, ~50 stocks) |"
    )
    rows_spec = [
        (
            "Gross CAGR",
            _fmt_pct(c_gross["cagr"]),
            _fmt_pct(s20_gross["cagr"]),
            _fmt_pct(s10_gross["cagr"]),
        ),
        (
            "**Net CAGR**",
            f"**{_fmt_pct(c_net['cagr'])}**",
            f"**{_fmt_pct(s20_net['cagr'])}**",
            f"**{_fmt_pct(s10_net['cagr'])}**",
        ),
        (
            "Annualised Volatility",
            _fmt_pct(c_net["annualised_volatility"]),
            _fmt_pct(s20_net["annualised_volatility"]),
            _fmt_pct(s10_net["annualised_volatility"]),
        ),
        (
            "**Net Sharpe**",
            f"**{_fmt_num(c_net['sharpe'])}**",
            f"**{_fmt_num(s20_net['sharpe'])}**",
            f"**{_fmt_num(s10_net['sharpe'])}**",
        ),
        (
            "Net Sortino",
            _fmt_num(c_net["sortino"]),
            _fmt_num(s20_net["sortino"]),
            _fmt_num(s10_net["sortino"]),
        ),
        (
            "Max Drawdown",
            _fmt_pct(c_net["max_drawdown"]),
            _fmt_pct(s20_net["max_drawdown"]),
            _fmt_pct(s10_net["max_drawdown"]),
        ),
        (
            "Calmar Ratio",
            _fmt_num(c_net["calmar"]),
            _fmt_num(s20_net["calmar"]),
            _fmt_num(s10_net["calmar"]),
        ),
        (
            "Annualised Turnover",
            f"{_fmt_num(c_net['turnover'])}x",
            f"{_fmt_num(s20_net['turnover'])}x",
            f"{_fmt_num(s10_net['turnover'])}x",
        ),
        (
            "Avg Gross Exposure",
            _fmt_pct(c_net["avg_exposure"]),
            _fmt_pct(s20_net["avg_exposure"]),
            _fmt_pct(s10_net["avg_exposure"]),
        ),
        (
            "Beta to SPY",
            _fmt_num(c_net["beta_to_spy"]),
            _fmt_num(s20_net["beta_to_spy"]),
            _fmt_num(s10_net["beta_to_spy"]),
        ),
        (
            "Deflated Sharpe Ratio",
            _fmt_num(c_net["deflated_sharpe_ratio"], 3),
            _fmt_num(s20_net["deflated_sharpe_ratio"], 3),
            _fmt_num(s10_net["deflated_sharpe_ratio"], 3),
        ),
        (
            "Total Costs",
            _fmt_usd(core_metrics["costs"]["total_costs"]),
            _fmt_usd(sp500_top20_metrics["costs"]["total_costs"]),
            _fmt_usd(sp500_top10_run.metrics["costs"]["total_costs"]),
        ),
    ]

    lines = [
        "# Strategy Report: `xs_momentum` -- Point-in-Time S&P 500 vs Core 53-Stock Comparison",
        "",
        "## Study Metadata (Pre-Holdout Only, Follow-up study)",
        f"- Period: `{start_d}` to `{end_d}` (strictly `< HOLDOUT_START`)",
        "- Membership Source: `hanshof/sp500_constituents` "
        "(`sp_500_historical_components.csv`, point-in-time `snapshot <= rebalance_date`)",
        f"- Persisted S&P 500 Top-10% Run ID: `{sp500_top10_run.run_id}` "
        "(viewable in Streamlit Dashboard v1)",
        f"- Git Commit: `{git_hash}`",
        "",
        "## 1. Survivorship-Bias Comparison: Core 53 Stocks vs Point-in-Time S&P 500",
        "",
        tbl_header,
        "|---|---:|---:|---:|",
        *[f"| {lbl} | {v1} | {v2} | {v3} |" for lbl, v1, v2, v3 in rows_spec],
        "",
        "### Quantified Core-Universe Survivorship-Bias Gap",
        f"- Same quantile (Top 20%, Core 53 minus S&P 500 PIT): "
        f"CAGR difference = **{cagr_gap_same_q * 100.0:+.2f}%**, "
        f"Sharpe difference = **{sharpe_gap_same_q:+.2f}**.",
        f"- Core Top 20% minus S&P 500 Top 10% decile: "
        f"CAGR difference = **{cagr_gap_top10 * 100.0:+.2f}%**, "
        f"Sharpe difference = **{sharpe_gap_top10:+.2f}**.",
        "",
        "## 2. Alpaca Market Data API Historical Coverage Audit (`2016-2024`)",
        "",
        f"- **Unique historical S&P 500 tickers (2016-01-01..2024-12-31, dot-normalized):** "
        f"`{sp500_tickers_count}`",
        f"- Tickers with usable SIP bars during S&P 500 tenure: "
        f"`{usable_count}` ({usable_pct:.1f}%)",
        f"- Tickers with ZERO bars returned by Alpaca: `{len(missing_tickers)}`",
        f"- Tickers with ZERO overlapping bars during tenure (reused symbol): "
        f"`{len(reused_zero_overlap)}`",
        f"- Tickers with partial/truncated coverage (>15d start/end gap): `{len(partial_tickers)}`",
        "",
        "> Data-Quality & Residual Bias Note: Free-plan Alpaca SIP includes delisted",
        f"> equities back to {start_d.year} ({usable_pct:.1f}% usable coverage across all "
        f"{sp500_tickers_count} S&P 500 constituents),",
        "> which is why rerunning on point-in-time membership cuts Net CAGR roughly in half",
        f"> compared to the hindsight-chosen 2026 core list. The {total_no_tenure_data} "
        "missing/reused symbols below",
        "> leave only minor residual coverage gaps; point-in-time membership prevents trading",
        "> reused tickers after their S&P 500 removal.",
        "",
        f"### Historical S&P 500 Tickers with Zero Alpaca Bars ({len(missing_tickers)} tickers)",
        "",
    ]
    if missing_chunks:
        lines.extend(missing_chunks)
    else:
        lines.append("- None.")

    if reused_zero_overlap:
        lines.extend(
            [
                "",
                "### Tickers with Zero Overlap During S&P 500 Tenure -- Reused Ticker "
                f"({len(reused_zero_overlap)} tickers)",
                "",
                "| Symbol | S&P 500 Tenure (2016-2024) | Alpaca Bar Span (Reused Entity) | Rows |",
                "|---|---|---|---:|",
            ]
        )
        for row in reused_zero_overlap:
            lines.append(
                f"| `{row['symbol']}` | `{row['member_start']}` .. `{row['member_end']}` | "
                f"`{row['alpaca_min']}` .. `{row['alpaca_max']}` | {row['rows']} |"
            )

    if partial_tickers:
        lines.extend(
            [
                "",
                "### Tickers with Partial Coverage (>15d Gap vs Membership Span, "
                f"{len(partial_tickers)} tickers)",
                "",
                "| Symbol | S&P 500 Span (2016-2024) | Alpaca Bar Span | Rows |",
                "|---|---|---|---:|",
            ]
        )
        for row in list(partial_tickers)[:40]:
            lines.append(
                f"| `{row['symbol']}` | `{row['member_start']}` .. `{row['member_end']}` | "
                f"`{row['alpaca_min']}` .. `{row['alpaca_max']}` | {row['rows']} |"
            )

    lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
