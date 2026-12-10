"""Streamlit Dashboard v1: backtest browser, DQ panel, and service heartbeats.

Connects via the least-privilege ``readonly`` PostgreSQL role.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st
from sqlalchemy import Engine

from common.logging import configure_logging
from dashboard.queries import (
    create_readonly_engine,
    fetch_alerts,
    fetch_backtest_detail,
    fetch_backtest_runs,
    fetch_data_quality_checks,
    fetch_decision_log,
    fetch_market_data_overview,
    fetch_service_heartbeats,
    load_trades_for_run,
    select_latest_comparison_runs,
    verify_db_role,
)
from dashboard.settings import DashboardSettings


def fetch_service_health(url: str, timeout: float = 2.0) -> dict[str, object]:
    """Query a downstream service's ``/health`` endpoint safely."""
    try:
        response = httpx.get(f"{url.rstrip('/')}/health", timeout=timeout)
        content_type = response.headers.get("content-type", "")
        body: object = (
            response.json() if "application/json" in content_type else response.text[:200]
        )
        return {"http_status": response.status_code, "body": body}
    except Exception as exc:
        return {"http_status": 0, "error": str(exc)}


def _fmt_pct(val: Any) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return "N/A"
    return f"{float(val) * 100.0:.2f}%"


def _fmt_num(val: Any, dp: int = 2) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return "N/A"
    return f"{float(val):.{dp}f}"


def _fmt_usd(val: Any) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return "N/A"
    return f"${float(val):,.2f}"


@st.cache_resource
def _get_readonly_engine() -> Engine:
    settings = DashboardSettings()
    return create_readonly_engine(settings)


def _format_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    notes: list[str] = []
    for _, row in df.iterrows():
        parts: list[str] = []
        if row.get("variant"):
            parts.append(str(row["variant"]))
        if row.get("strategies_list"):
            n_s = len([s for s in str(row["strategies_list"]).split(",") if s])
            parts.append(f"{n_s} strats: {row['strategies_list']}")
        notes.append(" | ".join(parts) if parts else "-")

    return pd.DataFrame(
        {
            "Strategy": df["strategy"],
            "Variant / Components": notes,
            "Period": (
                df["start"].astype(str).str.slice(0, 10)
                + " .. "
                + df["end"].astype(str).str.slice(0, 10)
            ),
            "First OOS": df["first_oos_date"].replace("", "-"),
            "In-Sample Tuned": df["in_sample_tuned"].map(
                lambda flag: "YES (excluded)" if bool(flag) else "No"
            ),
            "Gross CAGR": df["gross_cagr"].map(_fmt_pct),
            "Net CAGR": df["net_cagr"].map(_fmt_pct),
            "Net Vol": df["net_vol"].map(_fmt_pct),
            "Net Sharpe": df["net_sharpe"].map(_fmt_num),
            "Sortino": df["net_sortino"].map(_fmt_num),
            "Max DD": df["net_max_dd"].map(_fmt_pct),
            "Turnover": df["net_turnover"].map(lambda v: f"{_fmt_num(v)}x"),
            "Avg Gross Exp": df["avg_exposure"].map(_fmt_pct),
            "Beta (SPY)": df["beta_to_spy"].map(_fmt_num),
            "DSR": df["dsr"].map(lambda v: _fmt_num(v, 3)),
            "Costs": df["total_costs"].map(_fmt_usd),
            "Git": df["git_hash"],
            "Run ID": df["run_id"].str.slice(0, 8),
        }
    )


def _render_backtest_browser(engine: Engine, reports_dir: Path) -> None:
    st.subheader("Backtest Browser (Pre-Holdout & Stored Runs)")
    runs_df = fetch_backtest_runs(engine, limit=200)
    if runs_df.empty:
        st.info(
            "No backtest runs stored yet. Run `python -m engine rule-reports` or "
            "`python -m engine backtest --strategy <name>` to populate results."
        )
        return

    completed = runs_df.loc[runs_df["status"] == "completed"].copy()
    if completed.empty:
        st.warning("No completed backtest runs found.")
        st.dataframe(runs_df, use_container_width=True)
        return

    # Full side-by-side comparison table (latest completed run per strategy/variant)
    latest_comp = select_latest_comparison_runs(completed)
    st.markdown("#### Side-by-Side Comparison (Latest Run per Strategy & Portfolio Variant)")
    st.dataframe(_format_comparison_table(latest_comp), use_container_width=True, hide_index=True)

    # Interactive multi-run comparison (normalized net equity overlay + side-by-side table)
    with st.expander("Compare Multiple Runs Side-by-Side (Equity Overlay)"):
        comp_labels = {
            row["run_id"]: (
                f"{row['strategy']}"
                + (f" [{row['variant']}]" if row["variant"] else "")
                + (" [IN-SAMPLE TUNED]" if bool(row["in_sample_tuned"]) else "")
                + f" | Sharpe {_fmt_num(row['net_sharpe'])} | {row['run_id'][:8]}"
            )
            for _, row in latest_comp.iterrows()
        }
        default_ids = [
            str(r["run_id"])
            for _, r in latest_comp.iterrows()
            if str(r["strategy"]).startswith("combined_portfolio")
            or str(r["strategy"]) in {"lgbm_ranker", "lazy_prices"}
        ][:5]
        picked_ids = st.multiselect(
            "Select Runs to Compare",
            options=latest_comp["run_id"].tolist(),
            default=default_ids,
            format_func=lambda rid: comp_labels.get(rid, rid),
        )
        if picked_ids:
            picked_df = latest_comp.loc[latest_comp["run_id"].isin(picked_ids)]
            st.dataframe(
                _format_comparison_table(picked_df), use_container_width=True, hide_index=True
            )
            eq_series_map: dict[str, pd.Series] = {}
            for rid in picked_ids:
                det = fetch_backtest_detail(engine, rid)
                if det is not None and not det.equity_df.empty:
                    eq_s = det.equity_df["equity_net"].astype("float64")
                    if len(eq_s) > 0 and float(eq_s.iloc[0]) > 0.0:
                        label = f"{det.strategy} ({rid[:8]})"
                        eq_series_map[label] = eq_s / float(eq_s.iloc[0])
            if eq_series_map:
                st.markdown("**Normalized Net Equity (Growth of $1.00 from Run Start)**")
                st.line_chart(pd.DataFrame(eq_series_map).sort_index())

    st.divider()
    strategies = sorted(completed["strategy"].unique().tolist())
    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        selected_strat = st.selectbox("Strategy", ["All", *strategies], index=0)

    filtered = (
        completed
        if selected_strat == "All"
        else completed.loc[completed["strategy"] == selected_strat]
    )
    run_options = filtered["run_id"].tolist()
    labels = {
        row["run_id"]: (
            f"{row['strategy']}"
            + (f" [{row['variant']}]" if row["variant"] else "")
            + (" [IN-SAMPLE TUNED]" if bool(row["in_sample_tuned"]) else "")
            + f" | {str(row['start'])[:10]}..{str(row['end'])[:10]} | "
            f"Net CAGR {_fmt_pct(row['net_cagr'])} | Sharpe {_fmt_num(row['net_sharpe'])} | "
            f"{row['run_id'][:8]}"
        )
        for _, row in filtered.iterrows()
    }
    with col_f2:
        selected_run_id = st.selectbox(
            "Select Backtest Run",
            options=run_options,
            format_func=lambda rid: labels.get(rid, rid),
        )

    if not selected_run_id:
        return

    detail = fetch_backtest_detail(engine, selected_run_id)
    if detail is None:
        st.error(f"Could not load backtest detail for {selected_run_id}")
        return

    net = detail.metrics.get("net", {})
    gross = detail.metrics.get("gross", {})
    costs = detail.metrics.get("costs", {})

    if bool(detail.params.get("in_sample_tuned", False)):
        st.error(
            "In-Sample / Validation-Tuned Warning (`in_sample_tuned=True`): "
            "Early stopping, architecture selection, and threshold tuning used the validation "
            "window (`2023-2024`). This run is excluded from all portfolio combinations and "
            "stacker inputs."
        )
    if detail.params.get("first_oos_date"):
        st.caption(f"First Out-of-Sample Date: `{detail.params['first_oos_date']}`")
    if isinstance(detail.params.get("strategies"), list) and detail.params["strategies"]:
        st.caption(f"Component Strategies: `{', '.join(detail.params['strategies'])}`")

    if detail.strategy == "xs_momentum":
        st.warning(
            "Survivorship-Bias Caveat: `xs_momentum` currently runs on the 53 core stocks "
            "chosen in 2026 with hindsight; results are inflated by survivorship bias and must "
            "not be compared with other strategies at face value (see the S&P 500 PIT study)."
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Net CAGR", _fmt_pct(net.get("cagr")), delta=f"Gross {_fmt_pct(gross.get('cagr'))}")
    k2.metric(
        "Net Sharpe",
        _fmt_num(net.get("sharpe")),
        delta=f"DSR {_fmt_num(net.get('deflated_sharpe_ratio'), 3)}",
    )
    k3.metric(
        "Max Drawdown",
        _fmt_pct(net.get("max_drawdown")),
        delta=f"{net.get('max_drawdown_duration', 0)}d",
    )
    k4.metric(
        "Avg Exposure",
        _fmt_pct(net.get("avg_exposure")),
        delta=f"Net {_fmt_pct(net.get('avg_net_exposure'))}",
    )
    k5.metric(
        "Total Costs",
        _fmt_usd(costs.get("total_costs")),
        delta=f"Borrow {_fmt_usd(costs.get('total_borrow_costs'))}",
    )

    if not detail.equity_df.empty:
        st.markdown("#### Equity Curve (Before vs After Costs)")
        st.line_chart(
            detail.equity_df[["equity_gross", "equity_net"]].rename(
                columns={"equity_gross": "Gross Equity ($)", "equity_net": "Net Equity ($)"}
            )
        )

        c_dd, c_exp = st.columns(2)
        with c_dd:
            st.markdown("#### Net Drawdown (%)")
            dd_df = (detail.equity_df[["drawdown_net"]] * 100.0).rename(
                columns={"drawdown_net": "Drawdown (%)"}
            )
            st.area_chart(dd_df)
        with c_exp:
            st.markdown("#### Portfolio Exposure (%)")
            exp_df = (detail.equity_df[["gross_exposure", "net_exposure"]] * 100.0).rename(
                columns={"gross_exposure": "Gross Exposure (%)", "net_exposure": "Net Exposure (%)"}
            )
            st.line_chart(exp_df)

    st.markdown("#### Detailed Metrics (Before vs After Costs)")
    metric_rows = [
        ("Total Return", _fmt_pct(gross.get("total_return")), _fmt_pct(net.get("total_return"))),
        ("CAGR", _fmt_pct(gross.get("cagr")), _fmt_pct(net.get("cagr"))),
        (
            "Annualised Volatility",
            _fmt_pct(gross.get("annualised_volatility")),
            _fmt_pct(net.get("annualised_volatility")),
        ),
        ("Sharpe Ratio", _fmt_num(gross.get("sharpe")), _fmt_num(net.get("sharpe"))),
        ("Sortino Ratio", _fmt_num(gross.get("sortino")), _fmt_num(net.get("sortino"))),
        ("Max Drawdown", _fmt_pct(gross.get("max_drawdown")), _fmt_pct(net.get("max_drawdown"))),
        (
            "Max DD Duration (days)",
            str(gross.get("max_drawdown_duration", "N/A")),
            str(net.get("max_drawdown_duration", "N/A")),
        ),
        ("Calmar Ratio", _fmt_num(gross.get("calmar")), _fmt_num(net.get("calmar"))),
        ("Closed Trades", str(gross.get("n_trades", 0)), str(net.get("n_trades", 0))),
        ("Hit Rate", _fmt_pct(gross.get("hit_rate")), _fmt_pct(net.get("hit_rate"))),
        ("Avg Win", _fmt_usd(gross.get("avg_win")), _fmt_usd(net.get("avg_win"))),
        ("Avg Loss", _fmt_usd(gross.get("avg_loss")), _fmt_usd(net.get("avg_loss"))),
        ("Profit Factor", _fmt_num(gross.get("profit_factor")), _fmt_num(net.get("profit_factor"))),
        (
            "Annualised Turnover",
            f"{_fmt_num(gross.get('turnover'))}x",
            f"{_fmt_num(net.get('turnover'))}x",
        ),
        ("Beta to SPY", _fmt_num(gross.get("beta_to_spy")), _fmt_num(net.get("beta_to_spy"))),
        (
            f"Deflated Sharpe (N={net.get('n_trials', 1)})",
            _fmt_num(gross.get("deflated_sharpe_ratio"), 3),
            _fmt_num(net.get("deflated_sharpe_ratio"), 3),
        ),
    ]
    st.dataframe(
        pd.DataFrame(metric_rows, columns=["Metric", "Gross (Before Costs)", "Net (After Costs)"]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Executed Trades")
    trades_df = load_trades_for_run(detail.trades_path, reports_dir=reports_dir)
    if trades_df.empty:
        st.caption(f"Trades parquet not available locally (`{detail.trades_path}`).")
    else:
        t_col1, t_col2 = st.columns([1, 1])
        with t_col1:
            sym_opts = ["All", *sorted(trades_df["symbol"].astype(str).unique().tolist())]
            sym_filter = st.selectbox("Filter Symbol", sym_opts, key="trades_sym_filter")
        with t_col2:
            side_filter = st.selectbox(
                "Filter Side", ["All", "buy", "sell"], key="trades_side_filter"
            )
        shown = trades_df
        if sym_filter != "All":
            shown = shown.loc[shown["symbol"] == sym_filter]
        if side_filter != "All":
            shown = shown.loc[shown["side"] == side_filter]
        st.caption(f"Showing {min(len(shown), 500):,} of {len(shown):,} matching fills")
        st.dataframe(shown.head(500), use_container_width=True, hide_index=True)

    with st.expander("Run Metadata & Config (Reproducibility)"):
        st.json(
            {
                "run_id": detail.run_id,
                "strategy": detail.strategy,
                "git_hash": detail.git_hash,
                "feature_set_version": detail.feature_set_version,
                "seed": detail.seed,
                "start": detail.start.isoformat(),
                "end": detail.end.isoformat(),
                "params": detail.params,
                "cost_config": detail.cost_config,
            }
        )


def _render_data_quality_panel(engine: Engine) -> None:
    st.subheader("Data Quality & Market Data Coverage")
    overview = fetch_market_data_overview(engine)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Securities", f"{overview['active_securities']}")
    c2.metric(
        "Daily Bars (SIP)",
        f"{overview['daily_bar_rows']:,}",
        delta=f"{overview['daily_bar_symbols']} symbols",
    )
    c3.metric("Corporate Actions", f"{overview['corporate_actions']:,}")
    c4.metric(
        f"Features (v{overview['latest_feature_version']})",
        f"{overview['feature_rows']:,}",
    )
    if overview["bars_min_ts"] is not None and overview["bars_max_ts"] is not None:
        st.caption(
            f"Daily bar coverage: {str(overview['bars_min_ts'])[:10]} -> "
            f"{str(overview['bars_max_ts'])[:10]} (UTC)"
        )

    dq_df = fetch_data_quality_checks(engine, limit=200)
    if dq_df.empty:
        st.info("No data-quality check runs logged yet. Run `python -m ingestion dq`.")
    else:
        sev_counts = dq_df["severity"].value_counts().to_dict()
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Info Checks", int(sev_counts.get("info", 0)))
        sc2.metric("Warnings", int(sev_counts.get("warning", 0)))
        sc3.metric("Errors", int(sev_counts.get("error", 0)))

        sev_filter = st.multiselect(
            "Filter Severity",
            ["error", "warning", "info"],
            default=["error", "warning", "info"],
        )
        filtered_dq = dq_df.loc[dq_df["severity"].isin(sev_filter)]
        st.dataframe(filtered_dq, use_container_width=True, hide_index=True)

    st.markdown("#### Recent Alerts")
    alerts_df = fetch_alerts(engine, limit=50)
    if alerts_df.empty:
        st.success("No operational or DQ alerts recorded.")
    else:
        st.dataframe(alerts_df, use_container_width=True, hide_index=True)


def _render_service_heartbeats_panel(engine: Engine, settings: DashboardSettings) -> None:
    st.subheader("Service Health & Heartbeats")
    targets = [
        ("Engine", settings.engine_url),
        ("Ingestion", settings.ingestion_url),
        ("LLM", settings.llm_url),
        ("MLflow", settings.mlflow_url),
    ]
    cols = st.columns(len(targets))
    for col, (label, url) in zip(cols, targets, strict=True):
        with col:
            st.markdown(f"**{label}** (`{url}`)")
            result = fetch_service_health(url)
            if result.get("http_status") == 200:
                st.success("Healthy (200)")
            else:
                st.warning(f"Unavailable ({result.get('http_status', 0)})")

    st.markdown("#### Database Heartbeats (`service_heartbeats`)")
    hb_df = fetch_service_heartbeats(engine)
    if hb_df.empty:
        st.info("No heartbeats recorded in `service_heartbeats` yet.")
    else:
        now_utc = pd.Timestamp(datetime.now(UTC))
        hb_view = hb_df.copy()
        hb_view["age_seconds"] = (now_utc - hb_view["ts"]).dt.total_seconds().round(1)
        st.dataframe(hb_view, use_container_width=True, hide_index=True)

    st.markdown("#### Recent Risk & Decision Log (`decision_log`)")
    dec_df = fetch_decision_log(engine, limit=50)
    if dec_df.empty:
        st.caption("No `decision_log` entries recorded yet.")
    else:
        st.dataframe(dec_df, use_container_width=True, hide_index=True)


def main() -> None:
    """Render Streamlit Dashboard v1."""
    settings = DashboardSettings()
    configure_logging("dashboard", settings.log_level)

    st.set_page_config(page_title="Trading Platform - Research & Monitoring", layout="wide")
    st.title("Research & Daily Trade-Recommendation Platform")
    st.caption(
        "Recommendations only (never executes trades) - Dashboard "
        "(backtest browser, data-quality monitoring, and service heartbeats)."
    )

    engine = _get_readonly_engine()
    try:
        db_role = verify_db_role(engine)
        db_ok = True
    except Exception as exc:
        db_role = f"error: {exc}"
        db_ok = False

    with st.sidebar:
        st.header("Platform Status")
        st.info("Mode: **Recommendations Only** (no broker execution)")
        if db_ok:
            st.success(f"DB Connected (`role={db_role}`)")
        else:
            st.error(f"DB Error: `{db_role}`")
        if st.button("Refresh Data"):
            st.rerun()

    if not db_ok:
        st.error(
            "Dashboard could not connect to TimescaleDB via the `readonly` role. "
            "Check `DB_READONLY_PASSWORD` and database health."
        )
        return

    tab_bt, tab_dq, tab_hb = st.tabs(["Backtest Browser", "Data Quality", "Service Heartbeats"])
    with tab_bt:
        _render_backtest_browser(engine, Path(settings.reports_dir))
    with tab_dq:
        _render_data_quality_panel(engine)
    with tab_hb:
        _render_service_heartbeats_panel(engine, settings)


if __name__ == "__main__":
    main()
