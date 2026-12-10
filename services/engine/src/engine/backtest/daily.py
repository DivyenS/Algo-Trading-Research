"""Vectorized daily backtester with next-open execution timing and transaction cost model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from engine.backtest.types import (
    TRADE_COLUMNS,
    BacktestOutput,
    empty_trades_frame,
    extract_round_trip_trades,
)
from engine.costs import CostModel


def _normalize_bars_wide(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if bars.empty:
        raise ValueError("bars DataFrame must not be empty")

    if isinstance(bars.index, pd.MultiIndex) and {"symbol", "ts"}.issubset(bars.index.names):
        df = bars.reset_index()
    elif {"symbol", "ts"}.issubset(bars.columns):
        df = bars.copy()
    else:
        raise ValueError("bars must have (symbol, ts) MultiIndex or symbol/ts columns")

    for col in ("open", "close", "volume"):
        if col not in df.columns:
            raise ValueError(f"bars missing required column {col!r}")

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)

    open_w = df.pivot(index="ts", columns="symbol", values="open").sort_index().astype("float64")
    close_w = df.pivot(index="ts", columns="symbol", values="close").sort_index().astype("float64")
    vol_w = df.pivot(index="ts", columns="symbol", values="volume").sort_index().astype("float64")

    symbols = sorted(close_w.columns.tolist())
    return (
        open_w.reindex(columns=symbols),
        close_w.reindex(columns=symbols),
        vol_w.reindex(columns=symbols),
    )


def _normalize_target_weights_wide(
    target_weights: pd.DataFrame | pd.Series,
    timestamps: pd.DatetimeIndex,
    symbols: list[str],
) -> pd.DataFrame:
    if isinstance(target_weights, pd.Series):
        if isinstance(target_weights.index, pd.MultiIndex) and {"symbol", "ts"}.issubset(
            target_weights.index.names
        ):
            wide = target_weights.unstack("symbol")
        else:
            raise ValueError("Series target_weights must have a (symbol, ts) MultiIndex")
    elif isinstance(target_weights.index, pd.MultiIndex) and {"symbol", "ts"}.issubset(
        target_weights.index.names
    ):
        if "weight" in target_weights.columns:
            wide = target_weights["weight"].unstack("symbol")
        elif target_weights.shape[1] == 1:
            wide = target_weights.iloc[:, 0].unstack("symbol")
        else:
            raise ValueError(
                "MultiIndex target_weights DataFrame must have a 'weight' column or 1 column"
            )
    elif {"symbol", "ts", "weight"}.issubset(target_weights.columns):
        tmp = target_weights.copy()
        tmp["symbol"] = tmp["symbol"].astype(str).str.strip().str.upper()
        tmp["ts"] = pd.to_datetime(tmp["ts"], utc=True)
        wide = tmp.pivot(index="ts", columns="symbol", values="weight")
    else:
        wide = target_weights.copy()

    wide.index = pd.to_datetime(wide.index, utc=True)
    wide.columns = [str(c).strip().upper() for c in wide.columns]
    return wide.reindex(index=timestamps, columns=symbols).astype("float64").fillna(0.0)


@dataclass
class _SinglePassResult:
    equity: np.ndarray
    cash: np.ndarray
    positions: np.ndarray
    weights: np.ndarray
    gross_exposure: np.ndarray
    net_exposure: np.ndarray
    turnover: np.ndarray
    borrow_by_bar: np.ndarray
    trades: pd.DataFrame


def _simulate_daily_pass(
    *,
    timestamps: pd.DatetimeIndex,
    symbols: list[str],
    open_arr: np.ndarray,
    close_arr: np.ndarray,
    close_ffill_arr: np.ndarray,
    exec_weights_arr: np.ndarray,
    exec_rebalance_mask: np.ndarray | None,
    rebalance_mode: Literal["always", "entry_exit"],
    adv20_arr: np.ndarray,
    half_spread_bps_arr: np.ndarray,
    cost_model: CostModel,
    initial_equity: float,
    apply_costs: bool,
    min_trade_notional: float,
) -> _SinglePassResult:
    n_bars, n_syms = open_arr.shape
    equity_out = np.empty(n_bars, dtype="float64")
    cash_out = np.empty(n_bars, dtype="float64")
    positions_out = np.zeros((n_bars, n_syms), dtype="float64")
    weights_out = np.zeros((n_bars, n_syms), dtype="float64")
    gross_exp_out = np.zeros(n_bars, dtype="float64")
    net_exp_out = np.zeros(n_bars, dtype="float64")
    turnover_out = np.zeros(n_bars, dtype="float64")
    borrow_by_bar = np.zeros((n_bars, n_syms), dtype="float64")

    cfg = cost_model.config
    comm_rate = (cfg.commission_bps / 10_000.0) if apply_costs else 0.0
    spread_rates = (half_spread_bps_arr / 10_000.0) if apply_costs else np.zeros(n_syms)
    slip_base_bps = cfg.slippage_base_bps if apply_costs else 0.0
    slip_impact_bps = cfg.slippage_impact_bps_per_adv_frac if apply_costs else 0.0
    daily_borrow_rate = (
        (cfg.short_borrow_annual_rate / float(cfg.trading_days_per_year)) if apply_costs else 0.0
    )

    cash = float(initial_equity)
    qty = np.zeros(n_syms, dtype="float64")
    trade_rows: list[dict[str, Any]] = []

    for t in range(n_bars):
        op = open_arr[t]
        cl = close_arr[t]
        cl_mtm = close_ffill_arr[t]
        valid_open = np.isfinite(op) & (op > 0.0)

        # Mark existing positions to open (fall back to last close for halted/missing bars)
        open_mtm_prices = np.where(valid_open, op, np.where(np.isfinite(cl_mtm), cl_mtm, 0.0))
        equity_open = cash + float(np.dot(qty, open_mtm_prices))

        # Target positions at open of day t from day t-1's signal
        target_w = exec_weights_arr[t]
        force_rebalance = True if exec_rebalance_mask is None else bool(exec_rebalance_mask[t])
        if rebalance_mode == "always":
            if not force_rebalance:
                desired_qty = qty
            elif equity_open > 0.0:
                desired_qty = np.where(
                    valid_open, (target_w * equity_open) / np.where(valid_open, op, 1.0), qty
                )
                desired_qty = np.where((~valid_open) & (qty == 0.0), 0.0, desired_qty)
            else:
                desired_qty = np.where(valid_open, 0.0, qty)
        else:
            # entry_exit mode: always execute entries, exits, direction flips, and scheduled
            # periodic rebalances (when exec_rebalance_mask[t] is True); hold existing shares
            # untouched while continuing in the same direction.
            if equity_open > 0.0:
                full_target_qty = np.where(
                    valid_open, (target_w * equity_open) / np.where(valid_open, op, 1.0), qty
                )
                full_target_qty = np.where((~valid_open) & (qty == 0.0), 0.0, full_target_qty)
                if exec_rebalance_mask is not None and bool(exec_rebalance_mask[t]):
                    desired_qty = full_target_qty
                else:
                    same_dir_continue = (qty * target_w) > 0.0
                    desired_qty = np.where(same_dir_continue, qty, full_target_qty)
            else:
                desired_qty = np.where(valid_open, 0.0, qty)

        # Handle forced liquidation of delisted/missing-bar holdings when target is 0
        delisted_exit = (~valid_open) & (np.abs(qty) > 1e-12) & (np.abs(target_w) <= 1e-12)
        if rebalance_mode == "always" and not force_rebalance:
            delisted_exit = np.zeros(n_syms, dtype=bool)
        if np.any(delisted_exit):
            desired_qty = np.where(delisted_exit, 0.0, desired_qty)

        exec_px = np.where(valid_open, op, open_mtm_prices)
        can_exec = valid_open | (delisted_exit & (exec_px > 0.0))

        delta_qty = desired_qty - qty
        order_notional = np.where(can_exec, delta_qty * exec_px, 0.0)
        abs_notional = np.abs(order_notional)

        # Suppress negligible numerical dust trades
        traded_mask = can_exec & (abs_notional > min_trade_notional)
        if np.any(traded_mask):
            delta_exec = np.where(traded_mask, delta_qty, 0.0)
            notional_exec = np.where(traded_mask, order_notional, 0.0)
            abs_notional_exec = np.abs(notional_exec)

            if apply_costs:
                adv = adv20_arr[t]
                valid_adv = np.isfinite(adv) & (adv > 0.0)
                adv_safe = np.where(valid_adv, adv, 1.0)
                impact_bps = np.where(
                    valid_adv, slip_impact_bps * (abs_notional_exec / adv_safe), 0.0
                )
                slip_bps = np.where(traded_mask, slip_base_bps + impact_bps, 0.0)
                comm_cost = abs_notional_exec * comm_rate
                spread_cost = abs_notional_exec * spread_rates
                slip_cost = abs_notional_exec * (slip_bps / 10_000.0)
                total_cost = comm_cost + spread_cost + slip_cost
            else:
                comm_cost = np.zeros(n_syms, dtype="float64")
                spread_cost = np.zeros(n_syms, dtype="float64")
                slip_cost = np.zeros(n_syms, dtype="float64")
                total_cost = np.zeros(n_syms, dtype="float64")

            cash -= float(np.sum(notional_exec)) + float(np.sum(total_cost))
            qty = qty + delta_exec

            if equity_open > 0.0:
                turnover_out[t] = 0.5 * float(np.sum(abs_notional_exec)) / equity_open

            ts_val = timestamps[t]
            for s_idx in np.flatnonzero(traded_mask):
                dq = float(delta_exec[s_idx])
                trade_rows.append(
                    {
                        "ts": ts_val,
                        "symbol": symbols[s_idx],
                        "side": "buy" if dq > 0.0 else "sell",
                        "shares": dq,
                        "price": float(exec_px[s_idx]),
                        "notional": float(notional_exec[s_idx]),
                        "commission": float(comm_cost[s_idx]),
                        "spread_cost": float(spread_cost[s_idx]),
                        "slippage_cost": float(slip_cost[s_idx]),
                        "total_cost": float(total_cost[s_idx]),
                        "adv20_notional": float(adv20_arr[t, s_idx]),
                    }
                )

        # Mark-to-market at close of day t
        mtm_close = np.where(np.isfinite(cl), cl, np.where(np.isfinite(cl_mtm), cl_mtm, 0.0))
        pos_values = qty * mtm_close

        # Short borrow cost charged daily on EOD short market value
        if apply_costs and daily_borrow_rate > 0.0:
            short_mask = qty < 0.0
            if np.any(short_mask):
                bar_borrow = np.where(short_mask, np.abs(pos_values) * daily_borrow_rate, 0.0)
                borrow_by_bar[t] = bar_borrow
                cash -= float(np.sum(bar_borrow))

        equity_close = cash + float(np.sum(pos_values))
        equity_out[t] = equity_close
        cash_out[t] = cash
        positions_out[t] = qty

        if equity_close > 0.0:
            weights_out[t] = pos_values / equity_close
            gross_exp_out[t] = float(np.sum(np.abs(pos_values))) / equity_close
            net_exp_out[t] = float(np.sum(pos_values)) / equity_close

    trades_df = (
        pd.DataFrame(trade_rows, columns=list(TRADE_COLUMNS))
        if trade_rows
        else empty_trades_frame()
    )
    return _SinglePassResult(
        equity=equity_out,
        cash=cash_out,
        positions=positions_out,
        weights=weights_out,
        gross_exposure=gross_exp_out,
        net_exposure=net_exp_out,
        turnover=turnover_out,
        borrow_by_bar=borrow_by_bar,
        trades=trades_df,
    )


def run_daily_backtest(
    bars: pd.DataFrame,
    target_weights: pd.DataFrame | pd.Series,
    *,
    cost_model: CostModel | None = None,
    initial_equity: float = 100_000.0,
    adv_window: int = 20,
    min_trade_notional: float | None = None,
    rebalance_mask: pd.Series | None = None,
    rebalance_mode: Literal["always", "entry_exit"] = "always",
) -> BacktestOutput:
    """Run a vectorized daily backtest with next-open execution timing and transaction costs.

    Signal timing:
    - ``target_weights`` at row ``t`` is assumed computed after the close of day ``t``.
    - Target weights take effect at the **open of day ``t+1``** (bar 0 always starts flat).
    - ``ADV20_notional`` used for slippage at open of day ``t`` is computed from
      bars ``<= t-1`` (rolling 20-day mean of ``close * volume`` shifted by 1 bar).

    Reports both before-cost (``gross``) and after-cost (``net``) equity, trades, and
    closed round-trip P&L.
    """
    if initial_equity <= 0.0:
        raise ValueError(f"initial_equity must be > 0, got {initial_equity!r}")
    if adv_window < 1:
        raise ValueError(f"adv_window must be >= 1, got {adv_window!r}")

    cm = cost_model or CostModel()
    eff_min_notional = (
        float(min_trade_notional)
        if min_trade_notional is not None
        else max(1e-8, 1e-7 * float(initial_equity))
    )
    open_w, close_w, vol_w = _normalize_bars_wide(bars)
    timestamps = pd.DatetimeIndex(open_w.index)
    symbols = list(open_w.columns)

    weights_w = _normalize_target_weights_wide(target_weights, timestamps, symbols)
    # Shift target weights by 1 session so close(t) signal executes at open(t+1)
    exec_weights_w = weights_w.shift(1).fillna(0.0)
    exec_rebalance_mask: np.ndarray | None = None
    if rebalance_mask is not None:
        rm = rebalance_mask.copy()
        rm.index = pd.to_datetime(rm.index, utc=True)
        rm_aligned = rm.reindex(timestamps, fill_value=False).astype(bool)
        exec_rebalance_mask = rm_aligned.shift(1, fill_value=False).to_numpy(dtype=bool)

    # Point-in-time ADV20 notional available before open of day t (bars <= t-1)
    dollar_vol = close_w * vol_w
    adv20_w = dollar_vol.rolling(adv_window, min_periods=1).mean().shift(1)

    close_ffill_w = close_w.ffill()

    open_arr = open_w.to_numpy(dtype="float64")
    close_arr = close_w.to_numpy(dtype="float64")
    close_ffill_arr = close_ffill_w.to_numpy(dtype="float64")
    exec_weights_arr = exec_weights_w.to_numpy(dtype="float64")
    adv20_arr = adv20_w.to_numpy(dtype="float64")
    half_spread_bps_arr = cm.half_spread_bps_array(symbols, is_intraday=False)

    gross_res = _simulate_daily_pass(
        timestamps=timestamps,
        symbols=symbols,
        open_arr=open_arr,
        close_arr=close_arr,
        close_ffill_arr=close_ffill_arr,
        exec_weights_arr=exec_weights_arr,
        exec_rebalance_mask=exec_rebalance_mask,
        rebalance_mode=rebalance_mode,
        adv20_arr=adv20_arr,
        half_spread_bps_arr=half_spread_bps_arr,
        cost_model=cm,
        initial_equity=initial_equity,
        apply_costs=False,
        min_trade_notional=eff_min_notional,
    )
    net_res = _simulate_daily_pass(
        timestamps=timestamps,
        symbols=symbols,
        open_arr=open_arr,
        close_arr=close_arr,
        close_ffill_arr=close_ffill_arr,
        exec_weights_arr=exec_weights_arr,
        exec_rebalance_mask=exec_rebalance_mask,
        rebalance_mode=rebalance_mode,
        adv20_arr=adv20_arr,
        half_spread_bps_arr=half_spread_bps_arr,
        cost_model=cm,
        initial_equity=initial_equity,
        apply_costs=True,
        min_trade_notional=eff_min_notional,
    )

    eq_net = pd.Series(net_res.equity, index=timestamps, name="equity_net", dtype="float64")
    eq_gross = pd.Series(gross_res.equity, index=timestamps, name="equity_gross", dtype="float64")
    ret_net = eq_net.pct_change().fillna(0.0).rename("returns_net")
    ret_gross = eq_gross.pct_change().fillna(0.0).rename("returns_gross")

    borrow_df = pd.DataFrame(net_res.borrow_by_bar, index=timestamps, columns=symbols)
    borrow_total_series = borrow_df.sum(axis=1).rename("borrow_costs")

    round_trips_net = extract_round_trip_trades(net_res.trades, borrow_by_bar=borrow_df)
    round_trips_gross = extract_round_trip_trades(gross_res.trades)

    return BacktestOutput(
        equity_net=eq_net,
        equity_gross=eq_gross,
        returns_net=ret_net,
        returns_gross=ret_gross,
        cash_net=pd.Series(net_res.cash, index=timestamps, name="cash_net", dtype="float64"),
        cash_gross=pd.Series(gross_res.cash, index=timestamps, name="cash_gross", dtype="float64"),
        positions_net=pd.DataFrame(net_res.positions, index=timestamps, columns=symbols),
        positions_gross=pd.DataFrame(gross_res.positions, index=timestamps, columns=symbols),
        weights_net=pd.DataFrame(net_res.weights, index=timestamps, columns=symbols),
        gross_exposure=pd.Series(
            net_res.gross_exposure, index=timestamps, name="gross_exposure", dtype="float64"
        ),
        net_exposure=pd.Series(
            net_res.net_exposure, index=timestamps, name="net_exposure", dtype="float64"
        ),
        turnover=pd.Series(net_res.turnover, index=timestamps, name="turnover", dtype="float64"),
        borrow_costs=borrow_total_series,
        trades_net=net_res.trades,
        trades_gross=gross_res.trades,
        round_trips_net=round_trips_net,
        round_trips_gross=round_trips_gross,
        initial_equity=float(initial_equity),
        cost_config=cm.config.to_dict(),
    )
