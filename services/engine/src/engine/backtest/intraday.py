"""Event-driven 1-minute intraday backtester, flat by close."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, time
from typing import Any

import numpy as np
import pandas as pd

from common.time_utils import NY_TZ
from engine.backtest.daily import _normalize_bars_wide, _normalize_target_weights_wide
from engine.backtest.types import (
    TRADE_COLUMNS,
    BacktestOutput,
    empty_trades_frame,
    extract_round_trip_trades,
)
from engine.costs import CostModel

IntradayCallback = Callable[
    [pd.Timestamp, Mapping[str, Mapping[str, float]], Mapping[str, float], float],
    Mapping[str, float],
]


@dataclass
class _IntradayPassResult:
    equity: np.ndarray
    cash: np.ndarray
    positions: np.ndarray
    weights: np.ndarray
    gross_exposure: np.ndarray
    net_exposure: np.ndarray
    turnover: np.ndarray
    trades: pd.DataFrame


def _compute_intraday_adv20(
    timestamps: pd.DatetimeIndex,
    ny_dates: list[date],
    symbols: list[str],
    close_arr: np.ndarray,
    vol_arr: np.ndarray,
    adv20_notional: Mapping[str, float] | pd.DataFrame | None,
) -> np.ndarray:
    n_bars, n_syms = close_arr.shape
    out = np.full((n_bars, n_syms), np.nan, dtype="float64")

    if isinstance(adv20_notional, Mapping):
        for s_idx, sym in enumerate(symbols):
            if sym in adv20_notional:
                out[:, s_idx] = float(adv20_notional[sym])
        return out

    if isinstance(adv20_notional, pd.DataFrame):
        adv_df = adv20_notional.copy()
        adv_df.index = pd.to_datetime(adv_df.index, utc=True)
        adv_df.columns = [str(c).strip().upper() for c in adv_df.columns]
        # Map by NY date using strictly prior session values
        adv_by_date = adv_df.groupby(adv_df.index.tz_convert(NY_TZ).date).last().sort_index()
        prior_adv = adv_by_date.shift(1).reindex(columns=symbols)
        for k, d in enumerate(ny_dates):
            if d in prior_adv.index:
                out[k] = prior_adv.loc[d].to_numpy(dtype="float64")
        return out

    # Compute point-in-time session dollar-volume rolling 20-day mean from prior days;
    # on day 0 (before any prior session exists), fall back to cumulative prior bar dollar volume.
    dollar_vol = np.where(np.isfinite(close_arr) & np.isfinite(vol_arr), close_arr * vol_arr, 0.0)
    prior_session_totals: list[np.ndarray] = []
    current_date = ny_dates[0]
    running_session_dv = np.zeros(n_syms, dtype="float64")

    for k in range(n_bars):
        d = ny_dates[k]
        if d != current_date:
            prior_session_totals.append(running_session_dv.copy())
            running_session_dv = np.zeros(n_syms, dtype="float64")
            current_date = d

        if prior_session_totals:
            window = prior_session_totals[-20:]
            out[k] = np.mean(window, axis=0)
        else:
            # First session in sample: bars < k
            out[k] = np.where(running_session_dv > 0.0, running_session_dv, np.nan)

        running_session_dv += dollar_vol[k]

    return out


def _execute_rebalance(
    *,
    ts: pd.Timestamp,
    symbols: list[str],
    prices: np.ndarray,
    valid_px: np.ndarray,
    desired_qty: np.ndarray,
    qty: np.ndarray,
    cash: float,
    adv_row: np.ndarray,
    half_spread_bps_arr: np.ndarray,
    cost_model: CostModel,
    apply_costs: bool,
    min_trade_notional: float,
    trade_rows: list[dict[str, Any]],
) -> tuple[np.ndarray, float, float]:
    n_syms = len(symbols)
    delta_qty = desired_qty - qty
    order_notional = np.where(valid_px, delta_qty * prices, 0.0)
    abs_notional = np.abs(order_notional)
    traded_mask = valid_px & (abs_notional > min_trade_notional)

    if not np.any(traded_mask):
        return qty, cash, 0.0

    cfg = cost_model.config
    delta_exec = np.where(traded_mask, delta_qty, 0.0)
    notional_exec = np.where(traded_mask, order_notional, 0.0)
    abs_notional_exec = np.abs(notional_exec)

    if apply_costs:
        comm_rate = cfg.commission_bps / 10_000.0
        spread_rates = half_spread_bps_arr / 10_000.0
        valid_adv = np.isfinite(adv_row) & (adv_row > 0.0)
        adv_safe = np.where(valid_adv, adv_row, 1.0)
        impact_bps = np.where(
            valid_adv,
            cfg.slippage_impact_bps_per_adv_frac * (abs_notional_exec / adv_safe),
            0.0,
        )
        slip_bps = np.where(traded_mask, cfg.slippage_base_bps + impact_bps, 0.0)
        comm_cost = abs_notional_exec * comm_rate
        spread_cost = abs_notional_exec * spread_rates
        slip_cost = abs_notional_exec * (slip_bps / 10_000.0)
        total_cost = comm_cost + spread_cost + slip_cost
    else:
        comm_cost = np.zeros(n_syms, dtype="float64")
        spread_cost = np.zeros(n_syms, dtype="float64")
        slip_cost = np.zeros(n_syms, dtype="float64")
        total_cost = np.zeros(n_syms, dtype="float64")

    new_cash = cash - float(np.sum(notional_exec)) - float(np.sum(total_cost))
    new_qty = qty + delta_exec
    traded_abs = float(np.sum(abs_notional_exec))

    for s_idx in np.flatnonzero(traded_mask):
        dq = float(delta_exec[s_idx])
        trade_rows.append(
            {
                "ts": ts,
                "symbol": symbols[s_idx],
                "side": "buy" if dq > 0.0 else "sell",
                "shares": dq,
                "price": float(prices[s_idx]),
                "notional": float(notional_exec[s_idx]),
                "commission": float(comm_cost[s_idx]),
                "spread_cost": float(spread_cost[s_idx]),
                "slippage_cost": float(slip_cost[s_idx]),
                "total_cost": float(total_cost[s_idx]),
                "adv20_notional": float(adv_row[s_idx]),
            }
        )

    return new_qty, new_cash, traded_abs


def _simulate_intraday_pass(
    *,
    timestamps: pd.DatetimeIndex,
    ny_dates: list[date],
    ny_times: list[time],
    symbols: list[str],
    open_arr: np.ndarray,
    close_arr: np.ndarray,
    close_ffill_arr: np.ndarray,
    vol_arr: np.ndarray,
    static_weights_arr: np.ndarray | None,
    on_bar: IntradayCallback | None,
    adv20_arr: np.ndarray,
    half_spread_bps_arr: np.ndarray,
    cost_model: CostModel,
    initial_equity: float,
    flatten_time_ny: time,
    no_entry_before_ny: time | None,
    apply_costs: bool,
    min_trade_notional: float,
) -> _IntradayPassResult:
    n_bars, n_syms = open_arr.shape
    equity_out = np.empty(n_bars, dtype="float64")
    cash_out = np.empty(n_bars, dtype="float64")
    positions_out = np.zeros((n_bars, n_syms), dtype="float64")
    weights_out = np.zeros((n_bars, n_syms), dtype="float64")
    gross_exp_out = np.zeros(n_bars, dtype="float64")
    net_exp_out = np.zeros(n_bars, dtype="float64")
    turnover_out = np.zeros(n_bars, dtype="float64")

    cash = float(initial_equity)
    qty = np.zeros(n_syms, dtype="float64")
    pending_weights: np.ndarray | None = None
    trade_rows: list[dict[str, Any]] = []

    for k in range(n_bars):
        ts = timestamps[k]
        op = open_arr[k]
        cl = close_arr[k]
        cl_mtm = close_ffill_arr[k]
        valid_open = np.isfinite(op) & (op > 0.0)
        valid_close = np.isfinite(cl) & (cl > 0.0)

        is_new_session = k == 0 or ny_dates[k] != ny_dates[k - 1]
        is_last_bar_of_session = (k == n_bars - 1) or (ny_dates[k + 1] != ny_dates[k])

        if is_new_session:
            pending_weights = None

        bar_traded_abs = 0.0

        # Execute orders queued at close of bar k-1 at open of bar k
        open_mtm_prices = np.where(valid_open, op, np.where(np.isfinite(cl_mtm), cl_mtm, 0.0))
        equity_open = cash + float(np.dot(qty, open_mtm_prices))

        if pending_weights is not None:
            if equity_open > 0.0:
                desired_qty = np.where(
                    valid_open,
                    (pending_weights * equity_open) / np.where(valid_open, op, 1.0),
                    qty,
                )
                desired_qty = np.where((~valid_open) & (qty == 0.0), 0.0, desired_qty)
            else:
                desired_qty = np.where(valid_open, 0.0, qty)

            qty, cash, traded_open = _execute_rebalance(
                ts=ts,
                symbols=symbols,
                prices=op,
                valid_px=valid_open,
                desired_qty=desired_qty,
                qty=qty,
                cash=cash,
                adv_row=adv20_arr[k],
                half_spread_bps_arr=half_spread_bps_arr,
                cost_model=cost_model,
                apply_costs=apply_costs,
                min_trade_notional=min_trade_notional,
                trade_rows=trade_rows,
            )
            bar_traded_abs += traded_open
            pending_weights = None

        # Enforce flat-by-close on the final bar of every session
        if is_last_bar_of_session and np.any(np.abs(qty) > 1e-12):
            close_exec_px = np.where(valid_close, cl, open_mtm_prices)
            valid_exec_close = np.isfinite(close_exec_px) & (close_exec_px > 0.0)
            qty, cash, traded_close = _execute_rebalance(
                ts=ts,
                symbols=symbols,
                prices=close_exec_px,
                valid_px=valid_exec_close,
                desired_qty=np.zeros(n_syms, dtype="float64"),
                qty=qty,
                cash=cash,
                adv_row=adv20_arr[k],
                half_spread_bps_arr=half_spread_bps_arr,
                cost_model=cost_model,
                apply_costs=apply_costs,
                min_trade_notional=min_trade_notional,
                trade_rows=trade_rows,
            )
            bar_traded_abs += traded_close

        # Mark-to-market at close of bar k
        mtm_close = np.where(valid_close, cl, np.where(np.isfinite(cl_mtm), cl_mtm, 0.0))
        pos_values = qty * mtm_close
        equity_close = cash + float(np.sum(pos_values))

        equity_out[k] = equity_close
        cash_out[k] = cash
        positions_out[k] = qty
        if equity_open > 0.0 and bar_traded_abs > 0.0:
            turnover_out[k] = 0.5 * bar_traded_abs / equity_open
        if equity_close > 0.0:
            weights_out[k] = pos_values / equity_close
            gross_exp_out[k] = float(np.sum(np.abs(pos_values))) / equity_close
            net_exp_out[k] = float(np.sum(pos_values)) / equity_close

        # Schedule next-bar target weights (never carry across session boundary)
        if is_last_bar_of_session:
            pending_weights = None
            continue

        cur_ny_time = ny_times[k]
        if cur_ny_time >= flatten_time_ny:
            # Flatten at next bar's open if any position is still open
            if np.any(np.abs(qty) > 1e-12):
                pending_weights = np.zeros(n_syms, dtype="float64")
            else:
                pending_weights = None
            continue

        if no_entry_before_ny is not None and cur_ny_time < no_entry_before_ny:
            pending_weights = None
            continue

        if on_bar is not None:
            bar_slice = {
                symbols[s_idx]: {
                    "open": float(op[s_idx]),
                    "close": float(cl[s_idx]),
                    "volume": float(vol_arr[k, s_idx]),
                }
                for s_idx in range(n_syms)
                if np.isfinite(cl[s_idx])
            }
            pos_dict = {symbols[s_idx]: float(qty[s_idx]) for s_idx in range(n_syms)}
            raw_targets = on_bar(ts, bar_slice, pos_dict, equity_close)
            target_vec = np.zeros(n_syms, dtype="float64")
            for s_idx, sym in enumerate(symbols):
                if sym in raw_targets:
                    target_vec[s_idx] = float(raw_targets[sym])
            pending_weights = target_vec
        elif static_weights_arr is not None:
            pending_weights = static_weights_arr[k].copy()

    trades_df = (
        pd.DataFrame(trade_rows, columns=list(TRADE_COLUMNS))
        if trade_rows
        else empty_trades_frame()
    )
    return _IntradayPassResult(
        equity=equity_out,
        cash=cash_out,
        positions=positions_out,
        weights=weights_out,
        gross_exposure=gross_exp_out,
        net_exposure=net_exp_out,
        turnover=turnover_out,
        trades=trades_df,
    )


def run_intraday_backtest(
    bars: pd.DataFrame,
    target_weights: pd.DataFrame | pd.Series | None = None,
    *,
    on_bar: IntradayCallback | None = None,
    cost_model: CostModel | None = None,
    initial_equity: float = 100_000.0,
    adv20_notional: Mapping[str, float] | pd.DataFrame | None = None,
    flatten_time_ny: time = time(15, 55),
    no_entry_before_ny: time | None = None,
    min_trade_notional: float | None = None,
) -> BacktestOutput:
    """Run an event-driven 1-minute intraday backtest, guaranteed flat by close.

    Provide either ``target_weights`` (wide ``ts x symbol`` or long ``(symbol, ts)``) or
    an event callback ``on_bar(ts, bar_slice, positions, equity) -> {symbol: weight}``.

    Conventions enforced:
    - Signal on closed bar ``t`` executes at **open of bar ``t+1``**.
    - Half-spread is **doubled** via ``CostModel(..., is_intraday=True)``.
    - Positions are flattened starting at ``flatten_time_ny`` (default ``15:55`` NY) and
      force-closed by the final bar of every session (zero overnight risk / borrow cost).
    """
    if (target_weights is None) == (on_bar is None):
        raise ValueError("Provide exactly one of 'target_weights' or 'on_bar'")
    if initial_equity <= 0.0:
        raise ValueError(f"initial_equity must be > 0, got {initial_equity!r}")

    cm = cost_model or CostModel()
    eff_min_notional = (
        float(min_trade_notional)
        if min_trade_notional is not None
        else max(1e-8, 1e-7 * float(initial_equity))
    )
    open_w, close_w, vol_w = _normalize_bars_wide(bars)
    timestamps = pd.DatetimeIndex(open_w.index)
    symbols = list(open_w.columns)

    ny_index = timestamps.tz_convert(NY_TZ)
    ny_dates = [ts.date() for ts in ny_index]
    ny_times = [ts.time() for ts in ny_index]

    static_weights_arr: np.ndarray | None = None
    if target_weights is not None:
        weights_w = _normalize_target_weights_wide(target_weights, timestamps, symbols)
        static_weights_arr = weights_w.to_numpy(dtype="float64")

    open_arr = open_w.to_numpy(dtype="float64")
    close_arr = close_w.to_numpy(dtype="float64")
    close_ffill_arr = close_w.ffill().to_numpy(dtype="float64")
    vol_arr = vol_w.to_numpy(dtype="float64")
    adv20_arr = _compute_intraday_adv20(
        timestamps, ny_dates, symbols, close_arr, vol_arr, adv20_notional
    )
    half_spread_bps_arr = cm.half_spread_bps_array(symbols, is_intraday=True)

    gross_res = _simulate_intraday_pass(
        timestamps=timestamps,
        ny_dates=ny_dates,
        ny_times=ny_times,
        symbols=symbols,
        open_arr=open_arr,
        close_arr=close_arr,
        close_ffill_arr=close_ffill_arr,
        vol_arr=vol_arr,
        static_weights_arr=static_weights_arr,
        on_bar=on_bar,
        adv20_arr=adv20_arr,
        half_spread_bps_arr=half_spread_bps_arr,
        cost_model=cm,
        initial_equity=initial_equity,
        flatten_time_ny=flatten_time_ny,
        no_entry_before_ny=no_entry_before_ny,
        apply_costs=False,
        min_trade_notional=eff_min_notional,
    )
    net_res = _simulate_intraday_pass(
        timestamps=timestamps,
        ny_dates=ny_dates,
        ny_times=ny_times,
        symbols=symbols,
        open_arr=open_arr,
        close_arr=close_arr,
        close_ffill_arr=close_ffill_arr,
        vol_arr=vol_arr,
        static_weights_arr=static_weights_arr,
        on_bar=on_bar,
        adv20_arr=adv20_arr,
        half_spread_bps_arr=half_spread_bps_arr,
        cost_model=cm,
        initial_equity=initial_equity,
        flatten_time_ny=flatten_time_ny,
        no_entry_before_ny=no_entry_before_ny,
        apply_costs=True,
        min_trade_notional=eff_min_notional,
    )

    eq_net = pd.Series(net_res.equity, index=timestamps, name="equity_net", dtype="float64")
    eq_gross = pd.Series(gross_res.equity, index=timestamps, name="equity_gross", dtype="float64")
    ret_net = eq_net.pct_change().fillna(0.0).rename("returns_net")
    ret_gross = eq_gross.pct_change().fillna(0.0).rename("returns_gross")
    zero_borrow = pd.Series(0.0, index=timestamps, name="borrow_costs", dtype="float64")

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
        borrow_costs=zero_borrow,
        trades_net=net_res.trades,
        trades_gross=gross_res.trades,
        round_trips_net=extract_round_trip_trades(net_res.trades),
        round_trips_gross=extract_round_trip_trades(gross_res.trades),
        initial_equity=float(initial_equity),
        cost_config=cm.config.to_dict(),
    )
