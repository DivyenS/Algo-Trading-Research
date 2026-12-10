"""Shared backtest output structures and round-trip trade accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

TRADE_COLUMNS: tuple[str, ...] = (
    "ts",
    "symbol",
    "side",
    "shares",
    "price",
    "notional",
    "commission",
    "spread_cost",
    "slippage_cost",
    "total_cost",
    "adv20_notional",
)

ROUND_TRIP_COLUMNS: tuple[str, ...] = (
    "symbol",
    "side",
    "entry_ts",
    "exit_ts",
    "shares",
    "entry_price",
    "exit_price",
    "gross_pnl",
    "trade_costs",
    "borrow_cost",
    "net_pnl",
    "gross_return_pct",
    "net_return_pct",
    "holding_days",
)


def empty_trades_frame() -> pd.DataFrame:
    """Return an empty trades DataFrame with canonical schema."""
    return pd.DataFrame(
        {
            "ts": pd.Series(dtype="datetime64[ns, UTC]"),
            "symbol": pd.Series(dtype="object"),
            "side": pd.Series(dtype="object"),
            "shares": pd.Series(dtype="float64"),
            "price": pd.Series(dtype="float64"),
            "notional": pd.Series(dtype="float64"),
            "commission": pd.Series(dtype="float64"),
            "spread_cost": pd.Series(dtype="float64"),
            "slippage_cost": pd.Series(dtype="float64"),
            "total_cost": pd.Series(dtype="float64"),
            "adv20_notional": pd.Series(dtype="float64"),
        }
    )


def empty_round_trips_frame() -> pd.DataFrame:
    """Return an empty closed round-trip trades DataFrame with canonical schema."""
    return pd.DataFrame(
        {
            "symbol": pd.Series(dtype="object"),
            "side": pd.Series(dtype="int8"),
            "entry_ts": pd.Series(dtype="datetime64[ns, UTC]"),
            "exit_ts": pd.Series(dtype="datetime64[ns, UTC]"),
            "shares": pd.Series(dtype="float64"),
            "entry_price": pd.Series(dtype="float64"),
            "exit_price": pd.Series(dtype="float64"),
            "gross_pnl": pd.Series(dtype="float64"),
            "trade_costs": pd.Series(dtype="float64"),
            "borrow_cost": pd.Series(dtype="float64"),
            "net_pnl": pd.Series(dtype="float64"),
            "gross_return_pct": pd.Series(dtype="float64"),
            "net_return_pct": pd.Series(dtype="float64"),
            "holding_days": pd.Series(dtype="float64"),
        }
    )


@dataclass
class _OpenLeg:
    qty: float = 0.0  # signed (+ long, - short)
    avg_price: float = 0.0
    entry_cost: float = 0.0
    borrow_cost: float = 0.0
    entry_ts: pd.Timestamp | None = None


def extract_round_trip_trades(
    trades: pd.DataFrame,
    *,
    borrow_by_bar: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Reconstruct closed round-trip trades from chronological fills using average-cost ledger.

    When ``borrow_by_bar`` (wide ``ts x symbol`` daily short borrow USD) is supplied,
    borrow costs accrued while a short leg is open are allocated proportionally on close.
    """
    if trades.empty:
        return empty_round_trips_frame()

    ordered = trades.sort_values(["ts", "symbol"]).reset_index(drop=True)
    # Pre-index per-symbol borrow series for fast slicing if provided
    borrow_series: dict[str, pd.Series] = {}
    if borrow_by_bar is not None and not borrow_by_bar.empty:
        for col in borrow_by_bar.columns:
            s = borrow_by_bar[col]
            if float(s.sum()) > 0.0:
                borrow_series[str(col)] = s.sort_index()

    legs: dict[str, _OpenLeg] = {}
    last_borrow_ts: dict[str, pd.Timestamp | None] = {}
    closed_rows: list[dict[str, Any]] = []

    def _accrue_borrow(sym: str, up_to_ts: pd.Timestamp) -> None:
        leg = legs.get(sym)
        b_ser = borrow_series.get(sym)
        if leg is None or b_ser is None or leg.qty >= 0.0:
            last_borrow_ts[sym] = up_to_ts
            return
        prev_ts = last_borrow_ts.get(sym)
        if prev_ts is None:
            mask = b_ser.index < up_to_ts
        else:
            mask = (b_ser.index >= prev_ts) & (b_ser.index < up_to_ts)
        accrued = float(b_ser.loc[mask].sum())
        leg.borrow_cost += accrued
        last_borrow_ts[sym] = up_to_ts

    eps = 1e-12
    sym_list: list[str] = ordered["symbol"].astype(str).tolist()
    ts_list: list[pd.Timestamp] = [
        pd.Timestamp(t) for t in pd.to_datetime(ordered["ts"], utc=True).tolist()
    ]
    qty_arr = ordered["shares"].to_numpy(dtype="float64")
    px_arr = ordered["price"].to_numpy(dtype="float64")
    cost_arr = ordered["total_cost"].to_numpy(dtype="float64")

    for i in range(len(ordered)):
        sym = sym_list[i]
        ts = ts_list[i]
        delta_qty = float(qty_arr[i])
        price = float(px_arr[i])
        fill_cost = float(cost_arr[i])
        if abs(delta_qty) <= eps:
            continue

        leg = legs.setdefault(sym, _OpenLeg())
        _accrue_borrow(sym, ts)

        # Case 1: opening fresh or adding to same direction
        if abs(leg.qty) <= eps or (leg.qty * delta_qty > 0.0):
            new_qty = leg.qty + delta_qty
            if abs(leg.qty) <= eps:
                leg.entry_ts = ts
                leg.avg_price = price
            else:
                leg.avg_price = (abs(leg.qty) * leg.avg_price + abs(delta_qty) * price) / abs(
                    new_qty
                )
            leg.qty = new_qty
            leg.entry_cost += fill_cost
            continue

        # Case 2: reducing, closing, or flipping existing position
        open_abs = abs(leg.qty)
        fill_abs = abs(delta_qty)
        closed_abs = min(open_abs, fill_abs)
        frac_open = closed_abs / open_abs
        frac_fill = closed_abs / fill_abs

        side = 1 if leg.qty > 0.0 else -1
        gross_pnl = side * closed_abs * (price - leg.avg_price)
        alloc_entry_cost = leg.entry_cost * frac_open
        alloc_exit_cost = fill_cost * frac_fill
        alloc_borrow = leg.borrow_cost * frac_open
        trade_costs = alloc_entry_cost + alloc_exit_cost
        net_pnl = gross_pnl - trade_costs - alloc_borrow

        entry_notional = closed_abs * leg.avg_price
        gross_ret = gross_pnl / entry_notional if entry_notional > 0.0 else 0.0
        net_ret = net_pnl / entry_notional if entry_notional > 0.0 else 0.0
        entry_ts = leg.entry_ts if leg.entry_ts is not None else ts
        holding_days = max(0.0, (ts - entry_ts).total_seconds() / 86_400.0)

        closed_rows.append(
            {
                "symbol": sym,
                "side": np.int8(side),
                "entry_ts": entry_ts,
                "exit_ts": ts,
                "shares": closed_abs,
                "entry_price": leg.avg_price,
                "exit_price": price,
                "gross_pnl": gross_pnl,
                "trade_costs": trade_costs,
                "borrow_cost": alloc_borrow,
                "net_pnl": net_pnl,
                "gross_return_pct": gross_ret,
                "net_return_pct": net_ret,
                "holding_days": holding_days,
            }
        )

        remaining_qty = leg.qty + delta_qty
        if abs(remaining_qty) <= eps:
            legs[sym] = _OpenLeg()
        elif remaining_qty * leg.qty > 0.0:
            # Partially reduced existing position
            leg.qty = remaining_qty
            leg.entry_cost -= alloc_entry_cost
            leg.borrow_cost -= alloc_borrow
        else:
            # Flipped direction: remainder opens a new leg at current price
            rem_fill_cost = fill_cost - alloc_exit_cost
            legs[sym] = _OpenLeg(
                qty=remaining_qty,
                avg_price=price,
                entry_cost=rem_fill_cost,
                borrow_cost=0.0,
                entry_ts=ts,
            )

    if not closed_rows:
        return empty_round_trips_frame()
    return pd.DataFrame(closed_rows, columns=list(ROUND_TRIP_COLUMNS))


@dataclass(frozen=True)
class BacktestOutput:
    """Complete output of a daily or intraday backtest (before and after costs)."""

    equity_net: pd.Series
    equity_gross: pd.Series
    returns_net: pd.Series
    returns_gross: pd.Series
    cash_net: pd.Series
    cash_gross: pd.Series
    positions_net: pd.DataFrame
    positions_gross: pd.DataFrame
    weights_net: pd.DataFrame
    gross_exposure: pd.Series
    net_exposure: pd.Series
    turnover: pd.Series
    borrow_costs: pd.Series
    trades_net: pd.DataFrame
    trades_gross: pd.DataFrame
    round_trips_net: pd.DataFrame
    round_trips_gross: pd.DataFrame
    initial_equity: float
    cost_config: dict[str, Any]

    @property
    def total_trade_costs(self) -> float:
        """Sum of all execution costs (commission + spread + slippage) in USD."""
        if self.trades_net.empty:
            return 0.0
        return float(self.trades_net["total_cost"].sum())

    @property
    def total_borrow_costs(self) -> float:
        """Sum of all daily short-borrow costs in USD."""
        return float(self.borrow_costs.sum())

    @property
    def total_costs(self) -> float:
        """Total transaction + short-borrow costs in USD."""
        return self.total_trade_costs + self.total_borrow_costs

    @property
    def drawdown_net(self) -> pd.Series:
        """Drawdown series ``(equity / running_peak - 1)`` for the net equity curve."""
        peak = self.equity_net.cummax()
        return (self.equity_net / peak - 1.0).rename("drawdown_net")

    @property
    def drawdown_gross(self) -> pd.Series:
        """Drawdown series ``(equity / running_peak - 1)`` for the gross equity curve."""
        peak = self.equity_gross.cummax()
        return (self.equity_gross / peak - 1.0).rename("drawdown_gross")
