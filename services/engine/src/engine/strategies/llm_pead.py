"""LLM Post-Earnings Announcement Drift (``llm_pead``) strategy & CAR event study.

Reads structured ``EarningsRelease`` extractions from ``llm_extractions`` joined with
``documents.available_at``, computes the composite score defined in ``config/strategies.yaml``,
and holds the top quintile (optional short bottom quintile) for ``holding_days`` trading days
starting at the first open after ``available_at`` (causal ``available_at <= bar_ts``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from common.config import load_yaml_config
from common.db import create_session_factory, session_scope
from common.models import Document, LLMExtraction
from common.time_utils import ensure_utc
from engine.strategies._helpers import load_etf_symbols, normalize_bars_multiindex, pivot_bars_ohlc
from engine.strategies.base import register_strategy, validate_signals_frame

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_GUIDANCE_MAP: dict[str, float] = {
    "raised": 1.0,
    "maintained": 0.0,
    "none": 0.0,
    "lowered": -1.0,
    "withdrawn": -1.0,
}

_VS_GUIDANCE_MAP: dict[str, float] = {
    "above": 1.0,
    "in_line": 0.0,
    "n/a": 0.0,
    "below": -1.0,
}

DEFAULT_SCORE_WEIGHTS: dict[str, float] = {
    "guidance_direction": 0.40,
    "tone": 0.30,
    "revenue_vs_prior_guidance": 0.15,
    "eps_vs_prior_guidance": 0.15,
}


def load_pead_config() -> dict[str, Any]:
    """Load ``llm_pead`` parameters from ``config/strategies.yaml``."""
    cfg = load_yaml_config("strategies.yaml")
    return dict(cfg.get("llm_pead") or {})


def score_earnings_extraction(
    extraction: Mapping[str, Any],
    *,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Compute composite PEAD score in ``[-1, 1]`` from an ``EarningsRelease`` dict."""
    w = (
        weights
        if weights is not None
        else (load_pead_config().get("score_weights") or DEFAULT_SCORE_WEIGHTS)
    )
    g_val = _GUIDANCE_MAP.get(str(extraction.get("guidance_direction", "none")).lower(), 0.0)
    rev_val = _VS_GUIDANCE_MAP.get(
        str(extraction.get("revenue_vs_prior_guidance", "n/a")).lower(), 0.0
    )
    eps_val = _VS_GUIDANCE_MAP.get(str(extraction.get("eps_vs_prior_guidance", "n/a")).lower(), 0.0)
    raw_tone = extraction.get("tone", 0.0)
    tone_val = max(-1.0, min(1.0, float(raw_tone))) if raw_tone is not None else 0.0

    score = (
        float(w.get("guidance_direction", 0.40)) * g_val
        + float(w.get("tone", 0.30)) * tone_val
        + float(w.get("revenue_vs_prior_guidance", 0.15)) * rev_val
        + float(w.get("eps_vs_prior_guidance", 0.15)) * eps_val
    )
    return float(max(-1.0, min(1.0, score)))


def load_pead_events_from_db(
    engine: Engine,
    *,
    model: str | None = None,
    schema_name: str = "EarningsRelease",
    prompt_version: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Load valid ``EarningsRelease`` extractions joined with ``documents.available_at``."""
    sf = create_session_factory(engine)
    with session_scope(sf) as session:
        stmt = (
            select(
                Document.id.label("document_id"),
                Document.symbol,
                Document.available_at,
                LLMExtraction.model,
                LLMExtraction.prompt_version,
                LLMExtraction.output,
                LLMExtraction.confidence,
            )
            .join(LLMExtraction, LLMExtraction.document_id == Document.id)
            .where(
                LLMExtraction.schema_name == schema_name,
                LLMExtraction.valid.is_(True),
                Document.symbol.is_not(None),
            )
        )
        if model is not None:
            stmt = stmt.where(LLMExtraction.model == model)
        if prompt_version is not None:
            stmt = stmt.where(LLMExtraction.prompt_version == prompt_version)
        if start is not None:
            stmt = stmt.where(Document.available_at >= ensure_utc(start))
        if end is not None:
            stmt = stmt.where(Document.available_at <= ensure_utc(end))
        stmt = stmt.order_by(Document.available_at, Document.symbol)
        rows = session.execute(stmt).all()

    if not rows:
        return pd.DataFrame(
            columns=[
                "document_id",
                "symbol",
                "available_at",
                "model",
                "score",
                "tone",
                "confidence",
            ]
        )

    records: list[dict[str, Any]] = []
    for r in rows:
        out = dict(r.output or {})
        records.append(
            {
                "document_id": int(r.document_id),
                "symbol": str(r.symbol).strip().upper(),
                "available_at": ensure_utc(r.available_at),
                "model": str(r.model),
                "score": score_earnings_extraction(out),
                "tone": float(out.get("tone", 0.0)),
                "guidance_direction": str(out.get("guidance_direction", "none")),
                "confidence": float(r.confidence) if r.confidence is not None else 0.5,
            }
        )
    df = pd.DataFrame(records)
    df["available_at"] = pd.to_datetime(df["available_at"], utc=True)
    # Deduplicate same (symbol, available_at) keeping the latest model/extraction
    return (
        df.drop_duplicates(subset=["symbol", "available_at"], keep="last")
        .sort_values(["available_at", "symbol"])
        .reset_index(drop=True)
    )


class LlmPeadStrategy:
    """Monthly top-quintile post-earnings announcement drift strategy."""

    def __init__(
        self,
        *,
        events_df: pd.DataFrame | None = None,
        holding_days: int | None = None,
        top_quintile: float | None = None,
        allow_short: bool | None = None,
        lookback_events_window_days: int = 90,
        min_events_for_quintile: int = 5,
        max_position_weight: float = 0.10,
        trade_etfs: bool = False,
        strategy_name: str = "llm_pead",
    ) -> None:
        cfg = load_pead_config()
        self._events_df = events_df.copy() if events_df is not None else None
        self.holding_days = int(
            holding_days if holding_days is not None else cfg.get("holding_days", 40)
        )
        self.top_quintile = float(
            top_quintile if top_quintile is not None else cfg.get("top_quintile", 0.20)
        )
        self.allow_short = bool(
            allow_short if allow_short is not None else cfg.get("allow_short", False)
        )
        self.lookback_events_window_days = int(lookback_events_window_days)
        self.min_events_for_quintile = int(min_events_for_quintile)
        self.max_position_weight = float(max_position_weight)
        self.trade_etfs = bool(trade_etfs)
        self._strategy_name = str(strategy_name)
        self._etfs = load_etf_symbols()

    @property
    def name(self) -> str:
        return self._strategy_name

    @property
    def version(self) -> str:
        return "1.0"

    @property
    def timeframe(self) -> Literal["1Day", "1Min"]:
        return "1Day"

    @property
    def rebalance_mode(self) -> Literal["always", "entry_exit"]:
        return "always"

    def required_features(self) -> list[str]:
        return []

    def _compute_target_weights(self, bars: pd.DataFrame) -> pd.DataFrame:
        if bars.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"), dtype="float64")

        norm_bars = normalize_bars_multiindex(bars)
        _, _, _, close_wide = pivot_bars_ohlc(norm_bars)
        timestamps = pd.DatetimeIndex(close_wide.index)
        all_syms = sorted(str(s).strip().upper() for s in close_wide.columns)
        zero_wide = pd.DataFrame(0.0, index=timestamps, columns=all_syms, dtype="float64")
        if self._events_df is None or self._events_df.empty or len(timestamps) == 0:
            return zero_wide

        symbols = [s for s in all_syms if self.trade_etfs or s not in self._etfs]
        sym_set = set(symbols)
        if not sym_set:
            return zero_wide

        ev = self._events_df.copy()
        ev["symbol"] = ev["symbol"].astype(str).str.strip().str.upper()
        ev["available_at"] = pd.to_datetime(ev["available_at"], utc=True)
        ev["score"] = ev["score"].astype("float64")
        ev = ev.loc[ev["symbol"].isin(sym_set)].sort_values("available_at").reset_index(drop=True)
        if ev.empty:
            return zero_wide

        # Map each event to the first bar timestamp >= available_at (causal)
        ts_ns = timestamps.as_unit("ns").asi8
        ev_ns = pd.DatetimeIndex(ev["available_at"]).as_unit("ns").asi8
        first_bar_idx = np.searchsorted(ts_ns, ev_ns, side="left")
        ev["obs_bar_idx"] = first_bar_idx
        ev = ev.loc[ev["obs_bar_idx"] < len(timestamps)].reset_index(drop=True)
        if ev.empty:
            return zero_wide

        n_bars = len(timestamps)
        sym_to_col = {s: idx for idx, s in enumerate(all_syms)}
        weights = np.zeros((n_bars, len(all_syms)), dtype=np.float64)

        active_holds: dict[str, tuple[int, int, float]] = {}  # sym -> (expiry_idx, side, score)
        ev_by_bar: dict[int, list[tuple[str, float]]] = {}
        for obs_idx_val, sym_val, score_val in zip(
            ev["obs_bar_idx"].astype(int).tolist(),
            ev["symbol"].astype(str).tolist(),
            ev["score"].astype(float).tolist(),
            strict=True,
        ):
            ev_by_bar.setdefault(obs_idx_val, []).append((sym_val, score_val))

        history_scores: list[tuple[int, float]] = []  # (bar_idx, score)
        for t in range(n_bars):
            expired = [s for s, (exp_idx, _, _) in active_holds.items() if t >= exp_idx]
            for s in expired:
                del active_holds[s]

            if t in ev_by_bar:
                for _sym, sc in ev_by_bar[t]:
                    history_scores.append((t, sc))
                min_bar = max(0, t - self.lookback_events_window_days)
                recent_vals = [sc for b_idx, sc in history_scores if b_idx >= min_bar]
                if len(recent_vals) >= self.min_events_for_quintile:
                    hi_cut = float(np.quantile(recent_vals, 1.0 - self.top_quintile))
                    lo_cut = float(np.quantile(recent_vals, self.top_quintile))
                else:
                    hi_cut = 0.25
                    lo_cut = -0.25

                for sym, sc in ev_by_bar[t]:
                    if sc >= hi_cut and sc > 0.0:
                        active_holds[sym] = (t + self.holding_days, 1, sc)
                    elif self.allow_short and sc <= lo_cut and sc < 0.0:
                        active_holds[sym] = (t + self.holding_days, -1, sc)
                    elif sym in active_holds:
                        del active_holds[sym]

            if active_holds:
                n_act = len(active_holds)
                eq_w = min(self.max_position_weight, 1.0 / float(n_act))
                for sym, (_, side, _) in active_holds.items():
                    weights[t, sym_to_col[sym]] = float(side) * eq_w

        return pd.DataFrame(weights, index=timestamps, columns=all_syms, dtype="float64")

    def target_weights(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Return signed wide ``(ts x symbol)`` target weights for backtesting & combining."""
        del feats
        return self._compute_target_weights(bars)

    def rebalance_mask(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.Series[bool]:
        """Rebalance on bars where target PEAD holdings change."""
        del feats
        w = self._compute_target_weights(bars)
        if w.empty:
            return pd.Series(dtype="bool", index=w.index, name="rebalance")
        mask = w.ne(w.shift(1).fillna(0.0)).any(axis=1)
        return mask.astype("bool").rename("rebalance")

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Generate causal PEAD signals from stored ``events_df``."""
        del feats
        w_df = self._compute_target_weights(bars)
        if w_df.empty:
            return validate_signals_frame(
                pd.DataFrame(columns=["symbol", "ts", "side", "strength"])
            )
        w_arr = w_df.to_numpy(dtype=np.float64)
        timestamps = w_df.index
        symbols = list(w_df.columns)
        rows: list[dict[str, Any]] = []
        for t in range(len(timestamps)):
            nz = np.flatnonzero(np.abs(w_arr[t]) > 1e-12)
            for j in nz:
                w_val = float(w_arr[t, j])
                rows.append(
                    {
                        "symbol": symbols[j],
                        "ts": timestamps[t],
                        "side": 1 if w_val > 0 else -1,
                        "strength": abs(w_val),
                    }
                )
        return validate_signals_frame(
            pd.DataFrame(rows, columns=["symbol", "ts", "side", "strength"])
        )


def compute_pead_event_study(
    events_df: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    benchmark_symbol: str = "SPY",
    horizon: int = 60,
    n_quintiles: int = 5,
) -> pd.DataFrame:
    """Compute Cumulative Abnormal Return (CAR vs SPY) for days ``0..horizon`` by score quintile."""
    cols = ["quintile", "day", "mean_car", "std_car", "ci_low", "ci_high", "n_events"]
    if events_df.empty or bars.empty:
        return pd.DataFrame(columns=cols)

    norm_bars = normalize_bars_multiindex(bars)
    open_wide, _, _, close_wide = pivot_bars_ohlc(norm_bars)
    if benchmark_symbol not in close_wide.columns:
        return pd.DataFrame(columns=cols)

    timestamps = pd.DatetimeIndex(close_wide.index)
    ts_ns = timestamps.as_unit("ns").asi8
    spy_close = close_wide[benchmark_symbol].to_numpy(dtype=np.float64)
    spy_open = open_wide[benchmark_symbol].to_numpy(dtype=np.float64)

    ev = events_df.copy()
    ev["symbol"] = ev["symbol"].astype(str).str.strip().str.upper()
    ev["available_at"] = pd.to_datetime(ev["available_at"], utc=True)
    ev["score"] = ev["score"].astype("float64")
    ev = (
        ev.loc[ev["symbol"].isin(close_wide.columns)]
        .dropna(subset=["score"])
        .reset_index(drop=True)
    )
    if len(ev) < n_quintiles:
        return pd.DataFrame(columns=cols)

    # Assign score quintiles using rank percentiles so ties don't break qcut
    ranks = ev["score"].rank(method="first", pct=True)
    ev["quintile"] = np.ceil(ranks * n_quintiles).clip(1, n_quintiles).astype(int)

    by_q_day: dict[tuple[int, int], list[float]] = {}
    avail_ns_arr = pd.DatetimeIndex(ev["available_at"]).as_unit("ns").asi8
    for sym, q, avail_ns in zip(
        ev["symbol"].astype(str).tolist(),
        ev["quintile"].astype(int).tolist(),
        avail_ns_arr.tolist(),
        strict=True,
    ):
        obs_idx = int(np.searchsorted(ts_ns, int(avail_ns), side="left"))
        entry_idx = obs_idx + 1  # First open AFTER bar where document became available
        if entry_idx >= len(timestamps):
            continue

        s_open = float(open_wide[sym].iloc[entry_idx])
        b_open = float(spy_open[entry_idx])
        if not (np.isfinite(s_open) and s_open > 0 and np.isfinite(b_open) and b_open > 0):
            continue

        s_close_arr = close_wide[sym].to_numpy(dtype=np.float64)
        max_h = min(horizon, len(timestamps) - 1 - entry_idx)
        for d in range(0, max_h + 1):
            sc = float(s_close_arr[entry_idx + d])
            bc = float(spy_close[entry_idx + d])
            if np.isfinite(sc) and sc > 0 and np.isfinite(bc) and bc > 0:
                abn_ret = (sc / s_open - 1.0) - (bc / b_open - 1.0)
                by_q_day.setdefault((q, d), []).append(abn_ret)

    out_rows: list[dict[str, Any]] = []
    for (q, d), vals in sorted(by_q_day.items()):
        arr = np.asarray(vals, dtype=np.float64)
        n_ev = len(arr)
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr, ddof=1)) if n_ev > 1 else 0.0
        se = std_v / math.sqrt(n_ev) if n_ev > 1 else 0.0
        out_rows.append(
            {
                "quintile": q,
                "day": d,
                "mean_car": mean_v,
                "std_car": std_v,
                "ci_low": mean_v - 1.96 * se,
                "ci_high": mean_v + 1.96 * se,
                "n_events": n_ev,
            }
        )
    return pd.DataFrame(out_rows, columns=cols)


def plot_pead_event_study(car_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot 0..60 trading-day CAR by PEAD score quintile with 95% confidence bands."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {1: "#c0392b", 2: "#e67e22", 3: "#7f8c8d", 4: "#2980b9", 5: "#27ae60"}
    if not car_df.empty:
        for q in sorted(car_df["quintile"].unique()):
            sub = car_df.loc[car_df["quintile"] == q].sort_values("day")
            label = f"Q{q} ({'Lowest' if q == 1 else 'Highest' if q == 5 else 'Mid'})"
            col = colors.get(int(q), "#34495e")
            ax.plot(sub["day"], sub["mean_car"] * 100.0, label=label, color=col, linewidth=2.0)
            if q in (1, 5):
                ax.fill_between(
                    sub["day"],
                    sub["ci_low"] * 100.0,
                    sub["ci_high"] * 100.0,
                    color=col,
                    alpha=0.15,
                )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_title("LLM-PEAD Event Study: Cumulative Abnormal Return vs SPY (Days 0..60)")
    ax.set_xlabel("Trading Days After Entry Open")
    ax.set_ylabel("Cumulative Abnormal Return (%)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


register_strategy(LlmPeadStrategy(), overwrite=True)
