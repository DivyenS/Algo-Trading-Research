"""Strategy protocol, registry, signal validation, and benchmark baseline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd

REQUIRED_SIGNAL_COLUMNS: tuple[str, ...] = ("symbol", "ts", "side", "strength")
VALID_SIDES: frozenset[int] = frozenset({-1, 0, 1})


@runtime_checkable
class Strategy(Protocol):
    """Point-in-time trading strategy interface.

    Implementations must only use information available at or before timestamp ``ts``.
    """

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def timeframe(self) -> Literal["1Day", "1Min"]: ...

    def required_features(self) -> list[str]:
        """Return feature column names required from ``feats``."""
        ...

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Return columns ``[symbol, ts, side(-1/0/1), strength(float)]``.

        Must be point-in-time (no look-ahead bias).
        """
        ...


STRATEGIES: dict[str, Strategy] = {}


def register_strategy(strategy: Strategy, *, overwrite: bool = False) -> Strategy:
    """Register a strategy instance in the global ``STRATEGIES`` registry."""
    if not isinstance(strategy, Strategy):
        raise TypeError(f"Object {strategy!r} does not satisfy the Strategy protocol")
    key = strategy.name.strip()
    if not key:
        raise ValueError("Strategy name must be a non-empty string")
    if key in STRATEGIES and not overwrite:
        raise ValueError(f"Strategy {key!r} is already registered")
    STRATEGIES[key] = strategy
    return strategy


def get_strategy(name: str) -> Strategy:
    """Look up a registered strategy by name."""
    key = name.strip()
    if key not in STRATEGIES:
        available = ", ".join(sorted(STRATEGIES)) or "<none>"
        raise KeyError(f"Unknown strategy {key!r}. Available strategies: {available}")
    return STRATEGIES[key]


def list_strategies() -> list[str]:
    """Return sorted names of all registered strategies."""
    return sorted(STRATEGIES)


def validate_signals_frame(signals: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a strategy output DataFrame.

    Ensures columns ``[symbol, ts, side, strength]`` exist, ``symbol`` is uppercase,
    ``ts`` is timezone-aware UTC, ``side`` is in ``{-1, 0, 1}``, and ``strength`` is
    finite ``float64``.
    """
    missing = [col for col in REQUIRED_SIGNAL_COLUMNS if col not in signals.columns]
    if missing:
        raise ValueError(f"Signals DataFrame missing required columns: {missing}")

    if signals.empty:
        return pd.DataFrame(
            {
                "symbol": pd.Series(dtype="object"),
                "ts": pd.Series(dtype="datetime64[ns, UTC]"),
                "side": pd.Series(dtype="int8"),
                "strength": pd.Series(dtype="float64"),
            }
        )

    out = signals.loc[:, list(REQUIRED_SIGNAL_COLUMNS)].copy()
    out["symbol"] = out["symbol"].astype(str).str.strip().str.upper()
    out["ts"] = pd.to_datetime(out["ts"], utc=True)

    sides = out["side"].to_numpy()
    if np.any(pd.isna(sides)):
        raise ValueError("Signals 'side' column must not contain NaN")
    side_ints = out["side"].astype("int64")
    invalid_sides = set(side_ints.unique().tolist()) - VALID_SIDES
    if invalid_sides:
        raise ValueError(
            f"Invalid signal side values {sorted(invalid_sides)}; expected -1, 0, or 1"
        )
    out["side"] = side_ints.astype("int8")

    strengths = out["strength"].astype("float64")
    if not bool(np.all(np.isfinite(strengths.to_numpy(dtype="float64")))):
        raise ValueError("Signals 'strength' column must contain only finite numbers")
    out["strength"] = strengths

    dupes = out.duplicated(subset=["symbol", "ts"], keep=False)
    if bool(dupes.any()):
        raise ValueError("Signals DataFrame contains duplicate (symbol, ts) rows")

    return out.sort_values(["ts", "symbol"]).reset_index(drop=True)


@dataclass(frozen=True, slots=True)
class BuyAndHoldStrategy:
    """Simple point-in-time buy-and-hold benchmark strategy.

    Emits ``side=+1, strength=1.0`` for configured benchmark symbols (default ``("SPY",)``;
    if none of the requested symbols are present in ``bars``, holds all symbols present in
    ``bars`` equally).
    """

    name: str = "buy_and_hold"
    version: str = "1.0"
    timeframe: Literal["1Day", "1Min"] = "1Day"
    symbols: tuple[str, ...] = ("SPY",)

    def required_features(self) -> list[str]:
        """Return empty list; buy-and-hold uses only bar timestamps."""
        return []

    def with_symbols(self, symbols: Sequence[str]) -> BuyAndHoldStrategy:
        """Return a copy restricted to ``symbols``."""
        return BuyAndHoldStrategy(
            name=self.name,
            version=self.version,
            timeframe=self.timeframe,
            symbols=tuple(s.strip().upper() for s in symbols if s.strip()),
        )

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Emit constant long signal ``(side=1, strength=1.0)`` for target symbols."""
        del feats
        if bars.empty:
            return validate_signals_frame(pd.DataFrame(columns=list(REQUIRED_SIGNAL_COLUMNS)))

        if isinstance(bars.index, pd.MultiIndex) and {"symbol", "ts"}.issubset(bars.index.names):
            frame = bars.index.to_frame(index=False)
        elif {"symbol", "ts"}.issubset(bars.columns):
            frame = bars.loc[:, ["symbol", "ts"]].copy()
        else:
            raise ValueError("bars must have (symbol, ts) MultiIndex or symbol/ts columns")

        frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True)

        available = set(frame["symbol"].unique().tolist())
        wanted = {s.upper() for s in self.symbols} if self.symbols else available
        chosen = wanted & available if (wanted & available) else available

        selected = frame.loc[frame["symbol"].isin(chosen), ["symbol", "ts"]].drop_duplicates()
        selected["side"] = np.int8(1)
        selected["strength"] = np.float64(1.0)
        return validate_signals_frame(selected)


register_strategy(BuyAndHoldStrategy(), overwrite=True)
