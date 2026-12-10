"""Unit tests for the Strategy protocol, registry, and signal validation."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import pytest

from engine.strategies import (
    STRATEGIES,
    BuyAndHoldStrategy,
    Strategy,
    get_strategy,
    list_strategies,
    register_strategy,
    validate_signals_frame,
)


class _DummyStrategy:
    name: str = "dummy_test_strategy"
    version: str = "0.1"
    timeframe: Literal["1Day", "1Min"] = "1Day"

    def required_features(self) -> list[str]:
        return ["ret_1d"]

    def generate(self, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        del feats
        idx = bars.index.to_frame(index=False)
        idx["side"] = 1
        idx["strength"] = 0.5
        return validate_signals_frame(idx)


@pytest.mark.unit
def test_protocol_and_registry_roundtrip() -> None:
    strat = _DummyStrategy()
    assert isinstance(strat, Strategy)
    assert "buy_and_hold" in STRATEGIES
    assert "buy_and_hold" in list_strategies()

    register_strategy(strat, overwrite=True)
    try:
        assert get_strategy("dummy_test_strategy") is strat
        with pytest.raises(ValueError, match="already registered"):
            register_strategy(strat, overwrite=False)
    finally:
        STRATEGIES.pop("dummy_test_strategy", None)

    with pytest.raises(KeyError, match="Unknown strategy"):
        get_strategy("nonexistent_strategy_xyz")


@pytest.mark.unit
def test_validate_signals_frame_normalizes_and_rejects_bad_inputs() -> None:
    ts = pd.Timestamp("2024-01-02T21:00:00Z")
    valid = pd.DataFrame(
        {
            "symbol": ["aapl", "msft"],
            "ts": [ts, ts],
            "side": [1, -1],
            "strength": [0.75, 0.25],
        }
    )
    out = validate_signals_frame(valid)
    assert list(out["symbol"]) == ["AAPL", "MSFT"]
    assert list(out["side"]) == [1, -1]
    assert out["strength"].dtype == np.float64

    bad_side = valid.assign(side=[2, 0])
    with pytest.raises(ValueError, match="Invalid signal side"):
        validate_signals_frame(bad_side)

    bad_strength = valid.assign(strength=[np.nan, 0.5])
    with pytest.raises(ValueError, match="finite"):
        validate_signals_frame(bad_strength)

    dupes = pd.concat([valid.iloc[[0]], valid.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_signals_frame(dupes)


@pytest.mark.unit
def test_buy_and_hold_strategy_emits_valid_signals() -> None:
    dates = pd.date_range("2024-01-02", periods=3, freq="B", tz="UTC")
    idx = pd.MultiIndex.from_product([["AAPL", "SPY"], dates], names=["symbol", "ts"])
    bars = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}, index=idx)

    strat = BuyAndHoldStrategy()
    signals = strat.generate(bars, pd.DataFrame(index=idx))
    assert len(signals) == 3
    assert set(signals["symbol"]) == {"SPY"}
    assert (signals["side"] == 1).all()
    assert np.allclose(signals["strength"], 1.0)
