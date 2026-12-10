"""Unit tests for repository helpers (validation, batch deduplication, chunking)."""

from datetime import UTC, datetime

import pytest

from common.repositories import (
    BarRecord,
    _chunked,
    _deduplicate,
    _norm_symbol,
    upsert_bars,
)


@pytest.mark.unit
def test_norm_symbol_uppercases_and_rejects_blank() -> None:
    """Symbols are stripped and uppercased; blank strings raise ValueError."""
    assert _norm_symbol(" aapl ") == "AAPL"
    with pytest.raises(ValueError, match="non-empty"):
        _norm_symbol("   ")


@pytest.mark.unit
def test_deduplicate_keeps_last_occurrence() -> None:
    """Duplicate keys within one batch keep the final value to prevent Postgres conflicts."""
    ts = datetime(2024, 6, 10, 20, 0, tzinfo=UTC)
    r1 = BarRecord(symbol="aapl", ts=ts, open=100, high=101, low=99, close=100, volume=10)
    r2 = BarRecord(symbol="AAPL", ts=ts, open=100, high=102, low=99, close=101.5, volume=20)
    deduped = _deduplicate([r1, r2], lambda r: (_norm_symbol(r.symbol), r.ts))
    assert len(deduped) == 1
    assert deduped[0].close == 101.5


@pytest.mark.unit
def test_chunked_splits_and_validates() -> None:
    """Chunk helper divides lists cleanly and rejects non-positive sizes."""
    assert _chunked([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    with pytest.raises(ValueError, match="positive"):
        _chunked([1, 2], 0)


@pytest.mark.unit
def test_upsert_bars_rejects_invalid_timeframe_and_empty_noop() -> None:
    """upsert_bars rejects bad timeframes and treats empty inputs as a no-op."""
    assert upsert_bars(None, [], timeframe="1Day") == 0  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        upsert_bars(None, [], timeframe="5Min")  # type: ignore[arg-type]
