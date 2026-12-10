"""Look-ahead tests for point-in-time news features."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from llm.news_features import compute_news_features_point_in_time


@pytest.mark.unit
def test_news_features_strictly_exclude_future_documents() -> None:
    """mutating/adding documents with available_at > ts changes NOTHING at ts."""
    ts_query = datetime(2024, 5, 10, 20, 0, tzinfo=UTC)

    past_docs = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "doc_type": "8-K",
                "available_at": datetime(2024, 5, 2, 20, 31, tzinfo=UTC),
                "sentiment": 0.65,
                "tone": 0.65,
                "event_type": "earnings",
                "is_new_information": True,
            },
            {
                "symbol": "AAPL",
                "doc_type": "news",
                "available_at": datetime(2024, 5, 9, 14, 0, tzinfo=UTC),
                "sentiment": 0.40,
                "tone": 0.40,
                "event_type": "product",
                "is_new_information": True,
            },
            {
                "symbol": "AAPL",
                "doc_type": "news",
                "available_at": datetime(2024, 5, 10, 10, 0, tzinfo=UTC),
                "sentiment": -0.20,
                "tone": -0.20,
                "event_type": "analyst_rating",
                "is_new_information": False,
            },
        ]
    )

    future_docs = pd.DataFrame(
        [
            # 1 second after ts_query -> must be IGNORED
            {
                "symbol": "AAPL",
                "doc_type": "news",
                "available_at": datetime(2024, 5, 10, 20, 0, 1, tzinfo=UTC),
                "sentiment": -1.0,
                "tone": -1.0,
                "event_type": "legal",
                "is_new_information": True,
            },
            {
                "symbol": "AAPL",
                "doc_type": "8-K",
                "available_at": datetime(2024, 5, 11, 20, 0, tzinfo=UTC),
                "sentiment": -0.95,
                "tone": -0.95,
                "event_type": "earnings",
                "is_new_information": True,
            },
        ]
    )

    f_past = compute_news_features_point_in_time(past_docs, symbol="AAPL", ts=ts_query)
    f_with_future = compute_news_features_point_in_time(
        pd.concat([past_docs, future_docs], ignore_index=True),
        symbol="AAPL",
        ts=ts_query,
    )

    assert f_past == f_with_future
    assert f_past.news_count_3d == 2
    assert f_past.news_count_20d == 2
    assert f_past.mean_sentiment_3d == pytest.approx(0.10, abs=1e-6)
    assert f_past.latest_event_type == "analyst_rating"
    assert f_past.is_new_information_ratio == pytest.approx(0.5, abs=1e-6)
    assert f_past.days_since_last_earnings == pytest.approx(7.9785, abs=0.01)
    assert f_past.latest_earnings_tone == pytest.approx(0.65, abs=1e-6)
