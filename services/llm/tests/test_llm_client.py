"""Unit tests for multi-provider cached & budgeted LLMClient."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from llm.client import (
    BudgetExceededError,
    InMemoryLLMCache,
    LLMClient,
    compute_cost_usd,
)
from llm.schemas import NewsEvent
from llm.settings import LLMSettings


def _make_mock_transport(
    handler_fn: Any,
) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def _dispatch(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler_fn(request)

    return httpx.Client(transport=httpx.MockTransport(_dispatch)), seen


@pytest.mark.unit
def test_cache_hit_returns_without_network_call() -> None:
    """Second call with same (document_hash, prompt_version, model) makes 0 HTTP calls."""
    payload = {
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "event_type": "earnings",
                        "sentiment": 0.65,
                        "is_new_information": True,
                        "companies": ["AAPL"],
                        "confidence": 0.9,
                    }
                ),
            }
        ],
        "usage": {"input_tokens": 200, "output_tokens": 80},
    }
    http_client, seen = _make_mock_transport(lambda _req: httpx.Response(200, json=payload))
    cache = InMemoryLLMCache()
    settings = LLMSettings(
        llm_provider="anthropic",
        llm_model="claude-3-5-sonnet-20241022",
        llm_api_key="test-key",
        llm_daily_budget_usd=5.0,
    )
    client = LLMClient(settings, cache=cache, http_client=http_client)

    r1 = client.complete(
        "Extract news",
        schema=NewsEvent,
        max_tokens=256,
        document_hash="doc-hash-123",
        prompt_version="v1",
    )
    r2 = client.complete(
        "Extract news",
        schema=NewsEvent,
        max_tokens=256,
        document_hash="doc-hash-123",
        prompt_version="v1",
    )

    assert len(seen) == 1
    assert r1.cache_hit is False
    assert r1.cost_usd > 0.0
    assert r1.input_tokens == 200
    assert r1.output_tokens == 80
    assert r2.cache_hit is True
    assert r2.cost_usd == 0.0
    assert r2.parsed == r1.parsed


@pytest.mark.unit
def test_budget_guard_blocks_over_limit_calls_and_records_alert() -> None:
    """Calls exceeding LLM_DAILY_BUDGET_USD are blocked before hitting network."""
    http_client, seen = _make_mock_transport(
        lambda _req: httpx.Response(500, json={"error": "should never be called"})
    )
    cache = InMemoryLLMCache()
    settings = LLMSettings(
        llm_provider="anthropic",
        llm_model="claude-3-5-sonnet-20241022",
        llm_api_key="test-key",
        llm_daily_budget_usd=0.001,  # tiny budget
    )
    client = LLMClient(settings, cache=cache, http_client=http_client)

    with pytest.raises(BudgetExceededError):
        client.complete(
            "A" * 4000,
            schema=NewsEvent,
            max_tokens=1024,
            document_hash="over-budget-doc",
            prompt_version="v1",
        )

    assert len(seen) == 0
    assert len(cache.alerts) == 1
    assert cache.alerts[0][0] == "error"
    assert "budget exceeded" in cache.alerts[0][1].lower()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "extra_settings", "expected_url_part", "mock_payload"),
    [
        (
            "openai",
            {"llm_model": "gpt-4o-mini", "llm_api_key": "sk-test"},
            "/chat/completions",
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "event_type": "macro",
                                    "sentiment": 0.1,
                                    "is_new_information": True,
                                    "companies": [],
                                    "confidence": 0.8,
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45},
            },
        ),
        (
            "azure_openai",
            {
                "llm_model": "gpt-4o-mini",
                "llm_api_key": "az-test",
                "llm_azure_endpoint": "https://example.openai.azure.com",
            },
            "/openai/deployments/gpt-4o-mini/chat/completions",
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "event_type": "product",
                                    "sentiment": 0.4,
                                    "is_new_information": True,
                                    "companies": ["MSFT"],
                                    "confidence": 0.85,
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            },
        ),
        (
            "ollama",
            {
                "llm_model": "qwen2.5:7b-instruct",
                "llm_api_key": "",
                "llm_small_model_endpoint": "http://ollama:11434",
            },
            "/api/chat",
            {
                "message": {
                    "content": json.dumps(
                        {
                            "event_type": "other",
                            "sentiment": 0.0,
                            "is_new_information": False,
                            "companies": [],
                            "confidence": 0.6,
                        }
                    )
                },
                "prompt_eval_count": 90,
                "eval_count": 30,
            },
        ),
    ],
)
def test_all_providers_dispatch_and_parse(
    provider: str,
    extra_settings: dict[str, Any],
    expected_url_part: str,
    mock_payload: dict[str, Any],
) -> None:
    """Verify openai, azure_openai, and ollama provider adapters and pricing."""
    http_client, seen = _make_mock_transport(lambda _req: httpx.Response(200, json=mock_payload))
    settings = LLMSettings(llm_provider=provider, llm_daily_budget_usd=5.0, **extra_settings)
    client = LLMClient(settings, cache=InMemoryLLMCache(), http_client=http_client)

    res = client.complete("Classify headline", schema=NewsEvent, max_tokens=256, document_hash="h1")

    assert len(seen) == 1
    assert expected_url_part in str(seen[0].url)
    assert res.parsed is not None
    assert "event_type" in res.parsed
    if provider == "ollama":
        assert res.cost_usd == 0.0
    else:
        assert res.cost_usd == compute_cost_usd(
            res.model, res.input_tokens, res.output_tokens, provider=provider
        )
