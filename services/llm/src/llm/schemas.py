"""Pydantic extraction and explanation schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _word_count(text: str) -> int:
    return len(text.split())


class EvidenceQuote(BaseModel):
    """Supporting verbatim quote for an extracted field (<= 25 words)."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(..., min_length=1, max_length=64)
    quote: str = Field(..., min_length=1)

    @field_validator("quote")
    @classmethod
    def _validate_quote_words(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("evidence quote must be non-empty")
        if _word_count(cleaned) > 25:
            raise ValueError(
                f"evidence quote must be <= 25 words (got {_word_count(cleaned)} words)"
            )
        return cleaned


class EarningsRelease(BaseModel):
    """Structured extraction schema for SEC 8-K Item 2.02 / EX-99.1 earnings releases."""

    model_config = ConfigDict(extra="forbid")

    guidance_direction: Literal["raised", "maintained", "lowered", "withdrawn", "none"]
    revenue_vs_prior_guidance: Literal["above", "in_line", "below", "n/a"]
    eps_vs_prior_guidance: Literal["above", "in_line", "below", "n/a"]
    tone: float = Field(..., ge=-1.0, le=1.0)
    key_drivers: list[str] = Field(default_factory=list, max_length=5)
    key_risks: list[str] = Field(default_factory=list, max_length=5)
    summary: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: list[EvidenceQuote] = Field(default_factory=list)

    @field_validator("summary")
    @classmethod
    def _validate_summary_words(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("summary must be non-empty")
        if _word_count(cleaned) > 40:
            raise ValueError(f"summary must be <= 40 words (got {_word_count(cleaned)} words)")
        return cleaned

    @field_validator("key_drivers", "key_risks")
    @classmethod
    def _validate_short_lists(cls, items: list[str]) -> list[str]:
        cleaned = [" ".join(item.split()) for item in items if item.strip()]
        if len(cleaned) > 5:
            raise ValueError(f"must contain at most 5 items (got {len(cleaned)})")
        return cleaned


class NewsEvent(BaseModel):
    """Structured extraction schema for financial news articles and headlines."""

    model_config = ConfigDict(extra="forbid")

    event_type: Literal[
        "earnings",
        "guidance",
        "m_and_a",
        "regulatory",
        "legal",
        "product",
        "management",
        "analyst_rating",
        "macro",
        "other",
    ]
    sentiment: float = Field(..., ge=-1.0, le=1.0)
    is_new_information: bool
    companies: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("companies")
    @classmethod
    def _normalize_companies(cls, items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            cleaned = item.strip()
            if cleaned and cleaned.upper() not in seen:
                seen.add(cleaned.upper())
                out.append(cleaned)
        return out


class RiskFactorChangeSummary(BaseModel):
    """Structured 'what changed in risk factors' summary for 10-K lazy_prices."""

    model_config = ConfigDict(extra="forbid")

    material_change: bool
    change_score: float = Field(..., ge=0.0, le=1.0)
    added_risks: list[str] = Field(default_factory=list, max_length=5)
    removed_risks: list[str] = Field(default_factory=list, max_length=5)
    summary: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("summary")
    @classmethod
    def _validate_summary_words(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("summary must be non-empty")
        if _word_count(cleaned) > 60:
            raise ValueError(f"summary must be <= 60 words (got {_word_count(cleaned)} words)")
        return cleaned


class CitedExplanation(BaseModel):
    """Cited plain-English explanation for a trade recommendation decision."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    citations_used: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)


SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "EarningsRelease": EarningsRelease,
    "NewsEvent": NewsEvent,
    "RiskFactorChangeSummary": RiskFactorChangeSummary,
    "CitedExplanation": CitedExplanation,
}
