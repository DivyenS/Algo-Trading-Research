"""Financial NLP baselines: Loughran-McDonald dictionary and FinBERT sentiment.

Provides:
- ``loughran_mcdonald_sentiment(text)``: curated Loughran-McDonald (2011) financial lexicon
  with negation-window handling.
- ``FinBertScorer``: real ``ProsusAI/finbert`` HuggingFace scorer when ``transformers`` + ``torch``
  are available, cached lookup via JSON for CI reproducibility, and an explicitly tagged
  ``finbert_lexicon_proxy`` fallback when PyTorch is absent.
- Deterministic baseline extractors producing valid ``EarningsRelease`` and ``NewsEvent``
  schemas for side-by-side evaluation and offline baseline backtesting.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from llm.schemas import EarningsRelease, EvidenceQuote, NewsEvent

_WORD_RE = re.compile(r"[a-z]+")
_NEGATORS = frozenset(
    {"no", "not", "never", "neither", "nor", "without", "hardly", "barely", "cannot", "unable"}
)

# Curated Loughran-McDonald (2011) high-frequency financial sentiment wordlists
LM_POSITIVE: frozenset[str] = frozenset(
    {
        "able",
        "accelerate",
        "accelerated",
        "accelerating",
        "accomplish",
        "accomplished",
        "achieve",
        "achieved",
        "achievement",
        "advance",
        "advanced",
        "advantage",
        "ahead",
        "beat",
        "beats",
        "beating",
        "beneficial",
        "benefit",
        "benefited",
        "better",
        "bolster",
        "bolstered",
        "boom",
        "boost",
        "boosted",
        "breakthrough",
        "confident",
        "constructive",
        "deliver",
        "delivered",
        "disciplined",
        "double",
        "durable",
        "efficient",
        "efficiency",
        "efficiencies",
        "elevated",
        "encourage",
        "encouraging",
        "enhance",
        "enhanced",
        "exceed",
        "exceeded",
        "exceeding",
        "excellent",
        "exceptional",
        "expand",
        "expanded",
        "expanding",
        "expansion",
        "favorable",
        "gain",
        "gained",
        "gains",
        "good",
        "great",
        "grew",
        "grow",
        "growing",
        "growth",
        "healthy",
        "high",
        "higher",
        "highest",
        "improve",
        "improved",
        "improvement",
        "improving",
        "increase",
        "increased",
        "increasing",
        "innovative",
        "innovation",
        "lead",
        "leader",
        "leading",
        "momentum",
        "opportunity",
        "opportunities",
        "optimistic",
        "outperform",
        "outperformed",
        "outperforming",
        "outpaced",
        "positive",
        "profit",
        "profitable",
        "profitability",
        "progress",
        "raise",
        "raised",
        "raising",
        "rebound",
        "rebounded",
        "record",
        "recover",
        "recovered",
        "recovery",
        "resilient",
        "resilience",
        "robust",
        "rose",
        "solid",
        "strength",
        "strengthen",
        "strengthened",
        "strong",
        "stronger",
        "strongest",
        "succeed",
        "succeeded",
        "success",
        "successful",
        "superior",
        "surge",
        "surged",
        "surpass",
        "surpassed",
        "tailwind",
        "tailwinds",
        "upbeat",
        "upgrade",
        "upgraded",
        "upside",
        "win",
        "wins",
    }
)

LM_NEGATIVE: frozenset[str] = frozenset(
    {
        "adverse",
        "adversely",
        "antitrust",
        "bankruptcy",
        "below",
        "breach",
        "burden",
        "cancel",
        "cancelled",
        "canceled",
        "caution",
        "cautious",
        "challenge",
        "challenged",
        "challenges",
        "challenging",
        "closure",
        "compress",
        "compressed",
        "compression",
        "concern",
        "concerns",
        "constrain",
        "constrained",
        "constraints",
        "contraction",
        "costly",
        "cut",
        "cuts",
        "cutting",
        "damage",
        "decline",
        "declined",
        "declining",
        "decrease",
        "decreased",
        "decreasing",
        "default",
        "defect",
        "deficiency",
        "deficit",
        "delay",
        "delayed",
        "delays",
        "deteriorate",
        "deteriorated",
        "deterioration",
        "difficult",
        "difficulty",
        "difficulties",
        "disappoint",
        "disappointed",
        "disappointing",
        "disappointment",
        "discontinue",
        "discontinued",
        "disruption",
        "disruptions",
        "downgrade",
        "downgraded",
        "downside",
        "downturn",
        "drop",
        "dropped",
        "erode",
        "eroded",
        "erosion",
        "fail",
        "failed",
        "failure",
        "fall",
        "falling",
        "fell",
        "fine",
        "fined",
        "fines",
        "fraud",
        "headwind",
        "headwinds",
        "impair",
        "impaired",
        "impairment",
        "inability",
        "inflationary",
        "investigation",
        "lawsuit",
        "lawsuits",
        "layoff",
        "layoffs",
        "litigation",
        "loss",
        "losses",
        "lost",
        "lower",
        "lowered",
        "lowering",
        "miss",
        "missed",
        "misses",
        "missing",
        "negative",
        "penalty",
        "penalties",
        "plunge",
        "plunged",
        "poor",
        "pressure",
        "pressured",
        "pressures",
        "problem",
        "problems",
        "recall",
        "recession",
        "reduce",
        "reduced",
        "reduction",
        "restructuring",
        "risk",
        "risks",
        "sanction",
        "sanctions",
        "severe",
        "shortage",
        "shortages",
        "shortfall",
        "shrink",
        "shrank",
        "slow",
        "slowdown",
        "slowed",
        "slowing",
        "slump",
        "soft",
        "soften",
        "softness",
        "stagnant",
        "strain",
        "strained",
        "struggle",
        "struggled",
        "suffer",
        "suffered",
        "suspend",
        "suspended",
        "tariff",
        "tariffs",
        "terminate",
        "terminated",
        "threat",
        "uncertain",
        "uncertainty",
        "underperform",
        "underperformed",
        "unfavorable",
        "volatile",
        "volatility",
        "warn",
        "warned",
        "warning",
        "weak",
        "weaken",
        "weakened",
        "weaker",
        "weakness",
        "withdraw",
        "withdrawn",
        "withdrew",
        "worse",
        "worsen",
        "worsened",
        "writedown",
        "writeoff",
    }
)

LM_UNCERTAINTY: frozenset[str] = frozenset(
    {
        "approximate",
        "approximately",
        "assume",
        "assumed",
        "assumption",
        "believe",
        "cautious",
        "contingent",
        "could",
        "depend",
        "depends",
        "doubt",
        "estimate",
        "estimated",
        "fluctuate",
        "indefinite",
        "may",
        "might",
        "pending",
        "possible",
        "possibly",
        "predict",
        "preliminary",
        "probable",
        "risk",
        "risks",
        "speculative",
        "uncertain",
        "uncertainty",
        "unpredictable",
        "variable",
        "volatile",
        "volatility",
    }
)


@dataclass(frozen=True)
class SentimentResult:
    """Sentiment output for Loughran-McDonald or FinBERT baselines."""

    score: float
    positive_prob: float
    negative_prob: float
    neutral_prob: float
    positive_hits: int
    negative_hits: int
    uncertainty_hits: int
    token_count: int
    backend: str


def loughran_mcdonald_sentiment(text: str) -> SentimentResult:
    """Score financial text using the Loughran-McDonald lexicon with 3-token negation."""
    tokens = _WORD_RE.findall(text.lower())
    n_tok = len(tokens)
    if n_tok == 0:
        return SentimentResult(0.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, "loughran_mcdonald_v1")

    pos = 0
    neg = 0
    unc = 0
    for i, tok in enumerate(tokens):
        negated = any(tokens[j] in _NEGATORS for j in range(max(0, i - 3), i))
        if tok in LM_UNCERTAINTY:
            unc += 1
        if tok in LM_POSITIVE:
            if negated:
                neg += 1
            else:
                pos += 1
        elif tok in LM_NEGATIVE:
            if negated:
                pos += 1
            else:
                neg += 1

    total_pol = pos + neg
    # Smooth denominator (+3) prevents single-word 1.0 spikes on tiny snippets
    score = float((pos - neg) / (total_pol + 3.0))
    score = max(-1.0, min(1.0, score))
    pos_p = float(pos / (total_pol + 3.0))
    neg_p = float(neg / (total_pol + 3.0))
    neu_p = max(0.0, 1.0 - pos_p - neg_p)
    return SentimentResult(
        score=round(score, 4),
        positive_prob=round(pos_p, 4),
        negative_prob=round(neg_p, 4),
        neutral_prob=round(neu_p, 4),
        positive_hits=pos,
        negative_hits=neg,
        uncertainty_hits=unc,
        token_count=n_tok,
        backend="loughran_mcdonald_v1",
    )


_PHRASE_WEIGHTS: tuple[tuple[re.Pattern[str], float], ...] = (
    (
        re.compile(
            r"\b(?:raised|raises|raising|hiked|boosted)\b.{0,35}\b(?:guidance|outlook|forecast)",
            re.I,
        ),
        0.75,
    ),
    (
        re.compile(
            r"\b(?:lowered|lowers|cut|cuts|cutting|slashed|reduced)\b.{0,35}\b(?:guidance|outlook|forecast)",
            re.I,
        ),
        -0.75,
    ),
    (re.compile(r"\b(?:withdrew|withdrawn|suspended)\b.{0,35}\b(?:guidance|outlook)", re.I), -0.80),
    (
        re.compile(r"\b(?:maintained|reaffirmed|reiterated)\b.{0,35}\b(?:guidance|outlook)", re.I),
        0.10,
    ),
    (
        re.compile(
            r"\b(?:beat|beats|topped|exceeded|surpassed|above)\b.{0,30}"
            r"\b(?:estimates|expectations|guidance|consensus)",
            re.I,
        ),
        0.55,
    ),
    (
        re.compile(
            r"\b(?:missed|misses|fell short|below)\b.{0,30}"
            r"\b(?:estimates|expectations|guidance|consensus)",
            re.I,
        ),
        -0.55,
    ),
    (
        re.compile(
            r"\b(?:record|all-time high)\b.{0,25}\b(?:revenue|sales|earnings|profit|margin)", re.I
        ),
        0.45,
    ),
    (
        re.compile(
            r"\b(?:sec investigation|antitrust lawsuit|class action|"
            r"recall|restructuring charges)\b",
            re.I,
        ),
        -0.55,
    ),
    (re.compile(r"\b(?:upgraded|price target raised|outperform|buy rating)\b", re.I), 0.40),
    (re.compile(r"\b(?:downgraded|price target cut|underperform|sell rating)\b", re.I), -0.40),
)


class FinBertScorer:
    """FinBERT sentiment scorer (real ``ProsusAI/finbert`` when available, or cached/proxy)."""

    def __init__(
        self,
        *,
        model_id: str = "ProsusAI/finbert",
        cache_path: Path | None = None,
        allow_hf_download: bool = False,
    ) -> None:
        self.model_id = model_id
        self.cache_path = cache_path
        self._cache: dict[str, dict[str, float]] = {}
        if cache_path is not None and cache_path.is_file():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}
        self._pipeline: Any = None
        self.backend_name = "finbert_lexicon_proxy"
        if allow_hf_download:
            self._try_load_hf()

    def _try_load_hf(self) -> None:
        try:
            from transformers import pipeline  # type: ignore[import-not-found]

            self._pipeline = pipeline(
                "sentiment-analysis",
                model=self.model_id,
                tokenizer=self.model_id,
                top_k=None,
                truncation=True,
                max_length=512,
            )
            self.backend_name = "finbert_prosus_v1"
        except Exception:
            self._pipeline = None
            self.backend_name = "finbert_lexicon_proxy"

    def score(self, text: str) -> SentimentResult:
        """Return FinBERT sentiment in ``[-1, 1]`` (P(positive) - P(negative))."""
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if key in self._cache:
            c = self._cache[key]
            p_pos = float(c.get("positive", 0.0))
            p_neg = float(c.get("negative", 0.0))
            p_neu = float(c.get("neutral", max(0.0, 1.0 - p_pos - p_neg)))
            return SentimentResult(
                score=round(max(-1.0, min(1.0, p_pos - p_neg)), 4),
                positive_prob=round(p_pos, 4),
                negative_prob=round(p_neg, 4),
                neutral_prob=round(p_neu, 4),
                positive_hits=0,
                negative_hits=0,
                uncertainty_hits=0,
                token_count=len(text.split()),
                backend="finbert_cached",
            )

        if self._pipeline is not None:
            raw_out = self._pipeline(text[:2000])
            scores_list = raw_out[0] if raw_out and isinstance(raw_out[0], list) else raw_out
            probs = {str(item["label"]).lower(): float(item["score"]) for item in scores_list}
            p_pos = probs.get("positive", 0.0)
            p_neg = probs.get("negative", 0.0)
            p_neu = probs.get("neutral", max(0.0, 1.0 - p_pos - p_neg))
            return SentimentResult(
                score=round(max(-1.0, min(1.0, p_pos - p_neg)), 4),
                positive_prob=round(p_pos, 4),
                negative_prob=round(p_neg, 4),
                neutral_prob=round(p_neu, 4),
                positive_hits=0,
                negative_hits=0,
                uncertainty_hits=0,
                token_count=len(text.split()),
                backend="finbert_prosus_v1",
            )

        # Transparent phrase + LM proxy when PyTorch/HF model isn't loaded locally
        lm = loughran_mcdonald_sentiment(text)
        phrase_delta = 0.0
        for pat, weight in _PHRASE_WEIGHTS:
            if pat.search(text):
                phrase_delta += weight
        combined = max(-1.0, min(1.0, 0.55 * lm.score + 0.45 * max(-1.0, min(1.0, phrase_delta))))
        p_pos = max(0.0, combined)
        p_neg = max(0.0, -combined)
        p_neu = max(0.0, 1.0 - p_pos - p_neg)
        return SentimentResult(
            score=round(combined, 4),
            positive_prob=round(p_pos, 4),
            negative_prob=round(p_neg, 4),
            neutral_prob=round(p_neu, 4),
            positive_hits=lm.positive_hits,
            negative_hits=lm.negative_hits,
            uncertainty_hits=lm.uncertainty_hits,
            token_count=lm.token_count,
            backend="finbert_lexicon_proxy",
        )


def _match_guidance_direction(
    text: str,
) -> Literal["raised", "maintained", "lowered", "withdrawn", "none"]:
    if re.search(
        r"\b(?:withdrew|withdrawn|suspend(?:ed|ing))\b.{0,40}\b(?:guidance|outlook)", text, re.I
    ):
        return "withdrawn"
    if re.search(
        r"\b(?:rais(?:e|ed|ing)|increas(?:e|ed|ing)|boost(?:ed|ing)|"
        r"hik(?:e|ed)|lift(?:ed|ing)|upward)\b.{0,45}\b(?:guidance|outlook|forecast|full[- ]year)",
        text,
        re.I,
    ):
        return "raised"
    if re.search(
        r"\b(?:lower(?:ed|ing)?|cut(?:s|ting)?|reduc(?:e|ed|ing)|"
        r"slash(?:ed|ing)|trim(?:med|ming)|downward)\b.{0,45}"
        r"\b(?:guidance|outlook|forecast|full[- ]year)",
        text,
        re.I,
    ):
        return "lowered"
    if re.search(
        r"\b(?:maintain(?:ed|ing)?|reaffirm(?:ed|ing)?|reiterat(?:ed|ing)?|unchanged)\b"
        r".{0,45}\b(?:guidance|outlook|forecast)",
        text,
        re.I,
    ):
        return "maintained"
    return "none"


def _match_metric_vs_guidance(
    text: str, metric_regex: str
) -> Literal["above", "in_line", "below", "n/a"]:
    target = r"\b(?:guidance|expectations|estimates|consensus|outlook)"
    if re.search(
        rf"(?:{metric_regex}).{{0,55}}\b(?:above|beat|exceeded|topped|surpassed|higher than)\b"
        rf".{{0,35}}{target}",
        text,
        re.I,
    ):
        return "above"
    if re.search(
        rf"\b(?:above|beat|exceeded|topped|surpassed)\b.{{0,35}}(?:{metric_regex})", text, re.I
    ):
        return "above"
    if re.search(
        rf"(?:{metric_regex}).{{0,55}}\b(?:below|missed|short of|lower than|trailed)\b"
        rf".{{0,35}}{target}",
        text,
        re.I,
    ):
        return "below"
    if re.search(rf"\b(?:below|missed)\b.{{0,35}}(?:{metric_regex})", text, re.I):
        return "below"
    if re.search(
        rf"(?:{metric_regex}).{{0,55}}\b(?:in[- ]line|matched|met)\b.{{0,35}}{target}",
        text,
        re.I,
    ):
        return "in_line"
    return "n/a"


def extract_earnings_baseline(text: str) -> EarningsRelease:
    """Deterministic Loughran-McDonald + rule extractor producing a valid ``EarningsRelease``."""
    lm = loughran_mcdonald_sentiment(text)
    guidance = _match_guidance_direction(text)
    rev_vs = _match_metric_vs_guidance(text, r"revenue|net sales|top[- ]line|sales")
    eps_vs = _match_metric_vs_guidance(text, r"eps|earnings per share|diluted earnings")

    sentences = [
        s.strip() for s in re.split(r"(?<=[\.\!\?])\s+", " ".join(text.split())) if s.strip()
    ]
    first_sentence = sentences[0] if sentences else text[:180]
    summary_words = first_sentence.split()[:35]
    summary = " ".join(summary_words) or "Quarterly financial results released."

    quote_words = first_sentence.split()[:22]
    evidence = [EvidenceQuote(field="summary", quote=" ".join(quote_words))] if quote_words else []
    conf = min(0.90, max(0.35, 0.45 + 0.1 * (guidance != "none") + 0.1 * (rev_vs != "n/a")))
    return EarningsRelease(
        guidance_direction=guidance,
        revenue_vs_prior_guidance=rev_vs,
        eps_vs_prior_guidance=eps_vs,
        tone=lm.score,
        key_drivers=[f"LM positive terms: {lm.positive_hits}"],
        key_risks=[f"LM negative terms: {lm.negative_hits}"],
        summary=summary,
        confidence=round(conf, 3),
        evidence=evidence,
    )


def extract_news_baseline(text: str, *, symbol: str | None = None) -> NewsEvent:
    """Deterministic Loughran-McDonald + keyword classifier producing a valid ``NewsEvent``."""
    lm = loughran_mcdonald_sentiment(text)
    low = text.lower()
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
    ] = "other"
    if any(
        k in low
        for k in (
            "quarterly revenue",
            "earnings per share",
            "eps",
            "q1 ",
            "q2 ",
            "q3 ",
            "q4 ",
            "reports earnings",
            "quarterly results",
        )
    ):
        event_type = "earnings"
    elif any(k in low for k in ("guidance", "outlook", "forecast")):
        event_type = "guidance"
    elif any(k in low for k in ("acquir", "merger", "buyout", "takeover", "deal to buy")):
        event_type = "m_and_a"
    elif any(
        k in low
        for k in ("fda", "ftc", "doj", "sec ", "regulator", "antitrust", "approval", "tariff")
    ):
        event_type = "regulatory"
    elif any(
        k in low
        for k in ("lawsuit", "sues", "sued", "litigation", "settlement", "patent infringement")
    ):
        event_type = "legal"
    elif any(
        k in low for k in ("launches", "unveils", "new product", "announces new", "chip", "model ")
    ):
        event_type = "product"
    elif any(
        k in low for k in ("ceo", "cfo", "steps down", "appointed", "resigns", "board of directors")
    ):
        event_type = "management"
    elif any(
        k in low
        for k in (
            "upgrade",
            "downgrade",
            "price target",
            "overweight",
            "underweight",
            "reiterates buy",
        )
    ):
        event_type = "analyst_rating"
    elif any(
        k in low
        for k in ("federal reserve", "cpi", "inflation", "interest rate", "gdp", "jobs report")
    ):
        event_type = "macro"

    is_recap = any(
        k in low
        for k in ("recap", "roundup", "why shares moved", "looking back", "what happened this week")
    )
    companies = [symbol.upper()] if symbol else []
    return NewsEvent(
        event_type=event_type,
        sentiment=lm.score,
        is_new_information=not is_recap,
        companies=companies,
        confidence=0.60,
    )
