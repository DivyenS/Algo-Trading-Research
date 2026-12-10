"""Look-ahead bias anonymiser and LLM training-cutoff auditor.

Replaces company names, tickers, CIK-linked identifiers, company-specific products/brands,
people's names (NER patterns), and dates/quarters/years with opaque placeholders
(``[COMPANY]``, ``[TICKER]``, ``[PRODUCT_1]``, ``[PERSON_1]``, ``[DATE]``, ``[ID]``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from common.config import load_yaml_config
from llm.client import load_llm_yaml

_MONTHS = (
    r"January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?"
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_ACCESSION_RE = re.compile(r"\b\d{10}-\d{2}-\d{6}\b")
_CIK_RE = re.compile(r"\bCIK[:\s#]*0*\d{4,10}\b", re.IGNORECASE)

_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"\b(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*\d{{4}})?\b", re.IGNORECASE),
    re.compile(rf"\b\d{{1,2}}\s+(?:{_MONTHS})\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(r"\b(?:Q[1-4]|FY)\s*'?(?:19|20)\d{2}\b", re.IGNORECASE),
    re.compile(r"\b(?:FY|fiscal\s+year|fiscal)\s+(?:19|20)\d{2}\b", re.IGNORECASE),
    re.compile(r"\b(?:199\d|20[0-3]\d)\b"),
)

# Rule-based person NER patterns targeting financial filings & news attributions
_HONORIFIC_PERSON_RE = re.compile(
    r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.)\s+([A-Z][a-z]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z]+)?)\b"
)
_TITLE_BEFORE_PERSON_RE = re.compile(
    r"\b(?:CEO|CFO|COO|CTO|CIO|Chairman|President|Chief\s+Executive\s+Officer|"
    r"Chief\s+Financial\s+Officer|Chief\s+Operating\s+Officer|Analyst|Founder)\s+"
    r"([A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+)\b"
)
_PERSON_BEFORE_TITLE_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+),?\s+"
    r"(?:CEO|CFO|COO|CTO|Chairman|President|Chief\s+Executive\s+Officer|"
    r"Chief\s+Financial\s+Officer|said|stated|commented|noted|added)\b"
)
_SAID_PERSON_RE = re.compile(
    r"\b(?:said|stated|commented|noted|according\s+to)\s+"
    r"([A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+)\b"
)

_NON_PERSON_STOP = frozenset(
    {
        "United States",
        "New York",
        "North America",
        "Wall Street",
        "Gross Margin",
        "Operating Income",
        "Net Sales",
        "Cloud Services",
        "Data Center",
        "Share Repurchase",
        "Fiscal Quarter",
        "Second Quarter",
        "Third Quarter",
        "Fourth Quarter",
        "First Quarter",
        "Cash Flow",
        "Supply Chain",
        "Market Share",
    }
)


@dataclass(frozen=True)
class AnonymisationResult:
    """Anonymised text plus audit mapping of entity replacements."""

    text: str
    replacements: dict[str, str] = field(default_factory=dict)
    num_company_replacements: int = 0
    num_product_replacements: int = 0
    num_person_replacements: int = 0
    num_date_replacements: int = 0


def load_entity_registry() -> dict[str, dict[str, list[str]]]:
    """Load ``config/entities.yaml`` company names & product/brand lists."""
    cfg = load_yaml_config("entities.yaml")
    raw = cfg.get("companies") or {}
    out: dict[str, dict[str, list[str]]] = {}
    for sym, entry in raw.items():
        out[str(sym).strip().upper()] = {
            "names": [str(x) for x in (entry.get("names") or []) if str(x).strip()],
            "products": [str(x) for x in (entry.get("products") or []) if str(x).strip()],
        }
    return out


class LookaheadAnonymiser:
    """Anonymise filings and news to measure LLM parametric-memory look-ahead bias."""

    def __init__(self, entity_registry: dict[str, dict[str, list[str]]] | None = None) -> None:
        self.registry = entity_registry if entity_registry is not None else load_entity_registry()

    def anonymise(
        self,
        text: str,
        *,
        symbol: str | None = None,
        extra_company_names: Sequence[str] = (),
        extra_products: Sequence[str] = (),
        cik: str | None = None,
    ) -> AnonymisationResult:
        """Replace identifying entities, products, people, and dates with neutral placeholders."""
        out = text
        replacements: dict[str, str] = {}
        n_comp = 0
        n_prod = 0
        n_person = 0
        n_date = 0

        # URLs, accession numbers, and CIK identifiers
        out = _URL_RE.sub("[URL]", out)
        out = _ACCESSION_RE.sub("[ID]", out)
        out = _CIK_RE.sub("[ID]", out)
        if cik:
            cik_clean = cik.strip()
            cik_stripped = cik_clean.lstrip("0")
            for variant in {cik_clean, cik_stripped}:
                if len(variant) >= 4:
                    out = re.sub(rf"\b{re.escape(variant)}\b", "[ID]", out)

        # Target company names, tickers, and products (+ cross-universe products/names)
        target_sym = symbol.strip().upper() if symbol else None
        company_names: list[str] = list(extra_company_names)
        products: list[str] = list(extra_products)
        tickers: list[str] = []

        if target_sym:
            tickers.append(target_sym)
            entry = self.registry.get(target_sym, {})
            company_names.extend(entry.get("names", []))
            products.extend(entry.get("products", []))

        # Longest strings first so "Apple Inc." is replaced before "Apple"
        for name in sorted({n.strip() for n in company_names if n.strip()}, key=len, reverse=True):
            pat = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
            out, cnt = pat.subn("[COMPANY]", out)
            if cnt > 0:
                n_comp += cnt
                replacements[name] = "[COMPANY]"

        # Replace explicit tickers (require uppercase or $TICKER to avoid normal words like 'A'/'T')
        for tk in sorted(set(tickers), key=len, reverse=True):
            pat = (
                re.compile(
                    rf"(?:\${re.escape(tk)}\b|\({re.escape(tk)}\)|\bNASDAQ:\s*{re.escape(tk)}\b|\bNYSE:\s*{re.escape(tk)}\b)"
                )
                if len(tk) <= 2
                else re.compile(rf"(?:\$|\b){re.escape(tk)}\b")
            )
            out, cnt = pat.subn("[TICKER]", out)
            if cnt > 0:
                n_comp += cnt
                replacements[tk] = "[TICKER]"

        # Replace company products/brands with numbered placeholders [PRODUCT_1], [PRODUCT_2], ...
        prod_idx = 0
        for prod in sorted({p.strip() for p in products if p.strip()}, key=len, reverse=True):
            pat = re.compile(rf"(?<!\w){re.escape(prod)}(?!\w)", re.IGNORECASE)
            if pat.search(out):
                prod_idx += 1
                tag = f"[PRODUCT_{prod_idx}]"
                out, cnt = pat.subn(tag, out)
                n_prod += cnt
                replacements[prod] = tag

        # Also scrub other known universe company names (e.g. peers mentioned in text)
        peer_idx = 0
        for peer_sym, peer_entry in self.registry.items():
            if peer_sym == target_sym:
                continue
            for pname in sorted(peer_entry.get("names", []), key=len, reverse=True):
                if len(pname) < 4:
                    continue
                pat = re.compile(rf"(?<!\w){re.escape(pname)}(?!\w)", re.IGNORECASE)
                if pat.search(out):
                    peer_idx += 1
                    tag = f"[PEER_{peer_idx}]"
                    out, cnt = pat.subn(tag, out)
                    n_comp += cnt
                    replacements[pname] = tag

        # People's names (deterministic NER patterns)
        found_people: list[str] = []
        for pat in (
            _HONORIFIC_PERSON_RE,
            _TITLE_BEFORE_PERSON_RE,
            _PERSON_BEFORE_TITLE_RE,
            _SAID_PERSON_RE,
        ):
            for match in pat.finditer(out):
                cand = match.group(1).strip()
                if (
                    cand
                    and cand not in _NON_PERSON_STOP
                    and not cand.startswith("[")
                    and cand not in found_people
                ):
                    found_people.append(cand)

        for idx, person in enumerate(sorted(found_people, key=len, reverse=True), start=1):
            tag = f"[PERSON_{idx}]"
            out, cnt = re.subn(rf"\b{re.escape(person)}\b", tag, out)
            if cnt > 0:
                n_person += cnt
                replacements[person] = tag

        # Dates, quarters, and calendar years -> [DATE]
        for dpat in _DATE_PATTERNS:
            out, cnt = dpat.subn("[DATE]", out)
            n_date += cnt

        return AnonymisationResult(
            text=out,
            replacements=replacements,
            num_company_replacements=n_comp,
            num_product_replacements=n_prod,
            num_person_replacements=n_person,
            num_date_replacements=n_date,
        )


def get_llm_training_cutoff(model: str) -> date:
    """Return configured ``LLM_TRAINING_CUTOFF`` date for ``model`` from ``config/llm.yaml``."""
    cutoffs = load_llm_yaml().get("training_cutoffs") or {}
    raw = cutoffs.get(model) or cutoffs.get("_default") or "2024-04-30"
    return date.fromisoformat(str(raw)[:10])


def split_by_training_cutoff(
    frame: pd.DataFrame,
    *,
    date_col: str,
    model: str,
) -> tuple[pd.DataFrame, pd.DataFrame, date]:
    """Partition records into pre-cutoff vs post-cutoff DataFrames."""
    cutoff = get_llm_training_cutoff(model)
    if frame.empty:
        return frame.copy(), frame.copy(), cutoff
    ts = pd.to_datetime(frame[date_col], utc=True)
    cutoff_ts = pd.Timestamp(cutoff, tz="UTC")
    pre = frame.loc[ts < cutoff_ts].copy()
    post = frame.loc[ts >= cutoff_ts].copy()
    return pre, post, cutoff


def compute_named_vs_anonymised_gap(
    named_scores: pd.Series[float],
    anon_scores: pd.Series[float],
) -> dict[str, Any]:
    """Summarize numerical agreement and shift between named and anonymised predictions."""
    aligned = pd.concat([named_scores.rename("named"), anon_scores.rename("anon")], axis=1).dropna()
    if aligned.empty:
        return {"n": 0, "mean_abs_diff": 0.0, "mean_signed_diff": 0.0, "pearson_r": 0.0}
    diff = aligned["named"] - aligned["anon"]
    corr = float(aligned["named"].corr(aligned["anon"])) if len(aligned) >= 2 else 1.0
    if pd.isna(corr):
        corr = 0.0
    return {
        "n": len(aligned),
        "mean_abs_diff": round(float(diff.abs().mean()), 4),
        "mean_signed_diff": round(float(diff.mean()), 4),
        "pearson_r": round(corr, 4),
    }
