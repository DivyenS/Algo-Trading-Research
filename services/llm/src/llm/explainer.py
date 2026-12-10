"""Cited decision explanation engine reading via the ``readonly`` DB role.

Reads ``decision_log``, linked ``documents`` / ``llm_extractions``, primary ``signals``,
``meta_scores`` (plus optional SHAP contributions), and ``regimes`` state. Produces a
plain-English explanation where EVERY factual claim cites an existing source tag
(``[doc:<id>]``, ``[signal:<id>]``, ``[shap]``, ``[regime]``, ``[risk]``) and explicitly
notes any missing evidence.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import quote_plus

from pydantic import BaseModel
from sqlalchemy import Engine, create_engine, select

from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import DecisionLog, Document, LLMExtraction, MetaScore, Regime, Signal
from common.time_utils import ensure_utc
from llm.client import LLMClient
from llm.extractor import DocumentExtractor
from llm.schemas import CitedExplanation
from llm.settings import LLMSettings

logger = get_logger("llm.explainer")

_CITATION_RE = re.compile(r"\[(?:doc:\d+|signal:\d+|shap|regime|risk)\]")


class DecisionExplanationResponse(BaseModel):
    """API response for ``GET /explain/{decision_id}``."""

    decision_id: int
    symbol: str
    action: str
    ts: datetime
    summary: str
    explanation: str
    citations_used: list[str]
    allowed_citations: list[str]
    missing_evidence: list[str]
    model_used: str


@dataclass(frozen=True)
class DecisionEvidenceBundle:
    """All verified database evidence assembled for a single ``decision_log`` row."""

    decision_id: int
    symbol: str
    action: str
    ts: datetime
    strategy_inputs: dict[str, Any]
    meta_prob: float | None
    regime: dict[str, Any] | None
    risk_checks: dict[str, Any]
    signals: list[dict[str, Any]] = field(default_factory=list)
    documents: list[dict[str, Any]] = field(default_factory=list)
    shap_values: dict[str, float] = field(default_factory=dict)
    allowed_citations: set[str] = field(default_factory=set)
    missing_evidence: list[str] = field(default_factory=list)


def create_readonly_db_engine(settings: LLMSettings) -> Engine:
    """Create a SQLAlchemy engine authenticated as the ``readonly`` Postgres role."""
    password = settings.db_readonly_password or "change-me-readonly"
    url = (
        f"postgresql+psycopg://readonly:{quote_plus(password)}"
        f"@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
    )
    return create_engine(url, pool_pre_ping=True, future=True)


def extract_citations(text: str) -> list[str]:
    """Return unique citation tags appearing in ``text`` preserving first-seen order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for tag in _CITATION_RE.findall(text):
        if tag not in seen:
            seen.add(tag)
            ordered.append(tag)
    return ordered


def sanitize_and_verify_citations(
    text: str,
    allowed_citations: set[str],
) -> tuple[str, list[str], list[str]]:
    """Strip tags outside ``allowed_citations`` and return ``(clean, valid, stripped)``."""
    stripped: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        tag = match.group(0)
        if tag in allowed_citations:
            return tag
        stripped.append(tag)
        return ""

    cleaned = re.sub(r"\s{2,}", " ", _CITATION_RE.sub(_replace, text)).strip()
    valid = [t for t in extract_citations(cleaned) if t in allowed_citations]
    return cleaned, valid, stripped


def load_decision_evidence(engine: Engine, decision_id: int) -> DecisionEvidenceBundle:
    """Read ``decision_log`` and linked records read-only to construct evidence."""
    sf = create_session_factory(engine)
    with session_scope(sf) as session:
        dec = session.get(DecisionLog, decision_id)
        if dec is None:
            raise LookupError(f"Decision id={decision_id} not found in decision_log.")

        sym = str(dec.symbol).strip().upper()
        dec_ts = ensure_utc(dec.ts)
        strategy_inputs = dict(dec.strategy_inputs or {})
        risk_checks = dict(dec.risk_checks or {})
        regime_data = dict(dec.regime) if isinstance(dec.regime, dict) and dec.regime else None

        # Fallback: load latest regime row <= dec_ts if not embedded in decision_log.regime
        if regime_data is None:
            reg_row = session.scalar(
                select(Regime).where(Regime.ts <= dec_ts).order_by(Regime.ts.desc()).limit(1)
            )
            if reg_row is not None:
                regime_data = {
                    "model_version": reg_row.model_version,
                    "state": int(reg_row.state),
                    "probs": dict(reg_row.probs or {}),
                }

        # Linked signals: explicit IDs in strategy_inputs or symbol signals around dec_ts
        explicit_sig_ids: list[int] = []
        raw_sig_ids = strategy_inputs.get("signal_ids")
        if isinstance(raw_sig_ids, list):
            for sid in raw_sig_ids:
                if isinstance(sid, int):
                    explicit_sig_ids.append(sid)

        if explicit_sig_ids:
            sig_rows = list(
                session.scalars(select(Signal).where(Signal.id.in_(explicit_sig_ids))).all()
            )
        else:
            sig_rows = list(
                session.scalars(
                    select(Signal)
                    .where(
                        Signal.symbol == sym,
                        Signal.ts <= dec_ts,
                        Signal.ts >= dec_ts - timedelta(days=5),
                    )
                    .order_by(Signal.ts.desc())
                    .limit(5)
                ).all()
            )

        sig_ids = [int(s.id) for s in sig_rows]
        meta_by_sig: dict[int, MetaScore] = {}
        if sig_ids:
            for ms in session.scalars(
                select(MetaScore).where(MetaScore.signal_id.in_(sig_ids))
            ).all():
                meta_by_sig[int(ms.signal_id)] = ms

        signals_payload: list[dict[str, Any]] = []
        for s in sig_rows:
            ms_opt = meta_by_sig.get(int(s.id))
            signals_payload.append(
                {
                    "id": int(s.id),
                    "strategy": s.strategy,
                    "side": int(s.side),
                    "strength": float(s.strength),
                    "ts": ensure_utc(s.ts).isoformat(),
                    "meta_prob": float(ms_opt.prob) if ms_opt is not None else None,
                    "bet_size": float(ms_opt.bet_size) if ms_opt is not None else None,
                }
            )

        # Linked documents: explicit IDs in llm_refs or recent docs with available_at <= dec_ts
        explicit_doc_ids: list[int] = []
        for ref in dec.llm_refs or []:
            if isinstance(ref, int):
                explicit_doc_ids.append(ref)
            elif isinstance(ref, dict) and isinstance(ref.get("document_id"), int):
                explicit_doc_ids.append(int(ref["document_id"]))

        if explicit_doc_ids:
            doc_rows = list(
                session.scalars(
                    select(Document).where(
                        Document.id.in_(explicit_doc_ids),
                        Document.available_at <= dec_ts,
                    )
                ).all()
            )
        else:
            doc_rows = list(
                session.scalars(
                    select(Document)
                    .where(
                        Document.symbol == sym,
                        Document.available_at <= dec_ts,
                        Document.available_at >= dec_ts - timedelta(days=14),
                    )
                    .order_by(Document.available_at.desc())
                    .limit(5)
                ).all()
            )

        doc_ids = [int(d.id) for d in doc_rows]
        ext_by_doc: dict[int, dict[str, Any]] = {}
        if doc_ids:
            for ext in session.scalars(
                select(LLMExtraction).where(
                    LLMExtraction.document_id.in_(doc_ids),
                    LLMExtraction.valid.is_(True),
                )
            ).all():
                ext_by_doc[int(ext.document_id)] = {
                    "schema_name": ext.schema_name,
                    "model": ext.model,
                    "output": dict(ext.output or {}),
                }

        docs_payload: list[dict[str, Any]] = []
        for d in doc_rows:
            docs_payload.append(
                {
                    "id": int(d.id),
                    "source": d.source,
                    "doc_type": d.doc_type,
                    "title": d.title or "",
                    "available_at": ensure_utc(d.available_at).isoformat(),
                    "extraction": ext_by_doc.get(int(d.id)),
                }
            )

        shap_raw = strategy_inputs.get("shap") or strategy_inputs.get("shap_values") or {}
        shap_vals = (
            {str(k): float(v) for k, v in shap_raw.items() if isinstance(v, (int, float))}
            if isinstance(shap_raw, dict)
            else {}
        )

    allowed: set[str] = set()
    missing: list[str] = []

    if signals_payload:
        for sig_item in signals_payload:
            allowed.add(f"[signal:{sig_item['id']}]")
    else:
        missing.append("signals")

    if docs_payload:
        for doc_item in docs_payload:
            allowed.add(f"[doc:{doc_item['id']}]")
    else:
        missing.append("documents")

    if shap_vals or dec.meta_prob is not None:
        allowed.add("[shap]")
    else:
        missing.append("shap")

    if regime_data is not None:
        allowed.add("[regime]")
    else:
        missing.append("regime")

    if risk_checks:
        allowed.add("[risk]")
    else:
        missing.append("risk_checks")

    return DecisionEvidenceBundle(
        decision_id=int(dec.id),
        symbol=sym,
        action=str(dec.action),
        ts=dec_ts,
        strategy_inputs=strategy_inputs,
        meta_prob=float(dec.meta_prob) if dec.meta_prob is not None else None,
        regime=regime_data,
        risk_checks=risk_checks,
        signals=signals_payload,
        documents=docs_payload,
        shap_values=shap_vals,
        allowed_citations=allowed,
        missing_evidence=missing,
    )


def build_deterministic_explanation(bundle: DecisionEvidenceBundle) -> CitedExplanation:
    """Build a cited, zero-hallucination plain-English explanation from verified rows."""
    sentences: list[str] = []

    # Signals
    if bundle.signals:
        sig_parts = [
            f"{s['strategy']} (side={s['side']}, strength={s['strength']:.2f}) [signal:{s['id']}]"
            for s in bundle.signals[:3]
        ]
        sentences.append(
            f"Decision #{bundle.decision_id} recommends `{bundle.action}` on {bundle.symbol} "
            f"supported by primary signals: {', '.join(sig_parts)}."
        )
    else:
        sentences.append(
            f"Decision #{bundle.decision_id} recommends `{bundle.action}` on {bundle.symbol}, "
            "though linked primary signal rows are missing from the database."
        )

    # Meta-model probability & SHAP
    if bundle.meta_prob is not None or bundle.shap_values:
        parts_shap: list[str] = []
        if bundle.meta_prob is not None:
            parts_shap.append(f"calibrated meta-probability={bundle.meta_prob:.2%}")
        if bundle.shap_values:
            top_feats = sorted(bundle.shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)[
                :3
            ]
            feat_str = ", ".join(f"{k}={v:+.3f}" for k, v in top_feats)
            parts_shap.append(f"top SHAP drivers ({feat_str})")
        sentences.append(f"Meta-model assessment reports {'; '.join(parts_shap)} [shap].")

    # Regime
    if bundle.regime is not None:
        state_val = bundle.regime.get("state")
        sentences.append(f"Market regime filter was in state {state_val} [regime].")

    # Documents / LLM extractions
    if bundle.documents:
        doc_clauses: list[str] = []
        for d in bundle.documents[:3]:
            ext = d.get("extraction")
            if isinstance(ext, dict) and isinstance(ext.get("output"), dict):
                out = ext["output"]
                if ext.get("schema_name") == "EarningsRelease":
                    doc_clauses.append(
                        f"{d['doc_type']} earnings (guidance={out.get('guidance_direction')}, "
                        f"tone={out.get('tone')}) [doc:{d['id']}]"
                    )
                else:
                    doc_clauses.append(
                        f"{d['doc_type']} ({out.get('event_type', 'news')}, "
                        f"sentiment={out.get('sentiment')}) [doc:{d['id']}]"
                    )
            else:
                doc_clauses.append(f"{d['doc_type']} '{d['title'][:60]}' [doc:{d['id']}]")
        sentences.append(
            f"Supporting filings/news observed before decision: {'; '.join(doc_clauses)}."
        )

    # Risk checks
    if bundle.risk_checks:
        passed = bundle.risk_checks.get("passed", True)
        sentences.append(f"Risk layer checks recorded passed={passed} [risk].")

    # Explicit disclosure of missing evidence
    if bundle.missing_evidence:
        missing_str = ", ".join(bundle.missing_evidence)
        sentences.append(f"Missing evidence categories (not available in DB): {missing_str}.")

    explanation = " ".join(sentences)
    summary = sentences[0]
    used = extract_citations(explanation)
    return CitedExplanation(
        summary=summary,
        explanation=explanation,
        citations_used=used,
        missing_evidence=list(bundle.missing_evidence),
    )


def explain_decision(
    engine: Engine,
    decision_id: int,
    *,
    llm_client: LLMClient | None = None,
) -> DecisionExplanationResponse:
    """Produce a verified cited explanation for ``decision_id`` (LLM with strict citation check)."""
    bundle = load_decision_evidence(engine, decision_id)
    model_used = "deterministic_cited_v1"
    result: CitedExplanation | None = None

    if llm_client is not None:
        reachable, _ = llm_client.check_provider_reachable()
        if reachable:
            payload = {
                "decision_id": bundle.decision_id,
                "symbol": bundle.symbol,
                "action": bundle.action,
                "ts": bundle.ts.isoformat(),
                "allowed_citations": sorted(bundle.allowed_citations),
                "missing_evidence": bundle.missing_evidence,
                "signals": bundle.signals,
                "meta_prob": bundle.meta_prob,
                "shap_values": bundle.shap_values,
                "regime": bundle.regime,
                "risk_checks": bundle.risk_checks,
                "documents": bundle.documents,
            }
            extractor = DocumentExtractor(llm_client)
            try:
                outcome = extractor.extract_text(
                    json.dumps(payload, indent=2),
                    schema_name="CitedExplanation",
                    prompt_version="v1",
                    metadata={"evidence_payload": json.dumps(payload, indent=2)},
                )
                if outcome.valid and isinstance(outcome.parsed, CitedExplanation):
                    clean_sum, _, stripped_s = sanitize_and_verify_citations(
                        outcome.parsed.summary, bundle.allowed_citations
                    )
                    clean_exp, valid_tags, stripped_e = sanitize_and_verify_citations(
                        outcome.parsed.explanation, bundle.allowed_citations
                    )
                    if stripped_s or stripped_e:
                        logger.warning(
                            "explainer_stripped_invalid_citations",
                            decision_id=decision_id,
                            stripped=stripped_s + stripped_e,
                        )
                    result = CitedExplanation(
                        summary=clean_sum or outcome.parsed.summary,
                        explanation=clean_exp or outcome.parsed.explanation,
                        citations_used=valid_tags,
                        missing_evidence=sorted(
                            set(bundle.missing_evidence) | set(outcome.parsed.missing_evidence)
                        ),
                    )
                    model_used = outcome.model
            except Exception as exc:
                logger.warning(
                    "explainer_llm_fallback",
                    decision_id=decision_id,
                    error=str(exc),
                )

    if result is None:
        result = build_deterministic_explanation(bundle)

    # Final hard invariant: every returned citation must exist in bundle.allowed_citations
    verified_citations = [
        c for c in extract_citations(result.explanation) if c in bundle.allowed_citations
    ]
    return DecisionExplanationResponse(
        decision_id=bundle.decision_id,
        symbol=bundle.symbol,
        action=bundle.action,
        ts=bundle.ts,
        summary=result.summary,
        explanation=result.explanation,
        citations_used=verified_citations,
        allowed_citations=sorted(bundle.allowed_citations),
        missing_evidence=list(result.missing_evidence),
        model_used=model_used,
    )
