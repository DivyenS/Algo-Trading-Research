"""Unit & integration tests for distillation, cited explainer, live, & API."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from common.db import create_db_engine, create_session_factory, session_scope
from common.models import DecisionLog, Document, LLMExtraction, Signal
from llm.app import create_app
from llm.client import InMemoryLLMCache, LLMClient
from llm.distillation import compute_distillation_benchmark, render_distillation_report
from llm.eval_harness import load_gold_jsonl
from llm.explainer import (
    DecisionEvidenceBundle,
    build_deterministic_explanation,
    create_readonly_db_engine,
    extract_citations,
    sanitize_and_verify_citations,
)
from llm.live import is_market_hours, measure_extraction_latency_ms
from llm.settings import LLMSettings


@pytest.mark.unit
def test_explainer_citation_validator_strips_hallucinated_ids() -> None:
    """Hallucinated [doc:999] or [signal:888] tags are stripped; valid ones survive."""
    allowed = {"[doc:10]", "[signal:42]", "[shap]", "[regime]"}
    raw = (
        "Bought AAPL on bullish earnings [doc:10] and breakout [signal:42] "
        "plus fake report [doc:999] and fake signal [signal:888] with strong [shap]."
    )
    cleaned, valid, stripped = sanitize_and_verify_citations(raw, allowed)
    assert valid == ["[doc:10]", "[signal:42]", "[shap]"]
    assert stripped == ["[doc:999]", "[signal:888]"]
    assert "[doc:999]" not in cleaned
    assert "[signal:888]" not in cleaned


@pytest.mark.unit
def test_deterministic_explainer_discloses_missing_evidence() -> None:
    """Missing evidence categories are explicitly reported without inventing IDs."""
    bundle = DecisionEvidenceBundle(
        decision_id=7,
        symbol="MSFT",
        action="buy",
        ts=datetime(2024, 5, 3, 20, 0, tzinfo=UTC),
        strategy_inputs={},
        meta_prob=None,
        regime=None,
        risk_checks={"passed": True},
        signals=[],
        documents=[],
        shap_values={},
        allowed_citations={"[risk]"},
        missing_evidence=["signals", "documents", "shap", "regime"],
    )
    out = build_deterministic_explanation(bundle)
    assert set(out.citations_used).issubset(bundle.allowed_citations)
    assert "missing" in out.explanation.lower()
    assert "documents" in out.missing_evidence


@pytest.mark.unit
def test_distillation_benchmark_and_report_rendering() -> None:
    """Verify agreement, gold accuracy, and per-1k cost/latency calculation."""
    gold_path = Path("eval/gold/ci_subset_news.jsonl")
    items = load_gold_jsonl(gold_path, schema_name="NewsEvent")
    teacher_preds = [dict(it.gold, companies=[it.symbol], confidence=0.9) for it in items]
    student_preds = [dict(p) for p in teacher_preds]
    student_preds[0] = dict(student_preds[0], event_type="other")  # 1 disagreement

    bench, _, _ = compute_distillation_benchmark(
        items,
        teacher_preds,
        student_preds,
        schema_name="NewsEvent",
        teacher_model="claude-3-5-sonnet-20241022",
        student_model="fin-extractor-distilled",
        teacher_cost_per_call_usd=0.002,
        student_cost_per_call_usd=0.0,
        teacher_latency_ms=600.0,
        student_latency_ms=150.0,
    )
    assert bench.overall_agreement == pytest.approx(0.95, abs=1e-4)
    assert bench.teacher_cost_per_1k_usd == 2.0
    assert bench.student_cost_per_1k_usd == 0.0
    md = render_distillation_report([bench], status_note="Ready for Colab GPU QLoRA.")
    assert "fin-extractor-distilled" in md
    assert "95.0%" in md


@pytest.mark.unit
def test_live_market_hours_and_latency_measurement() -> None:
    """Check XNYS market hours gate and available_at -> extraction_done latency."""
    # Wednesday 2024-05-08 15:00 UTC = 11:00 EDT (open)
    assert is_market_hours(datetime(2024, 5, 8, 15, 0, tzinfo=UTC)) is True
    # Saturday 2024-05-11 15:00 UTC (closed)
    assert is_market_hours(datetime(2024, 5, 11, 15, 0, tzinfo=UTC)) is False
    # Wednesday 2024-05-08 22:00 UTC = 18:00 EDT (after close)
    assert is_market_hours(datetime(2024, 5, 8, 22, 0, tzinfo=UTC)) is False
    # US Thanksgiving 2024-11-28 16:00 UTC (holiday)
    assert is_market_hours(datetime(2024, 11, 28, 16, 0, tzinfo=UTC)) is False

    avail = datetime(2024, 5, 8, 15, 0, 0, tzinfo=UTC)
    done = avail + timedelta(milliseconds=1250)
    assert measure_extraction_latency_ms(avail, done) == 1250


@pytest.mark.integration
def test_explain_endpoint_reads_readonly_and_cites_only_existing_ids() -> None:
    """Synthetic decision via GET /explain/{id} cites ONLY existing DB IDs."""
    settings = LLMSettings()
    rw_engine = create_db_engine(settings)
    ro_engine = create_readonly_db_engine(settings)
    sf = create_session_factory(rw_engine)

    doc_id: int | None = None
    sig_id: int | None = None
    dec_id: int | None = None
    dec_ts = datetime(2024, 5, 3, 20, 0, tzinfo=UTC)

    try:
        with session_scope(sf) as session:
            doc = Document(
                source="sec",
                doc_type="8-K",
                symbol="AAPL",
                cik="0000320193",
                accession_no="0000320193-24-999999",
                url="https://example.com/synth-explain",
                title="Synthetic Test Earnings",
                available_at=datetime(2024, 5, 2, 20, 31, tzinfo=UTC),
                text="Apple raised full-year guidance after record services revenue.",
                text_hash="synth_m912_explain_test_hash_unique_001",
                section=None,
                parent_id=None,
            )
            session.add(doc)
            session.flush()
            doc_id = int(doc.id)

            ext = LLMExtraction(
                document_id=doc_id,
                schema_name="EarningsRelease",
                prompt_version="v1",
                model="loughran_mcdonald_v1",
                output={"guidance_direction": "raised", "tone": 0.72},
                valid=True,
                error=None,
                confidence=0.85,
            )
            session.add(ext)

            sig = Signal(
                strategy="synth_m912_test",
                strategy_version="1.0",
                symbol="AAPL",
                ts=dec_ts,
                side=1,
                strength=0.8,
                meta={},
            )
            session.add(sig)
            session.flush()
            sig_id = int(sig.id)

            dec = DecisionLog(
                ts=dec_ts,
                symbol="AAPL",
                action="buy",
                strategy_inputs={
                    "signal_ids": [sig_id],
                    "shap_values": {"mom_12_1": 0.14, "rsi_14": 0.06},
                },
                meta_prob=0.64,
                regime={"state": 1, "probs": {"0": 0.1, "1": 0.85}},
                risk_checks={"passed": True, "symbol_weight": 0.08},
                llm_refs=[doc_id],
            )
            session.add(dec)
            session.flush()
            dec_id = int(dec.id)

        app = create_app(
            settings,
            db_engine=rw_engine,
            readonly_engine=ro_engine,
            llm_client=LLMClient(
                LLMSettings(llm_provider="anthropic", llm_api_key=""),
                cache=InMemoryLLMCache(),
            ),
            enable_scheduler=False,
        )
        client = TestClient(app)

        # Verify /explain/{decision_id}
        resp = client.get(f"/explain/{dec_id}")
        assert resp.status_code == 200
        body = resp.json()
        expected_allowed = {f"[doc:{doc_id}]", f"[signal:{sig_id}]", "[shap]", "[regime]", "[risk]"}
        assert set(body["allowed_citations"]) == expected_allowed
        assert set(body["citations_used"]).issubset(expected_allowed)
        assert f"[doc:{doc_id}]" in body["citations_used"]
        assert f"[signal:{sig_id}]" in body["citations_used"]
        assert "[shap]" in body["citations_used"]
        assert "[regime]" in body["citations_used"]
        # Verify every citation appearing in explanation prose is valid
        prose_tags = set(extract_citations(body["explanation"]))
        assert prose_tags.issubset(expected_allowed)
        assert body["missing_evidence"] == []

        # Also check /features/news & /signals/llm_pead endpoints work live on DB
        nf_resp = client.get("/features/news", params={"symbol": "AAPL", "ts": dec_ts.isoformat()})
        assert nf_resp.status_code == 200
        assert nf_resp.json()["symbol"] == "AAPL"

        pead_resp = client.get("/signals/llm_pead", params={"date": "2024-05-03"})
        assert pead_resp.status_code == 200
        assert any(s["document_id"] == doc_id for s in pead_resp.json()["signals"])

        # Unknown decision -> 404
        assert client.get("/explain/999999999").status_code == 404
    finally:
        with session_scope(sf) as session:
            if dec_id is not None:
                d_row = session.get(DecisionLog, dec_id)
                if d_row is not None:
                    session.delete(d_row)
            if sig_id is not None:
                for s_row in session.scalars(select(Signal).where(Signal.id == sig_id)).all():
                    session.delete(s_row)
            if doc_id is not None:
                doc_row = session.get(Document, doc_id)
                if doc_row is not None:
                    session.delete(doc_row)
        rw_engine.dispose()
        ro_engine.dispose()
