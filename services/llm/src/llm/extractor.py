"""Structured LLM extraction pipeline with prompt delimiters, validation, and 1x retry."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError
from sqlalchemy import Engine

from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import Document
from common.repositories import LLMExtractionRecord, upsert_llm_extractions
from llm.client import LLMClient, extract_json_object, load_llm_yaml
from llm.schemas import SCHEMA_REGISTRY

logger = get_logger("llm.extractor")

TModel = TypeVar("TModel", bound=BaseModel)

_DOC_TAG_ESCAPE_RE = re.compile(r"</?document>", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"\{([a-z][a-z0-9_]*)\}")


def sanitize_untrusted_text(text: str, *, max_chars: int = 18000) -> str:
    """Escape delimiter tags and truncate untrusted external text (untrusted-text rule)."""
    escaped = _DOC_TAG_ESCAPE_RE.sub("[document-tag]", text)
    if len(escaped) > max_chars:
        return escaped[:max_chars] + "\n...[truncated]"
    return escaped


def resolve_prompts_dir(prompts_dir: str | Path | None = None) -> Path:
    """Resolve the versioned prompts directory across host runs and Docker containers."""
    candidates: list[Path] = []
    if prompts_dir is not None:
        candidates.append(Path(prompts_dir))
    candidates.extend(
        [
            Path("services/llm/prompts"),
            Path(__file__).resolve().parents[2] / "prompts",
            Path("/app/services/llm/prompts"),
        ]
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Could not locate prompts directory in {[str(c) for c in candidates]}")


def load_prompt_template(
    schema_name: str,
    version: str = "v1",
    *,
    prompts_dir: str | Path | None = None,
) -> str:
    """Load versioned prompt markdown file ``prompts/<schema>/<version>.md``."""
    base = resolve_prompts_dir(prompts_dir)
    path = base / schema_name / f"{version}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def render_extraction_prompt(
    schema_name: str,
    *,
    document_text: str,
    version: str = "v1",
    metadata: dict[str, Any] | None = None,
    prompts_dir: str | Path | None = None,
    max_chars: int = 18000,
) -> str:
    """Render a prompt template placing untrusted text strictly inside ``<document>`` tags."""
    template = load_prompt_template(schema_name, version=version, prompts_dir=prompts_dir)
    safe_doc = sanitize_untrusted_text(document_text, max_chars=max_chars)
    fields: dict[str, str] = {
        "symbol": "UNKNOWN",
        "doc_type": "unknown",
        "source": "unknown",
        "available_at": "",
        "document_text": safe_doc,
    }
    if metadata:
        for k, v in metadata.items():
            if k in {"document_text", "prior_text", "current_text", "evidence_payload"}:
                fields[k] = sanitize_untrusted_text(str(v), max_chars=max_chars)
            else:
                fields[k] = str(v) if v is not None else ""
    return _PLACEHOLDER_RE.sub(lambda m: fields.get(m.group(1), m.group(0)), template)


@dataclass(frozen=True)
class ExtractionOutcome:
    """Result of structured extraction + Pydantic validation (including 1x retry)."""

    schema_name: str
    prompt_version: str
    model: str
    valid: bool
    output: dict[str, Any]
    parsed: BaseModel | None
    error: str | None
    confidence: float | None
    attempts: int
    cache_hit: bool
    cost_usd: float
    latency_ms: int


class DocumentExtractor:
    """Extracts structured Pydantic schemas from untrusted documents with 1x validation retry."""

    def __init__(
        self,
        client: LLMClient,
        *,
        prompts_dir: str | Path | None = None,
        max_tokens: int | None = None,
        max_chars: int | None = None,
    ) -> None:
        self.client = client
        self.prompts_dir = prompts_dir
        cfg = load_llm_yaml().get("extraction", {})
        self.max_tokens = int(max_tokens or cfg.get("max_tokens", 1024))
        self.max_chars = int(max_chars or cfg.get("max_document_chars", 18000))

    def extract_text(
        self,
        text: str,
        *,
        schema_name: str,
        prompt_version: str = "v1",
        document_hash: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ExtractionOutcome:
        """Run cached LLM extraction on raw text, retrying once on schema validation failure."""
        if schema_name not in SCHEMA_REGISTRY:
            raise ValueError(
                f"Unknown schema '{schema_name}'. Available: {sorted(SCHEMA_REGISTRY)}"
            )
        schema_cls = SCHEMA_REGISTRY[schema_name]
        doc_hash = (
            document_hash
            if document_hash is not None
            else hashlib.sha256(text.encode("utf-8")).hexdigest()
        )
        prompt = render_extraction_prompt(
            schema_name,
            document_text=text,
            version=prompt_version,
            metadata=metadata,
            prompts_dir=self.prompts_dir,
            max_chars=self.max_chars,
        )

        total_cost = 0.0
        total_latency = 0
        last_error = ""
        all_cache_hits = True

        # Attempt 1 + at most 1 retry with validation feedback
        for attempt in (1, 2):
            cur_prompt = prompt
            cur_version = prompt_version
            if attempt == 2:
                cur_version = f"{prompt_version}:retry1"
                cur_prompt = (
                    f"{prompt}\n\n"
                    "PREVIOUS OUTPUT FAILED SCHEMA VALIDATION. "
                    "Fix ONLY the schema errors below without inventing facts not present in "
                    "<document>:\n"
                    f"Validation error: {last_error}\n"
                    "Return ONLY valid JSON."
                )

            res = self.client.complete(
                cur_prompt,
                schema=schema_cls,
                max_tokens=self.max_tokens,
                document_hash=doc_hash,
                prompt_version=cur_version,
            )
            total_cost += res.cost_usd
            total_latency += res.latency_ms
            all_cache_hits = all_cache_hits and res.cache_hit

            candidate = res.parsed if res.parsed is not None else extract_json_object(res.content)
            if candidate is None:
                last_error = "Model output did not contain a valid JSON object."
                logger.warning(
                    "llm_extraction_json_error",
                    schema=schema_name,
                    attempt=attempt,
                    error=last_error,
                )
                continue

            try:
                validated = schema_cls.model_validate(candidate)
                out_dict = validated.model_dump(mode="json")
                conf_raw = out_dict.get("confidence")
                conf = float(conf_raw) if isinstance(conf_raw, (int, float)) else None
                return ExtractionOutcome(
                    schema_name=schema_name,
                    prompt_version=prompt_version,
                    model=res.model,
                    valid=True,
                    output=out_dict,
                    parsed=validated,
                    error=None,
                    confidence=conf,
                    attempts=attempt,
                    cache_hit=all_cache_hits,
                    cost_usd=round(total_cost, 8),
                    latency_ms=total_latency,
                )
            except ValidationError as exc:
                last_error = str(exc)
                logger.warning(
                    "llm_extraction_validation_error",
                    schema=schema_name,
                    attempt=attempt,
                    error=last_error[:300],
                )

        return ExtractionOutcome(
            schema_name=schema_name,
            prompt_version=prompt_version,
            model=self.client.model,
            valid=False,
            output={},
            parsed=None,
            error=last_error[:2000],
            confidence=None,
            attempts=2,
            cache_hit=all_cache_hits,
            cost_usd=round(total_cost, 8),
            latency_ms=total_latency,
        )

    def extract_and_persist_document(
        self,
        engine: Engine,
        document_id: int,
        *,
        schema_name: str | None = None,
        prompt_version: str = "v1",
    ) -> ExtractionOutcome:
        """Load a stored ``documents`` row, run extraction, and upsert into ``llm_extractions``."""
        session_factory = create_session_factory(engine)
        with session_scope(session_factory) as session:
            doc = session.get(Document, document_id)
            if doc is None:
                raise LookupError(f"Document id={document_id} not found.")
            resolved_schema = schema_name or (
                "EarningsRelease" if doc.doc_type == "8-K" else "NewsEvent"
            )
            doc_text = doc.text
            doc_hash = doc.text_hash
            meta = {
                "symbol": doc.symbol or "UNKNOWN",
                "doc_type": doc.doc_type,
                "source": doc.source,
                "available_at": doc.available_at.isoformat(),
            }

        outcome = self.extract_text(
            doc_text,
            schema_name=resolved_schema,
            prompt_version=prompt_version,
            document_hash=doc_hash,
            metadata=meta,
        )

        with session_scope(session_factory) as session:
            upsert_llm_extractions(
                session,
                [
                    LLMExtractionRecord(
                        document_id=document_id,
                        schema_name=outcome.schema_name,
                        prompt_version=outcome.prompt_version,
                        model=outcome.model,
                        output=outcome.output,
                        valid=outcome.valid,
                        error=outcome.error,
                        confidence=outcome.confidence,
                    )
                ],
            )
        return outcome
