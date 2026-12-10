"""SEC EDGAR filings ingestion with global <= 10 req/s rate limiting & section splitting.

Pulls:
- ``8-K`` filings with Item ``2.02`` and their ``EX-99.1`` earnings exhibit text
- ``10-K`` filings split into child documents ``item_1a`` (Risk Factors) & ``item_7`` (MD&A)
- ``10-Q`` filings split into child documents ``item_2`` (MD&A) & ``item_1a`` (Risk Factors)

Strict point-in-time rule: ``available_at`` is set to the SEC ``acceptanceDateTime`` in UTC.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import Engine, select

from common.db import create_session_factory, session_scope
from common.logging import get_logger
from common.models import Document, Security
from common.repositories import DocumentRecord, upsert_documents
from llm.settings import LLMSettings

logger = get_logger("llm.sec_ingestion")

NY_TZ = ZoneInfo("America/New_York")
SEC_DATA_BASE = "https://data.sec.gov"
SEC_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"

# Global shared rate-limiter state so concurrent callers never exceed 10 req/s (rate-limit rule)
_GLOBAL_RATE_LOCK = threading.Lock()
_GLOBAL_LAST_CALL_MONOTONIC: float = 0.0


class SecRateLimiter:
    """Thread-safe global rate limiter enforcing <= 10 requests/second to SEC EDGAR."""

    def __init__(
        self,
        max_requests_per_sec: float = 8.0,
        *,
        sleep_fn: Callable[[float], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        if max_requests_per_sec <= 0 or max_requests_per_sec > 10.0:
            raise ValueError("SEC EDGAR rate limit must be in (0, 10] req/s.")
        self.min_interval = 1.0 / float(max_requests_per_sec)
        self._sleep = sleep_fn or time.sleep
        self._monotonic = monotonic_fn or time.monotonic

    def acquire(self) -> None:
        """Block until the next SEC request slot is available."""
        global _GLOBAL_LAST_CALL_MONOTONIC
        with _GLOBAL_RATE_LOCK:
            now = self._monotonic()
            wait = self.min_interval - (now - _GLOBAL_LAST_CALL_MONOTONIC)
            if wait > 0:
                self._sleep(wait)
                now = self._monotonic()
            _GLOBAL_LAST_CALL_MONOTONIC = now


_SKIP_BLOCK_RE = re.compile(r"(?is)<(script|style|noscript|ix:header|head)\b[^>]*>.*?</\1>")
_BLOCK_TAG_RE = re.compile(r"(?i)</?(?:p|div|br|tr|li|h[1-4]|table)\b[^>]*>")
_ANY_TAG_RE = re.compile(r"<[^>]+>")
_WS_INLINE_RE = re.compile(r"[ \t\r\f\v]+")


def strip_html_to_text(raw_content: str) -> str:
    """Convert raw SEC HTML or plain-text filing content into clean normalized text."""
    if not raw_content:
        return ""
    if "<" not in raw_content or ">" not in raw_content:
        lines = [" ".join(line.split()) for line in raw_content.splitlines()]
        return "\n".join(line for line in lines if line)
    cleaned = _SKIP_BLOCK_RE.sub(" ", raw_content)
    cleaned = _BLOCK_TAG_RE.sub("\n", cleaned)
    cleaned = _ANY_TAG_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned).replace("\xa0", " ")
    cleaned = _WS_INLINE_RE.sub(" ", cleaned)
    lines = [line.strip() for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


def compute_document_text_hash(
    *,
    source: str,
    doc_type: str,
    text: str,
    accession_no: str | None = None,
    section: str | None = None,
    symbol: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 ``text_hash`` for idempotent ``documents`` upserts."""
    norm_text = " ".join(text.split())
    payload = "|".join(
        [
            source,
            doc_type,
            (symbol or "").upper(),
            accession_no or "",
            section or "root",
            norm_text,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_acceptance_datetime(
    acceptance_raw: str | None,
    *,
    filing_date: str | None = None,
) -> datetime:
    """Parse SEC ``acceptanceDateTime`` into a timezone-aware UTC ``datetime``.

    Handles both ISO-8601 UTC (``2024-05-02T20:31:04.000Z``) and compact 14-digit
    SEC Eastern timestamps (``20240502163104``). Falls back only to post-close
    (21:00 America/New_York) on ``filing_date`` to guarantee no look-ahead bias.
    """
    if acceptance_raw:
        s = acceptance_raw.strip()
        if s:
            if s.endswith("Z"):
                s_iso = s[:-1] + "+00:00"
                try:
                    dt = datetime.fromisoformat(s_iso)
                    return dt.astimezone(UTC)
                except ValueError:
                    pass
            try:
                dt = datetime.fromisoformat(s)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=NY_TZ)
                return dt.astimezone(UTC)
            except ValueError:
                pass
            digits = re.sub(r"\D", "", s)
            if len(digits) >= 14:
                dt_naive = datetime.strptime(digits[:14], "%Y%m%d%H%M%S")
                return dt_naive.replace(tzinfo=NY_TZ).astimezone(UTC)

    if filing_date:
        d = date.fromisoformat(filing_date[:10])
        # Post-close fallback (21:00 NY) ensures no look-ahead into same-day close
        return datetime(d.year, d.month, d.day, 21, 0, 0, tzinfo=NY_TZ).astimezone(UTC)

    raise ValueError("Cannot determine available_at: both acceptanceDateTime and filingDate empty.")


# Section heading regexes for 10-K / 10-Q splitting (case-insensitive, line-anchored)
_RE_10K_ITEM_1A = re.compile(r"(?:^|\n)\s*item\s+1a[\.\:\-\s]+(?:risk\s+factors)?", re.IGNORECASE)
_RE_10K_ITEM_1B_OR_2 = re.compile(r"(?:^|\n)\s*item\s+(?:1b|1c|2)[\.\:\-\s]+", re.IGNORECASE)
_RE_10K_ITEM_7 = re.compile(r"(?:^|\n)\s*item\s+7[\.\:\-\s]+(?:management|md&a)?", re.IGNORECASE)
_RE_10K_ITEM_7A_OR_8 = re.compile(r"(?:^|\n)\s*item\s+(?:7a|8)[\.\:\-\s]+", re.IGNORECASE)
_RE_10Q_ITEM_2 = re.compile(r"(?:^|\n)\s*item\s+2[\.\:\-\s]+(?:management|md&a)?", re.IGNORECASE)
_RE_10Q_ITEM_3_OR_4 = re.compile(r"(?:^|\n)\s*item\s+(?:3|4)[\.\:\-\s]+", re.IGNORECASE)
_RE_10Q_ITEM_1A = re.compile(r"(?:^|\n)\s*item\s+1a[\.\:\-\s]+(?:risk\s+factors)?", re.IGNORECASE)
_RE_10Q_ITEM_2_OR_6 = re.compile(r"(?:^|\n)\s*item\s+(?:2|5|6)[\.\:\-\s]+", re.IGNORECASE)


def _extract_best_section(
    text: str,
    start_pattern: re.Pattern[str],
    end_pattern: re.Pattern[str],
    *,
    min_chars: int = 120,
    max_chars: int = 80_000,
) -> str | None:
    """Extract the longest substantive match between ``start_pattern`` and ``end_pattern``.

    Automatically skips short Table-of-Contents entries by selecting the match with the
    largest body span.
    """
    best = ""
    for m in start_pattern.finditer(text):
        start_pos = m.start()
        tail = text[m.end() :]
        end_m = end_pattern.search(tail)
        end_pos = m.end() + end_m.start() if end_m else min(len(text), start_pos + max_chars)
        candidate = text[start_pos:end_pos].strip()
        # Reject TOC lines where next item appears within a few dozen characters
        if len(candidate) > len(best):
            best = candidate[:max_chars]
    return best if len(best) >= min_chars else None


def split_filing_sections(doc_type: str, text: str) -> dict[str, str]:
    """Split a 10-K or 10-Q filing text into child sections."""
    sections: dict[str, str] = {}
    if doc_type == "10-K":
        item_1a = _extract_best_section(text, _RE_10K_ITEM_1A, _RE_10K_ITEM_1B_OR_2)
        if item_1a:
            sections["item_1a"] = item_1a
        item_7 = _extract_best_section(text, _RE_10K_ITEM_7, _RE_10K_ITEM_7A_OR_8)
        if item_7:
            sections["item_7"] = item_7
    elif doc_type == "10-Q":
        item_2 = _extract_best_section(text, _RE_10Q_ITEM_2, _RE_10Q_ITEM_3_OR_4)
        if item_2:
            sections["item_2"] = item_2
        item_1a = _extract_best_section(text, _RE_10Q_ITEM_1A, _RE_10Q_ITEM_2_OR_6)
        if item_1a:
            sections["item_1a"] = item_1a
    return sections


def select_ex99_1_filename(index_json: dict[str, Any]) -> str | None:
    """Pick the best EX-99.1 earnings press-release filename from a SEC filing ``index.json``."""
    items = index_json.get("directory", {}).get("item", [])
    scored: list[tuple[int, str]] = []
    for entry in items:
        name = str(entry.get("name", ""))
        low = name.lower()
        if not low.endswith((".htm", ".html", ".txt")):
            continue
        if any(skip in low for skip in ("index", "r1.htm", "summary", "cal.xml", "def.xml")):
            continue
        score = 0
        if re.search(r"99[\._\-]?1\b", low) or "ex99-1" in low or "ex99_1" in low or "ex991" in low:
            score += 100
        elif "99" in low:
            score += 50
        if any(k in low for k in ("earn", "release", "press", "q1", "q2", "q3", "q4", "ex")):
            score += 15
        if low.endswith((".htm", ".html")):
            score += 5
        if score >= 50:
            scored.append((score, name))
    if not scored:
        return None
    scored.sort(key=lambda x: (-x[0], len(x[1])))
    return scored[0][1]


@dataclass(frozen=True)
class FilingMetadata:
    """Metadata for a single SEC filing entry parsed from the submissions JSON."""

    symbol: str
    cik: str
    form: str
    accession_no: str
    primary_document: str
    available_at: datetime
    items: tuple[str, ...]
    title: str


class SecEdgarClient:
    """Rate-limited HTTP client for SEC EDGAR (``<= 10 req/s``, mandatory ``User-Agent``)."""

    def __init__(
        self,
        user_agent: str,
        *,
        max_requests_per_sec: float = 8.0,
        http_client: httpx.Client | None = None,
        rate_limiter: SecRateLimiter | None = None,
        timeout_seconds: float = 30.0,
        cache_dir: Path | None = Path(".cache/sec"),
    ) -> None:
        cleaned_ua = user_agent.strip()
        if not cleaned_ua:
            raise ValueError("SEC_USER_AGENT must be non-empty (name + email).")
        self.user_agent = cleaned_ua
        self.rate_limiter = rate_limiter or SecRateLimiter(max_requests_per_sec)
        self.cache_dir = cache_dir if http_client is None else None
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=timeout_seconds,
            headers={
                "User-Agent": self.user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
            follow_redirects=True,
        )

    def close(self) -> None:
        """Close owned HTTP client."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> SecEdgarClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get(self, url: str) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(4):
            self.rate_limiter.acquire()
            try:
                resp = self._client.get(
                    url,
                    headers={
                        "User-Agent": self.user_agent,
                        "Accept-Encoding": "gzip, deflate",
                    },
                )
                if resp.status_code in {429, 500, 502, 503, 504}:
                    time.sleep(min(4.0, 0.5 * (2**attempt)))
                    continue
                resp.raise_for_status()
                return resp
            except httpx.HTTPError as exc:
                last_exc = exc
                time.sleep(min(4.0, 0.5 * (2**attempt)))
        raise RuntimeError(f"SEC EDGAR request failed after retries: {url}") from last_exc

    def fetch_submissions(self, cik: str) -> dict[str, Any]:
        """Fetch company submissions JSON from ``data.sec.gov/submissions/CIK{cik}.json``."""
        cik_padded = cik.strip().zfill(10)
        cache_file = (
            self.cache_dir / "submissions" / f"CIK{cik_padded}.json"
            if self.cache_dir is not None
            else None
        )
        if cache_file is not None and cache_file.is_file():
            return dict(json.loads(cache_file.read_text(encoding="utf-8")))
        url = f"{SEC_DATA_BASE}/submissions/CIK{cik_padded}.json"
        payload = dict(self._get(url).json())
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def fetch_historical_submissions_file(self, filename: str) -> dict[str, Any]:
        """Fetch an overflow submissions JSON page referenced in ``filings.files``."""
        clean_name = Path(filename.lstrip("/")).name
        cache_file = (
            self.cache_dir / "submissions" / clean_name if self.cache_dir is not None else None
        )
        if cache_file is not None and cache_file.is_file():
            return dict(json.loads(cache_file.read_text(encoding="utf-8")))
        url = f"{SEC_DATA_BASE}/submissions/{filename.lstrip('/')}"
        payload = dict(self._get(url).json())
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def fetch_filing_index(self, cik: str, accession_no: str) -> dict[str, Any]:
        """Fetch ``index.json`` listing exhibits for a filing."""
        cik_num = str(int(cik.strip()))
        acc_nodash = accession_no.replace("-", "")
        url = f"{SEC_ARCHIVES_BASE}/{cik_num}/{acc_nodash}/index.json"
        return dict(self._get(url).json())

    def fetch_archive_document(self, cik: str, accession_no: str, filename: str) -> tuple[str, str]:
        """Fetch a filing document or exhibit text and return ``(url, raw_text)``."""
        cik_num = str(int(cik.strip()))
        acc_nodash = accession_no.replace("-", "")
        url = f"{SEC_ARCHIVES_BASE}/{cik_num}/{acc_nodash}/{filename.lstrip('/')}"
        resp = self._get(url)
        return url, resp.text

    def list_filings(
        self,
        *,
        symbol: str,
        cik: str,
        start: date,
        end: date,
        form_types: Sequence[str] = ("8-K", "10-K", "10-Q"),
        require_8k_item_202: bool = True,
    ) -> list[FilingMetadata]:
        """List matching filings for a CIK within ``[start, end]``, walking overflow pages."""
        allowed = {f.upper() for f in form_types}
        sub = self.fetch_submissions(cik)
        entity_name = str(sub.get("name", symbol))
        filings_root = sub.get("filings", {})
        pages: list[dict[str, Any]] = []
        recent = filings_root.get("recent")
        if isinstance(recent, dict):
            pages.append(recent)

        for overflow in filings_root.get("files") or []:
            fname = str(overflow.get("name", ""))
            f_from = str(overflow.get("filingFrom", ""))
            f_to = str(overflow.get("filingTo", ""))
            if not fname:
                continue
            try:
                if f_to and date.fromisoformat(f_to[:10]) < start:
                    continue
                if f_from and date.fromisoformat(f_from[:10]) > end:
                    continue
            except ValueError:
                pass
            try:
                pages.append(self.fetch_historical_submissions_file(fname))
            except Exception as exc:
                logger.warning("sec_overflow_fetch_failed", cik=cik, file=fname, error=str(exc))

        out: list[FilingMetadata] = []
        seen_acc: set[str] = set()
        for page in pages:
            forms = page.get("form") or []
            accessions = page.get("accessionNumber") or []
            filing_dates = page.get("filingDate") or []
            acceptances = page.get("acceptanceDateTime") or []
            primary_docs = page.get("primaryDocument") or []
            items_col = page.get("items") or []
            n = min(len(forms), len(accessions), len(filing_dates), len(primary_docs))
            for i in range(n):
                form = str(forms[i]).strip().upper()
                if form not in allowed:
                    continue
                acc = str(accessions[i]).strip()
                if not acc or acc in seen_acc:
                    continue
                fdate_str = str(filing_dates[i])
                acc_dt_str = str(acceptances[i]) if i < len(acceptances) else ""
                try:
                    avail = parse_acceptance_datetime(acc_dt_str, filing_date=fdate_str)
                except ValueError:
                    continue
                if avail.date() < start or avail.date() > end:
                    continue

                raw_items = items_col[i] if i < len(items_col) else []
                if isinstance(raw_items, str):
                    parsed_items = tuple(x.strip() for x in raw_items.split(",") if x.strip())
                elif isinstance(raw_items, list):
                    parsed_items = tuple(str(x).strip() for x in raw_items if str(x).strip())
                else:
                    parsed_items = ()

                if form == "8-K" and require_8k_item_202 and "2.02" not in parsed_items:
                    continue

                pdoc = str(primary_docs[i]).strip()
                if not pdoc:
                    continue
                seen_acc.add(acc)
                out.append(
                    FilingMetadata(
                        symbol=symbol.upper(),
                        cik=cik.strip().zfill(10),
                        form=form,
                        accession_no=acc,
                        primary_document=pdoc,
                        available_at=avail,
                        items=parsed_items,
                        title=f"{entity_name} {form} ({fdate_str})",
                    )
                )

        out.sort(key=lambda f: f.available_at)
        return out


@dataclass(frozen=True)
class SecIngestSummary:
    """Counts returned by ``ingest_sec_filings``."""

    symbols_processed: int
    filings_seen: int
    parent_docs_upserted: int
    child_sections_upserted: int
    errors: int


def ingest_company_filings(
    engine: Engine,
    sec_client: SecEdgarClient,
    *,
    symbol: str,
    cik: str,
    start: date,
    end: date,
    form_types: Sequence[str] = ("8-K", "10-K", "10-Q"),
    max_filings_per_type: int | None = None,
    max_parent_chars: int = 120_000,
    skip_existing: bool = True,
) -> SecIngestSummary:
    """Ingest SEC 8-K (Item 2.02 EX-99.1) + 10-K/10-Q (with child sections) for one company."""
    filings = sec_client.list_filings(
        symbol=symbol,
        cik=cik,
        start=start,
        end=end,
        form_types=form_types,
    )
    if max_filings_per_type is not None:
        by_form: dict[str, list[FilingMetadata]] = {}
        for f in filings:
            by_form.setdefault(f.form, []).append(f)
        trimmed: list[FilingMetadata] = []
        for form_list in by_form.values():
            trimmed.extend(form_list[-max_filings_per_type:])
        filings = sorted(trimmed, key=lambda f: f.available_at)

    session_factory = create_session_factory(engine)
    existing_accessions: set[tuple[str, str]] = set()
    if skip_existing and filings:
        with session_scope(session_factory) as session:
            rows = session.execute(
                select(Document.doc_type, Document.accession_no).where(
                    Document.source == "sec",
                    Document.symbol == symbol.strip().upper(),
                    Document.doc_type.in_(list(form_types)),
                    Document.section.is_(None),
                    Document.accession_no.is_not(None),
                )
            ).all()
            existing_accessions = {(str(r[0]), str(r[1])) for r in rows}

    parents_upserted = 0
    children_upserted = 0
    errors = 0

    for filing in filings:
        if skip_existing and (filing.form, filing.accession_no) in existing_accessions:
            continue
        try:
            target_filename = filing.primary_document
            if filing.form == "8-K":
                try:
                    idx_json = sec_client.fetch_filing_index(filing.cik, filing.accession_no)
                    ex99 = select_ex99_1_filename(idx_json)
                    if ex99:
                        target_filename = ex99
                except Exception as exc:
                    logger.debug(
                        "sec_index_fallback_primary",
                        symbol=filing.symbol,
                        accession_no=filing.accession_no,
                        error=str(exc),
                    )

            url, raw_html = sec_client.fetch_archive_document(
                filing.cik, filing.accession_no, target_filename
            )
            clean_text = strip_html_to_text(raw_html)
            if not clean_text:
                continue

            # Split 10-K/10-Q sections BEFORE truncating parent text so Item 7 is never cut off
            sections = (
                split_filing_sections(filing.form, clean_text)
                if filing.form in {"10-K", "10-Q"}
                else {}
            )
            parent_text = clean_text[:max_parent_chars]
            parent_hash = compute_document_text_hash(
                source="sec",
                doc_type=filing.form,
                text=parent_text,
                accession_no=filing.accession_no,
                section="root",
                symbol=filing.symbol,
            )

            with session_scope(session_factory) as session:
                parents_upserted += upsert_documents(
                    session,
                    [
                        DocumentRecord(
                            source="sec",
                            doc_type=filing.form,  # type: ignore[arg-type]
                            symbol=filing.symbol,
                            cik=filing.cik,
                            accession_no=filing.accession_no,
                            url=url,
                            title=filing.title,
                            available_at=filing.available_at,
                            text=parent_text,
                            text_hash=parent_hash,
                            section=None,
                            parent_id=None,
                        )
                    ],
                )
                parent_id = session.scalar(
                    select(Document.id).where(Document.text_hash == parent_hash)
                )
                if parent_id is not None and sections:
                    child_records: list[DocumentRecord] = []
                    for sec_name, sec_text in sections.items():
                        sec_hash = compute_document_text_hash(
                            source="sec",
                            doc_type=filing.form,
                            text=sec_text,
                            accession_no=filing.accession_no,
                            section=sec_name,
                            symbol=filing.symbol,
                        )
                        child_records.append(
                            DocumentRecord(
                                source="sec",
                                doc_type=filing.form,  # type: ignore[arg-type]
                                symbol=filing.symbol,
                                cik=filing.cik,
                                accession_no=filing.accession_no,
                                url=url,
                                title=f"{filing.title} - {sec_name}",
                                available_at=filing.available_at,
                                text=sec_text,
                                text_hash=sec_hash,
                                section=sec_name,
                                parent_id=int(parent_id),
                            )
                        )
                    children_upserted += upsert_documents(session, child_records)
        except Exception as exc:
            errors += 1
            logger.warning(
                "sec_filing_ingest_failed",
                symbol=filing.symbol,
                form=filing.form,
                accession_no=filing.accession_no,
                error=str(exc),
            )

    return SecIngestSummary(
        symbols_processed=1,
        filings_seen=len(filings),
        parent_docs_upserted=parents_upserted,
        child_sections_upserted=children_upserted,
        errors=errors,
    )


def ingest_universe_filings(
    engine: Engine,
    settings: LLMSettings,
    *,
    symbols: Sequence[str] | None = None,
    start: date = date(2016, 1, 1),
    end: date | None = None,
    form_types: Sequence[str] = ("8-K", "10-K", "10-Q"),
    max_filings_per_type: int | None = None,
    sec_client: SecEdgarClient | None = None,
) -> SecIngestSummary:
    """Ingest SEC filings for all requested universe symbols that have a CIK in ``securities``."""
    resolved_end = end or datetime.now(UTC).date()
    session_factory = create_session_factory(engine)
    with session_scope(session_factory) as session:
        stmt = select(Security.symbol, Security.cik).where(Security.cik.is_not(None))
        if symbols:
            norm_syms = [s.strip().upper() for s in symbols if s.strip()]
            stmt = stmt.where(Security.symbol.in_(norm_syms))
        stmt = stmt.order_by(Security.symbol)
        targets = [(str(r[0]), str(r[1])) for r in session.execute(stmt).all() if r[1]]

    client = sec_client or SecEdgarClient(
        settings.sec_user_agent,
        max_requests_per_sec=settings.llm_sec_rate_limit_per_sec,
    )
    owns = sec_client is None
    total_filings = 0
    total_parents = 0
    total_children = 0
    total_errors = 0
    try:
        for sym, cik in targets:
            res = ingest_company_filings(
                engine,
                client,
                symbol=sym,
                cik=cik,
                start=start,
                end=resolved_end,
                form_types=form_types,
                max_filings_per_type=max_filings_per_type,
            )
            total_filings += res.filings_seen
            total_parents += res.parent_docs_upserted
            total_children += res.child_sections_upserted
            total_errors += res.errors
            logger.info(
                "sec_symbol_ingested",
                symbol=sym,
                filings=res.filings_seen,
                parents=res.parent_docs_upserted,
                children=res.child_sections_upserted,
                errors=res.errors,
            )
    finally:
        if owns:
            client.close()

    return SecIngestSummary(
        symbols_processed=len(targets),
        filings_seen=total_filings,
        parent_docs_upserted=total_parents,
        child_sections_upserted=total_children,
        errors=total_errors,
    )
