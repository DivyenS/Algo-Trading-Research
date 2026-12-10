"""Point-in-time S&P 500 membership, ticker alias disambiguation, and SEC SIC sector mapping.

Shared across ``ingestion``, ``engine``, and ``llm``:
- Refreshes historical S&P 500 membership (``fja05680/sp500`` updated CSV + live Wikipedia
  ``#constituents`` snapshot for 2025-2026 changes).
- Disambiguates 1:1 ticker renames (``canonical_renames``, ``stitched_renames``) and reused
  tickers (``reused_tickers``) from ``config/sp500_aliases.yaml`` so no constituent's history
  is lost or merged with an unrelated company.
- Resolves official SEC EDGAR CIKs and 4-digit SIC codes (rate-limited <= 8 req/s with
  ``SEC_USER_AGENT`` and disk caching) into the GICS-like 11-sector map in
  ``config/sic_sectors.yaml`` (unmapped -> ``"Unknown"``).
"""

from __future__ import annotations

import bisect
import csv
import io
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx

from common.config import load_yaml_config
from common.logging import get_logger
from common.time_utils import to_ny, utc_now

logger = get_logger("common.sp500")

HANSHOF_SP500_RAW_URL = (
    "https://raw.githubusercontent.com/hanshof/sp500_constituents/"
    "main/sp_500_historical_components.csv"
)
FJA_SP500_UPDATED_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)
WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANY_TICKERS_EXCHANGE_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
SEC_SUBMISSIONS_URL_TMPL = "https://data.sec.gov/submissions/CIK{cik}.json"


def normalize_sp500_ticker(raw: str) -> str:
    """Normalize a constituent ticker for Alpaca (e.g. ``BRK-B`` -> ``BRK.B``, strip notes)."""
    cleaned = re.sub(r"\s*\(.*?\)", "", raw).strip().upper()
    return cleaned.replace("-", ".")


def _parse_opt_date(val: Any) -> date | None:
    if val is None or val == "":
        return None
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val).strip()[:10])


@dataclass(frozen=True, slots=True)
class StitchedRename:
    """Verified 1:1 ticker rename whose Alpaca raw bars are split across a cutover date."""

    old_symbol: str
    canonical_symbol: str
    cutover_date: date
    note: str = ""


@dataclass(frozen=True, slots=True)
class ReusedTickerRule:
    """Disambiguation rule for a ticker symbol reused by two unrelated companies."""

    symbol: str
    entity_end: date | None = None
    pre_entity_symbol: str | None = None
    new_entity_start: date | None = None
    drop_bars_after: date | None = None
    drop_bars_before: date | None = None
    note: str = ""


@dataclass(frozen=True)
class SP500AliasConfig:
    """Loaded ticker alias and reused-symbol rules from ``config/sp500_aliases.yaml``."""

    canonical_renames: dict[str, str]
    stitched_renames: tuple[StitchedRename, ...]
    reused_tickers: dict[str, ReusedTickerRule]
    historical_ciks: dict[str, str]

    @classmethod
    def empty(cls) -> SP500AliasConfig:
        """Return an empty no-op alias configuration."""
        return cls(
            canonical_renames={},
            stitched_renames=(),
            reused_tickers={},
            historical_ciks={},
        )

    @classmethod
    def from_yaml(
        cls,
        filename: str = "sp500_aliases.yaml",
        *,
        historical_ciks_filename: str | None = "sp500_historical_ciks.yaml",
    ) -> SP500AliasConfig:
        """Load alias rules from ``config/sp500_aliases.yaml`` (+ optional historical CIKs)."""
        raw = load_yaml_config(filename)
        canonical = {
            normalize_sp500_ticker(str(k)): normalize_sp500_ticker(str(v))
            for k, v in (raw.get("canonical_renames") or {}).items()
        }
        stitched_list: list[StitchedRename] = []
        for item in raw.get("stitched_renames") or []:
            cut = _parse_opt_date(item["cutover_date"])
            if cut is None:
                raise ValueError(f"Missing cutover_date in stitched_renames entry: {item}")
            stitched_list.append(
                StitchedRename(
                    old_symbol=normalize_sp500_ticker(str(item["old_symbol"])),
                    canonical_symbol=normalize_sp500_ticker(str(item["canonical_symbol"])),
                    cutover_date=cut,
                    note=str(item.get("note", "")),
                )
            )
        reused: dict[str, ReusedTickerRule] = {}
        for sym_raw, rule in (raw.get("reused_tickers") or {}).items():
            sym = normalize_sp500_ticker(str(sym_raw))
            pre_raw = rule.get("pre_entity_symbol")
            reused[sym] = ReusedTickerRule(
                symbol=sym,
                entity_end=_parse_opt_date(rule.get("entity_end")),
                pre_entity_symbol=str(pre_raw).strip().upper() if pre_raw else None,
                new_entity_start=_parse_opt_date(rule.get("new_entity_start")),
                drop_bars_after=_parse_opt_date(rule.get("drop_bars_after")),
                drop_bars_before=_parse_opt_date(rule.get("drop_bars_before")),
                note=str(rule.get("note", "")),
            )

        hist_ciks: dict[str, str] = {}
        if historical_ciks_filename:
            try:
                hist_raw = load_yaml_config(historical_ciks_filename)
                for sym_raw, meta in (hist_raw.get("historical_ciks") or {}).items():
                    cik_val = meta["cik"] if isinstance(meta, Mapping) else meta
                    if cik_val:
                        hist_ciks[str(sym_raw).strip().upper()] = str(cik_val).strip().zfill(10)
            except FileNotFoundError:
                pass

        return cls(
            canonical_renames=canonical,
            stitched_renames=tuple(stitched_list),
            reused_tickers=reused,
            historical_ciks=hist_ciks,
        )

    def resolve_membership_symbol(self, raw_symbol: str, snap_date: date) -> str:
        """Resolve a raw CSV ticker on ``snap_date`` to its canonical entity symbol."""
        sym = normalize_sp500_ticker(raw_symbol)
        if not sym:
            return ""
        rule = self.reused_tickers.get(sym)
        if (
            rule is not None
            and rule.pre_entity_symbol
            and rule.entity_end is not None
            and snap_date <= rule.entity_end
        ):
            return rule.pre_entity_symbol
        for st in self.stitched_renames:
            if st.old_symbol == sym:
                return st.canonical_symbol
        return self.canonical_renames.get(sym, sym)

    def filter_bar_date(self, canonical_symbol: str, bar_date: date) -> bool:
        """Return True iff a bar for ``canonical_symbol`` on ``bar_date`` belongs to this entity."""
        sym = canonical_symbol.strip().upper()
        rule = self.reused_tickers.get(sym)
        if rule is None:
            return True
        if rule.drop_bars_after is not None and bar_date > rule.drop_bars_after:
            return False
        return not (rule.drop_bars_before is not None and bar_date < rule.drop_bars_before)

    def stitched_sources_for(self, canonical_symbol: str) -> list[StitchedRename]:
        """Return ``StitchedRename`` entries feeding pre-cutover bars into ``canonical_symbol``."""
        sym = canonical_symbol.strip().upper()
        return [st for st in self.stitched_renames if st.canonical_symbol == sym]

    def reverse_aliases_for(self, canonical_symbol: str) -> list[str]:
        """Return historical aliases mapped into ``canonical_symbol`` (for CIK/filing lookups)."""
        sym = canonical_symbol.strip().upper()
        out = [old for old, canon in self.canonical_renames.items() if canon == sym]
        out.extend(st.old_symbol for st in self.stitched_renames if st.canonical_symbol == sym)
        return sorted(set(out))


@dataclass(frozen=True)
class SP500Membership:
    """Point-in-time S&P 500 constituent membership table."""

    snapshot_dates: tuple[date, ...]
    members_by_snapshot: tuple[frozenset[str], ...]

    @classmethod
    def from_csv(
        cls,
        path: Path,
        *,
        alias_config: SP500AliasConfig | None = None,
    ) -> SP500Membership:
        """Parse ``sp_500_historical_components.csv`` (columns: ``date, tickers``)."""
        rows: dict[date, frozenset[str]] = {}
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = set(reader.fieldnames or [])
            if not {"date", "tickers"}.issubset(fieldnames):
                raise ValueError(
                    f"Expected columns ['date', 'tickers'] in {path}, got {list(fieldnames)}"
                )
            for row in reader:
                d_raw = str(row["date"]).strip()
                if not d_raw:
                    continue
                d = date.fromisoformat(d_raw[:10])
                t_raw = str(row["tickers"] or "")
                syms_set: set[str] = set()
                for tok in t_raw.split(","):
                    if not tok or not tok.strip():
                        continue
                    resolved = (
                        alias_config.resolve_membership_symbol(tok, d)
                        if alias_config is not None
                        else normalize_sp500_ticker(tok)
                    )
                    if resolved:
                        syms_set.add(resolved)
                rows[d] = frozenset(syms_set)

        ordered_dates = tuple(sorted(rows))
        ordered_members = tuple(rows[d] for d in ordered_dates)
        return cls(snapshot_dates=ordered_dates, members_by_snapshot=ordered_members)

    def latest_snapshot_date(self) -> date:
        """Return the most recent membership snapshot date."""
        if not self.snapshot_dates:
            raise ValueError("SP500Membership contains no snapshots")
        return self.snapshot_dates[-1]

    def current_members(self) -> frozenset[str]:
        """Return constituents as of the latest membership snapshot."""
        if not self.members_by_snapshot:
            return frozenset()
        return self.members_by_snapshot[-1]

    def members_as_of(self, as_of: date) -> frozenset[str]:
        """Return active S&P 500 constituents as of ``as_of`` (``snapshot <= as_of``)."""
        idx = bisect.bisect_right(self.snapshot_dates, as_of) - 1
        if idx < 0:
            return frozenset()
        return self.members_by_snapshot[idx]

    def all_tickers_between(self, start: date, end: date) -> list[str]:
        """Return sorted unique tickers appearing in membership over ``[start, end]``."""
        tickers: set[str] = set(self.members_as_of(start))
        for snap_d, syms in zip(self.snapshot_dates, self.members_by_snapshot, strict=True):
            if start <= snap_d <= end:
                tickers.update(syms)
        return sorted(tickers)

    def ticker_membership_spans(self, start: date, end: date) -> dict[str, tuple[date, date]]:
        """Return ``{symbol: (first_seen, last_seen)}`` across snapshots in ``[start, end]``."""
        spans: dict[str, tuple[date, date]] = {}
        initial = self.members_as_of(start)
        for sym in initial:
            spans[sym] = (start, start)

        for snap_d, syms in zip(self.snapshot_dates, self.members_by_snapshot, strict=True):
            if start <= snap_d <= end:
                for sym in syms:
                    if sym not in spans:
                        spans[sym] = (snap_d, snap_d)
                    else:
                        spans[sym] = (spans[sym][0], snap_d)
        return spans

    def membership_intervals(self, start: date, end: date) -> list[tuple[str, date, date | None]]:
        """Compute contiguous ``(symbol, start_date, end_date)`` intervals over ``[start, end]``.

        Handles stocks that exit and later re-enter the index. Active constituents at the final
        snapshot receive ``end_date = None``.
        """
        timeline: list[tuple[date, frozenset[str]]] = [(start, self.members_as_of(start))]
        for snap_d, syms in zip(self.snapshot_dates, self.members_by_snapshot, strict=True):
            if start < snap_d <= end:
                timeline.append((snap_d, syms))

        active_since: dict[str, date] = {sym: start for sym in timeline[0][1]}
        intervals: list[tuple[str, date, date | None]] = []

        for snap_d, syms in timeline[1:]:
            prev_active = set(active_since.keys())
            removed = prev_active - syms
            added = syms - prev_active
            for sym in sorted(removed):
                intervals.append((sym, active_since.pop(sym), snap_d))
            for sym in sorted(added):
                active_since[sym] = snap_d

        for sym in sorted(active_since):
            intervals.append((sym, active_since[sym], None))

        intervals.sort(key=lambda x: (x[0], x[1]))
        return intervals


@dataclass(frozen=True, slots=True)
class WikipediaConstituent:
    """Single row parsed from Wikipedia's S&P 500 ``#constituents`` table."""

    symbol: str
    security: str
    gics_sector: str
    cik: str
    date_added: str = ""


class _WikiConstituentsParser(HTMLParser):
    """Stdlib HTMLParser for Wikipedia's ``<table id="constituents">``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self.rows: list[list[str]] = []
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "table" and attr_map.get("id") == "constituents":
            self._in_table = True
        elif self._in_table and tag == "tr":
            self._in_row = True
            self._cur_row = []
        elif self._in_row and tag in ("td", "th"):
            self._in_cell = True
            self._cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        if self._in_table and tag == "table":
            self._in_table = False
        elif self._in_row and tag == "tr":
            self._in_row = False
            if self._cur_row:
                self.rows.append(self._cur_row)
        elif self._in_cell and tag in ("td", "th"):
            self._in_cell = False
            self._cur_row.append(" ".join("".join(self._cur_cell).split()))

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_cell.append(data)


def parse_wikipedia_constituents_html(html_text: str) -> list[WikipediaConstituent]:
    """Parse ``#constituents`` from Wikipedia's List of S&P 500 companies page."""
    parser = _WikiConstituentsParser()
    parser.feed(html_text)
    parser.close()
    if len(parser.rows) < 2:
        return []

    header = [h.lower() for h in parser.rows[0]]

    def _idx(substr: str, fallback: int) -> int:
        for i, h in enumerate(header):
            if substr in h:
                return i
        return fallback

    sym_i = _idx("symbol", 0)
    sec_i = _idx("security", 1)
    gics_i = _idx("gics sector", 2)
    added_i = _idx("date added", 5)
    cik_i = _idx("cik", 6)

    out: list[WikipediaConstituent] = []
    for row in parser.rows[1:]:
        if len(row) <= max(sym_i, sec_i, cik_i):
            continue
        sym = normalize_sp500_ticker(row[sym_i])
        if not sym:
            continue
        cik_raw = re.sub(r"\D", "", row[cik_i])
        cik = cik_raw.zfill(10) if cik_raw else ""
        gics = row[gics_i] if gics_i < len(row) else ""
        added = row[added_i] if added_i < len(row) else ""
        out.append(
            WikipediaConstituent(
                symbol=sym,
                security=row[sec_i],
                gics_sector=gics,
                cik=cik,
                date_added=added,
            )
        )
    return out


def fetch_wikipedia_constituents(
    *,
    sec_user_agent: str,
    cache_path: Path | None = None,
    force: bool = False,
    http_client: httpx.Client | None = None,
) -> list[WikipediaConstituent]:
    """Fetch (or read cached) current S&P 500 constituents from Wikipedia."""
    if cache_path is not None and not force and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return [WikipediaConstituent(**row) for row in cached]

    own_client = http_client is None
    client = http_client or httpx.Client(
        headers={"User-Agent": sec_user_agent}, timeout=30.0, follow_redirects=True
    )
    try:
        resp = client.get(WIKIPEDIA_SP500_URL)
        resp.raise_for_status()
        constituents = parse_wikipedia_constituents_html(resp.text)
    finally:
        if own_client:
            client.close()

    if cache_path is not None and constituents:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps([asdict(c) for c in constituents], indent=2), encoding="utf-8"
        )
    return constituents


def refresh_sp500_membership_csv(
    data_dir: Path,
    *,
    sec_user_agent: str,
    force: bool = False,
    as_of: date | None = None,
    http_client: httpx.Client | None = None,
) -> tuple[Path, list[WikipediaConstituent]]:
    """Refresh ``sp_500_historical_components.csv`` through 2025-2026 changes.

    Downloads the updated ``fja05680/sp500`` historical CSV (with fallback to ``hanshof``)
    and appends a snapshot for ``as_of`` (default today NY) from Wikipedia's live
    ``#constituents`` table whenever the constituent set differs from the last snapshot.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "sp_500_historical_components.csv"
    wiki_cache = data_dir / "wikipedia_constituents.json"
    snap_date = as_of or to_ny(utc_now()).date()

    own_client = http_client is None
    client = http_client or httpx.Client(
        headers={"User-Agent": sec_user_agent}, timeout=60.0, follow_redirects=True
    )
    try:
        wiki_rows = fetch_wikipedia_constituents(
            sec_user_agent=sec_user_agent,
            cache_path=wiki_cache,
            force=force,
            http_client=client,
        )

        if not force and csv_path.is_file() and csv_path.stat().st_size > 0:
            existing = SP500Membership.from_csv(csv_path)
            if existing.snapshot_dates and existing.snapshot_dates[-1] >= date(2026, 8, 1):
                return csv_path, wiki_rows

        csv_text = ""
        for url in (FJA_SP500_UPDATED_URL, HANSHOF_SP500_RAW_URL):
            try:
                resp = client.get(url)
                resp.raise_for_status()
                csv_text = resp.text
                logger.info("sp500_csv_downloaded", url=url, bytes=len(csv_text))
                break
            except Exception as exc:
                logger.warning("sp500_csv_download_failed", url=url, error=str(exc))

        if not csv_text:
            if csv_path.is_file():
                return csv_path, wiki_rows
            raise RuntimeError("Failed to download historical S&P 500 membership CSV")
    finally:
        if own_client:
            client.close()

    rows_by_date: dict[date, list[str]] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        d_raw = str(row.get("date") or "").strip()
        if not d_raw:
            continue
        d = date.fromisoformat(d_raw[:10])
        toks = sorted(
            {
                normalize_sp500_ticker(tok)
                for tok in str(row.get("tickers") or "").split(",")
                if tok and tok.strip()
            }
        )
        if toks:
            rows_by_date[d] = toks

    if wiki_rows:
        wiki_syms = sorted({c.symbol for c in wiki_rows if c.symbol})
        latest_d = max(rows_by_date) if rows_by_date else None
        if latest_d is None or (
            snap_date > latest_d and set(wiki_syms) != set(rows_by_date[latest_d])
        ):
            rows_by_date[snap_date] = wiki_syms

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["date", "tickers"])
    for d in sorted(rows_by_date):
        writer.writerow([d.isoformat(), ",".join(rows_by_date[d])])
    csv_path.write_text(buf.getvalue(), encoding="utf-8")

    logger.info(
        "sp500_membership_refreshed",
        path=str(csv_path),
        snapshots=len(rows_by_date),
        latest_snapshot=max(rows_by_date).isoformat() if rows_by_date else None,
        latest_members=len(rows_by_date[max(rows_by_date)]) if rows_by_date else 0,
    )
    return csv_path, wiki_rows


@dataclass(frozen=True)
class SicSectorMapper:
    """Maps 4-digit SEC EDGAR SIC codes to the platform's 11 GICS-like sectors."""

    exact_sic: dict[int, str]
    ranges: tuple[tuple[int, int, str], ...]
    sector_etfs: dict[str, str]
    default_sector: str = "Unknown"

    @classmethod
    def from_yaml(cls, filename: str = "sic_sectors.yaml") -> SicSectorMapper:
        """Load the SEC SIC -> sector mapping from ``config/sic_sectors.yaml``."""
        raw = load_yaml_config(filename)
        exact = {int(k): str(v).strip() for k, v in (raw.get("exact_sic") or {}).items()}
        ranges = tuple(
            (int(r["start"]), int(r["end"]), str(r["sector"]).strip())
            for r in (raw.get("ranges") or [])
        )
        sector_etfs = {
            str(k).strip(): str(v).strip().upper()
            for k, v in (raw.get("sector_etfs") or {}).items()
        }
        default = str(raw.get("default_sector", "Unknown")).strip() or "Unknown"
        return cls(
            exact_sic=exact,
            ranges=ranges,
            sector_etfs=sector_etfs,
            default_sector=default,
        )

    def map_sic(self, sic: int | str | None) -> str:
        """Return the mapped GICS-like sector for a 4-digit SIC code, or ``default_sector``."""
        if sic is None or sic == "":
            return self.default_sector
        try:
            code = int(str(sic).strip())
        except ValueError:
            return self.default_sector
        if code in self.exact_sic:
            return self.exact_sic[code]
        for start_code, end_code, sector in self.ranges:
            if start_code <= code <= end_code:
                return sector
        return self.default_sector

    def sector_etf_for(self, sector: str) -> str | None:
        """Return the sector ETF ticker for ``sector``, or None if unmapped."""
        return self.sector_etfs.get(sector)


@dataclass(frozen=True, slots=True)
class ResolvedSecurityMeta:
    """SEC EDGAR CIK + SIC-derived sector metadata for a single canonical symbol."""

    symbol: str
    name: str
    cik: str | None
    sic: str | None
    sic_description: str | None
    sector: str
    exchange: str | None
    source: str


def _fetch_json_cached(
    client: httpx.Client,
    url: str,
    cache_file: Path,
    *,
    throttle_fn: Callable[[], None],
    force: bool = False,
) -> dict[str, Any] | None:
    if not force and cache_file.is_file():
        return dict(json.loads(cache_file.read_text(encoding="utf-8")))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        throttle_fn()
        resp = client.get(url)
        if resp.status_code == 200:
            payload: dict[str, Any] = resp.json()
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
            return payload
        if resp.status_code == 404:
            return None
        if resp.status_code in {429, 500, 502, 503, 504}:
            time.sleep(min(2.0**attempt, 8.0))
            continue
        resp.raise_for_status()
    return None


def resolve_sp500_ciks_and_sectors(
    symbols: Sequence[str],
    *,
    alias_config: SP500AliasConfig,
    sic_mapper: SicSectorMapper,
    sec_user_agent: str,
    cache_dir: Path = Path(".cache/sec"),
    wiki_constituents: Sequence[WikipediaConstituent] = (),
    max_rps: float = 8.0,
    force_refresh: bool = False,
    http_client: httpx.Client | None = None,
) -> dict[str, ResolvedSecurityMeta]:
    """Resolve CIKs and SEC SIC sectors for ``symbols`` using free SEC EDGAR endpoints.

    Rate-limited to ``<= 8 req/s`` with ``SEC_USER_AGENT`` (rate-limit rule). Caches
    ``company_tickers.json``, ``company_tickers_exchange.json``, per-CIK
    ``submissions/CIK##########.json``, and the consolidated ``sp500_cik_sic.json`` on disk.
    Unmapped symbols receive ``sector = sic_mapper.default_sector`` (``"Unknown"``).
    """
    if max_rps <= 0 or max_rps > 10.0:
        raise ValueError("SEC EDGAR max_rps must be in (0, 10]")
    min_interval = 1.0 / float(max_rps)
    last_call = [0.0]

    def _throttle() -> None:
        now = time.monotonic()
        wait = min_interval - (now - last_call[0])
        if wait > 0:
            time.sleep(wait)
        last_call[0] = time.monotonic()

    cache_dir.mkdir(parents=True, exist_ok=True)
    submissions_dir = cache_dir / "submissions"
    submissions_dir.mkdir(parents=True, exist_ok=True)
    summary_cache = cache_dir / "sp500_cik_sic.json"

    cached_meta: dict[str, ResolvedSecurityMeta] = {}
    if not force_refresh and summary_cache.is_file():
        raw_summary = json.loads(summary_cache.read_text(encoding="utf-8"))
        for sym, row in raw_summary.items():
            # Always re-apply current SicSectorMapper rules to cached SIC codes!
            sic_val = row.get("sic")
            cached_meta[str(sym)] = ResolvedSecurityMeta(
                symbol=str(sym),
                name=str(row.get("name") or ""),
                cik=row.get("cik"),
                sic=sic_val,
                sic_description=row.get("sic_description"),
                sector=sic_mapper.map_sic(sic_val),
                exchange=row.get("exchange"),
                source=str(row.get("source") or "cache"),
            )

    norm_symbols = sorted({s.strip().upper() for s in symbols if s.strip()})
    need_fetch = [s for s in norm_symbols if s not in cached_meta or force_refresh]
    if not need_fetch:
        return {s: cached_meta[s] for s in norm_symbols}

    own_client = http_client is None
    client = http_client or httpx.Client(
        headers={"User-Agent": sec_user_agent, "Accept": "application/json"},
        timeout=30.0,
        follow_redirects=True,
    )
    try:
        # Build ticker -> (cik, name, exchange) lookup from SEC official files + Wiki + config
        ticker_to_cik: dict[str, str] = {}
        ticker_to_name: dict[str, str] = {}
        ticker_to_exch: dict[str, str] = {}

        ct_json = _fetch_json_cached(
            client,
            SEC_COMPANY_TICKERS_URL,
            cache_dir / "company_tickers.json",
            throttle_fn=_throttle,
            force=force_refresh,
        )
        if ct_json:
            for item in ct_json.values():
                t = normalize_sp500_ticker(str(item.get("ticker") or ""))
                cik_raw = str(item.get("cik_str") or "").strip()
                if t and cik_raw.isdigit():
                    ticker_to_cik[t] = cik_raw.zfill(10)
                    ticker_to_name[t] = str(item.get("title") or "")

        ex_json = _fetch_json_cached(
            client,
            SEC_COMPANY_TICKERS_EXCHANGE_URL,
            cache_dir / "company_tickers_exchange.json",
            throttle_fn=_throttle,
            force=force_refresh,
        )
        if ex_json and "fields" in ex_json and "data" in ex_json:
            fields = list(ex_json["fields"])
            if {"ticker", "cik"}.issubset(fields):
                t_i = fields.index("ticker")
                c_i = fields.index("cik")
                n_i = fields.index("name") if "name" in fields else -1
                e_i = fields.index("exchange") if "exchange" in fields else -1
                for row in ex_json["data"]:
                    t = normalize_sp500_ticker(str(row[t_i] or ""))
                    if not t or row[c_i] is None:
                        continue
                    cik_str = str(row[c_i]).strip().zfill(10)
                    ticker_to_cik.setdefault(t, cik_str)
                    if n_i >= 0 and row[n_i]:
                        ticker_to_name.setdefault(t, str(row[n_i]))
                    if e_i >= 0 and row[e_i]:
                        ticker_to_exch.setdefault(t, str(row[e_i]))

        for wc in wiki_constituents:
            canon = alias_config.canonical_renames.get(wc.symbol, wc.symbol)
            if wc.cik:
                ticker_to_cik[canon] = wc.cik.zfill(10)
                ticker_to_cik.setdefault(wc.symbol, wc.cik.zfill(10))
            if wc.security:
                ticker_to_name.setdefault(canon, wc.security)

        for sym_k, cik_v in alias_config.historical_ciks.items():
            ticker_to_cik.setdefault(sym_k, cik_v.zfill(10))

        # Fetch cached SEC submissions JSON per symbol to read official 4-digit SIC
        for sym in need_fetch:
            cik = ticker_to_cik.get(sym)
            source = "sec_submissions"
            if cik is None:
                for old_sym in alias_config.reverse_aliases_for(sym):
                    if old_sym in ticker_to_cik:
                        cik = ticker_to_cik[old_sym]
                        break
            if cik is None:
                cached_meta[sym] = ResolvedSecurityMeta(
                    symbol=sym,
                    name=ticker_to_name.get(sym, ""),
                    cik=None,
                    sic=None,
                    sic_description=None,
                    sector=sic_mapper.default_sector,
                    exchange=ticker_to_exch.get(sym),
                    source="unmapped",
                )
                continue

            sub_file = submissions_dir / f"CIK{cik}.json"
            sub = _fetch_json_cached(
                client,
                SEC_SUBMISSIONS_URL_TMPL.format(cik=cik),
                sub_file,
                throttle_fn=_throttle,
                force=force_refresh,
            )
            if sub is None:
                cached_meta[sym] = ResolvedSecurityMeta(
                    symbol=sym,
                    name=ticker_to_name.get(sym, ""),
                    cik=cik,
                    sic=None,
                    sic_description=None,
                    sector=sic_mapper.default_sector,
                    exchange=ticker_to_exch.get(sym),
                    source="sec_missing_submission",
                )
                continue

            sic_raw = str(sub.get("sic") or "").strip() or None
            sic_desc = str(sub.get("sicDescription") or "").strip() or None
            sec_name = str(sub.get("name") or ticker_to_name.get(sym, "")).strip()
            exchanges = sub.get("exchanges") or []
            exch = str(exchanges[0]) if exchanges and exchanges[0] else ticker_to_exch.get(sym)
            sector = sic_mapper.map_sic(sic_raw)
            cached_meta[sym] = ResolvedSecurityMeta(
                symbol=sym,
                name=sec_name,
                cik=cik,
                sic=sic_raw,
                sic_description=sic_desc,
                sector=sector,
                exchange=exch,
                source=source if sic_raw else "sec_no_sic",
            )
    finally:
        if own_client:
            client.close()

    summary_cache.write_text(
        json.dumps({k: asdict(v) for k, v in sorted(cached_meta.items())}, indent=2),
        encoding="utf-8",
    )
    return {s: cached_meta[s] for s in norm_symbols}
