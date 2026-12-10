"""Stratified document sampler for gold evaluation labelling.

Samples ~100 SEC 8-K earnings releases and ~200 news articles from TimescaleDB stratified
by GICS sector and calendar year, writing staging JSONL files ready for the Streamlit
labelling tool (``services/dashboard/src/dashboard/label_tool.py``).

Usage:
    uv run python scripts/sample_gold_eval.py --n-earnings 100 --n-news 200
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy import select

from common.db import create_db_engine, create_session_factory, session_scope
from common.models import Document, Security
from llm.settings import LLMSettings


def _stratified_sample(
    rows: list[dict[str, Any]],
    *,
    target_n: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    import random

    rng = random.Random(seed)
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[(str(r["sector"]), int(r["year"]))].append(r)

    for b in buckets.values():
        rng.shuffle(b)

    keys = sorted(buckets.keys())
    selected: list[dict[str, Any]] = []
    while len(selected) < target_n and keys:
        next_keys: list[tuple[str, int]] = []
        for k in keys:
            if len(selected) >= target_n:
                break
            if buckets[k]:
                selected.append(buckets[k].pop())
                if buckets[k]:
                    next_keys.append(k)
        keys = next_keys
    return selected


def sample_candidates(
    *,
    output_dir: Path = Path("eval/gold"),
    n_earnings: int = 100,
    n_news: int = 200,
    seed: int = 42,
) -> tuple[int, int]:
    """Query ``documents`` + ``securities`` and write stratified candidate JSONL files."""
    settings = LLMSettings()
    engine = create_db_engine(settings)
    sf = create_session_factory(engine)
    output_dir.mkdir(parents=True, exist_ok=True)

    with session_scope(sf) as session:
        sec_map = {
            str(sym).upper(): str(sec or "Unknown")
            for sym, sec in session.execute(select(Security.symbol, Security.sector)).all()
        }
        docs_8k = session.scalars(
            select(Document).where(Document.source == "sec", Document.doc_type == "8-K")
        ).all()
        docs_news = session.scalars(
            select(Document).where(Document.source == "news", Document.doc_type == "news")
        ).all()

        earn_rows = [
            {
                "id": f"sec_{d.id}",
                "document_id": int(d.id),
                "schema_name": "EarningsRelease",
                "symbol": (d.symbol or "UNKNOWN").upper(),
                "sector": sec_map.get((d.symbol or "").upper(), "Unknown"),
                "year": d.available_at.year,
                "available_at": d.available_at.isoformat(),
                "title": d.title or "",
                "text": d.text[:6000],
            }
            for d in docs_8k
        ]
        news_rows = [
            {
                "id": f"news_{d.id}",
                "document_id": int(d.id),
                "schema_name": "NewsEvent",
                "symbol": (d.symbol or "UNKNOWN").upper(),
                "sector": sec_map.get((d.symbol or "").upper(), "Unknown"),
                "year": d.available_at.year,
                "available_at": d.available_at.isoformat(),
                "title": d.title or "",
                "text": d.text[:3000],
            }
            for d in docs_news
        ]
    engine.dispose()

    earn_sample = _stratified_sample(earn_rows, target_n=n_earnings, seed=seed)
    news_sample = _stratified_sample(news_rows, target_n=n_news, seed=seed)

    earn_out = output_dir / "candidates_earnings.jsonl"
    news_out = output_dir / "candidates_news.jsonl"
    earn_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in earn_sample)
        + ("\n" if earn_sample else ""),
        encoding="utf-8",
    )
    news_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in news_sample)
        + ("\n" if news_sample else ""),
        encoding="utf-8",
    )
    return len(earn_sample), len(news_sample)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Sample stratified documents for gold eval.")
    parser.add_argument("--output-dir", type=str, default="eval/gold")
    parser.add_argument("--n-earnings", type=int, default=100)
    parser.add_argument("--n-news", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    n_e, n_n = sample_candidates(
        output_dir=Path(args.output_dir),
        n_earnings=args.n_earnings,
        n_news=args.n_news,
        seed=args.seed,
    )
    print(f"Sampled {n_e} earnings candidates and {n_n} news candidates into {args.output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
