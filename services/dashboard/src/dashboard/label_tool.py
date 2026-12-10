"""Standalone Streamlit gold-set labelling tool.

Launch:
    uv run streamlit run services/dashboard/src/dashboard/label_tool.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def render_labelling_page() -> None:
    """Render the interactive gold-set labelling workflow."""
    st.set_page_config(page_title="Gold Evaluation Labeller", layout="wide")
    st.title("Gold Evaluation Labelling Tool")
    st.caption(
        "Labels saved here write to eval/gold/earnings_releases.jsonl or eval/gold/news.jsonl. "
        "no-weakening rule: once finalised, never alter gold labels to inflate model scores."
    )

    dataset = st.sidebar.radio("Dataset", ["EarningsRelease", "NewsEvent"])
    gold_dir = Path("eval/gold")
    cand_path = (
        gold_dir / "candidates_earnings.jsonl"
        if dataset == "EarningsRelease"
        else gold_dir / "candidates_news.jsonl"
    )
    out_path = (
        gold_dir / "earnings_releases.jsonl"
        if dataset == "EarningsRelease"
        else gold_dir / "news.jsonl"
    )

    candidates = _load_jsonl(cand_path)
    existing = _load_jsonl(out_path)
    done_ids = {str(r["id"]) for r in existing}
    remaining = [c for c in candidates if str(c["id"]) not in done_ids]

    st.sidebar.metric("Labelled", len(existing))
    st.sidebar.metric("Remaining", len(remaining))

    if not remaining:
        st.info(
            f"No unlabelled candidates found in `{cand_path}`. "
            "Run `uv run python scripts/sample_gold_eval.py` first."
        )
        return

    item = remaining[0]
    st.subheader(f"{item['symbol']} | {item.get('sector', '')} | {item['available_at']}")
    st.text_area("Document Text", value=item["text"], height=300, disabled=True)

    with st.form("gold_form", clear_on_submit=True):
        if dataset == "EarningsRelease":
            guidance = st.selectbox(
                "guidance_direction", ["raised", "maintained", "lowered", "withdrawn", "none"]
            )
            rev_vs = st.selectbox("revenue_vs_prior_guidance", ["above", "in_line", "below", "n/a"])
            eps_vs = st.selectbox("eps_vs_prior_guidance", ["above", "in_line", "below", "n/a"])
            tone = st.slider("tone", -1.0, 1.0, 0.0, 0.05)
            gold_payload: dict[str, Any] = {
                "guidance_direction": guidance,
                "revenue_vs_prior_guidance": rev_vs,
                "eps_vs_prior_guidance": eps_vs,
                "tone": float(tone),
            }
        else:
            event_type = st.selectbox(
                "event_type",
                [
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
                ],
            )
            sentiment = st.slider("sentiment", -1.0, 1.0, 0.0, 0.05)
            is_new = st.checkbox("is_new_information", value=True)
            gold_payload = {
                "event_type": event_type,
                "sentiment": float(sentiment),
                "is_new_information": bool(is_new),
            }

        if st.form_submit_button("Save Gold Label"):
            record = dict(item)
            record["gold"] = gold_payload
            _append_jsonl(out_path, record)
            st.success(f"Saved {item['id']} -> {out_path}")
            st.rerun()


if __name__ == "__main__":
    render_labelling_page()
