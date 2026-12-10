"""Unit tests for gold eval CI gate, LM/FinBERT baselines, and anonymiser."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from llm.anonymiser import (
    LookaheadAnonymiser,
    get_llm_training_cutoff,
    split_by_training_cutoff,
)
from llm.baselines import (
    FinBertScorer,
    extract_earnings_baseline,
    extract_news_baseline,
    loughran_mcdonald_sentiment,
)
from llm.eval_harness import check_baseline_regression, run_ci_cached_eval


@pytest.mark.unit
def test_loughran_mcdonald_and_finbert_baselines_polarity_and_negation() -> None:
    """Verify positive/negative polarity separation and negation handling."""
    pos_text = (
        "Revenue beat estimates with strong growth, expanding margins, "
        "and raised full-year guidance."
    )
    neg_text = (
        "Revenue declined sharply below guidance amid severe restructuring, "
        "layoffs, and litigation."
    )
    negated_text = (
        "Management did not deliver strong growth and could not achieve profit expansion."
    )

    lm_pos = loughran_mcdonald_sentiment(pos_text)
    lm_neg = loughran_mcdonald_sentiment(neg_text)
    lm_negated = loughran_mcdonald_sentiment(negated_text)

    assert lm_pos.score > 0.25
    assert lm_neg.score < -0.25
    assert lm_negated.score < lm_pos.score

    fb = FinBertScorer()
    assert fb.score(pos_text).score > 0.3
    assert fb.score(neg_text).score < -0.3

    earn = extract_earnings_baseline(pos_text)
    assert earn.guidance_direction == "raised"
    assert earn.revenue_vs_prior_guidance == "above"

    news = extract_news_baseline(
        "FDA approves breakthrough therapy after regulatory review", symbol="LLY"
    )
    assert news.event_type == "regulatory"
    assert news.is_new_information is True


@pytest.mark.unit
def test_lookahead_anonymiser_scrubs_entities_products_people_and_dates() -> None:
    """Company names, tickers, CIK, products, people, and dates are scrubbed."""
    raw = (
        "On May 2, 2024 (Q2 FY2024), Apple Inc. (AAPL, CIK 0000320193) announced strong "
        "iPhone and MacBook demand while competing with Microsoft. CEO Tim Cook said "
        "App Store revenue reached a record in 2024-05-02."
    )
    anon = LookaheadAnonymiser()
    res = anon.anonymise(raw, symbol="AAPL", cik="0000320193")

    lowered = res.text.lower()
    assert "apple" not in lowered
    assert "aapl" not in lowered
    assert "iphone" not in lowered
    assert "macbook" not in lowered
    assert "app store" not in lowered
    assert "tim cook" not in lowered
    assert "microsoft" not in lowered
    assert "2024" not in lowered
    assert "0000320193" not in lowered
    assert "[COMPANY]" in res.text
    assert "[TICKER]" in res.text
    assert "[PRODUCT_1]" in res.text
    assert "[PERSON_1]" in res.text
    assert "[DATE]" in res.text
    assert "[ID]" in res.text
    assert res.num_company_replacements >= 2
    assert res.num_product_replacements >= 3
    assert res.num_person_replacements >= 1
    assert res.num_date_replacements >= 3


@pytest.mark.unit
def test_training_cutoff_split_separates_pre_and_post() -> None:
    """Verify pre-cutoff vs post-cutoff partitioning from config/llm.yaml."""
    cutoff = get_llm_training_cutoff("claude-3-5-sonnet-20241022")
    assert cutoff == date(2024, 4, 30)
    df = pd.DataFrame(
        {
            "available_at": [
                "2023-11-01T20:00:00Z",
                "2024-04-29T20:00:00Z",
                "2024-05-02T20:00:00Z",
                "2024-11-01T20:00:00Z",
            ],
            "score": [0.5, 0.2, 0.6, -0.3],
        }
    )
    pre, post, resolved = split_by_training_cutoff(
        df, date_col="available_at", model="claude-3-5-sonnet-20241022"
    )
    assert resolved == date(2024, 4, 30)
    assert len(pre) == 2
    assert len(post) == 2


@pytest.mark.unit
def test_ci_cached_gold_eval_passes_baseline_gate(tmp_path: Path) -> None:
    """CI gate: 20-item cached eval passes without network & respects 5-pt floor."""
    report_out = tmp_path / "llm_eval.md"
    results, gate = run_ci_cached_eval(report_path=report_out)

    assert gate["passed"] is True
    assert report_out.is_file()
    content = report_out.read_text(encoding="utf-8")
    assert "Loughran-McDonald" in content
    assert "EarningsRelease" in content
    assert "NewsEvent" in content
    assert results["EarningsRelease"]["llm"].n_items == 10
    assert results["NewsEvent"]["llm"].n_items == 10

    # Verify the regression gate catches a > 5-point drop
    bad_baseline = tmp_path / "bad_baseline.json"
    bad_baseline.write_text(
        '{"schemas": {"EarningsRelease": {"overall_accuracy": 1.0}, '
        '"NewsEvent": {"overall_accuracy": 1.0}}}',
        encoding="utf-8",
    )
    # 0.95 vs 1.00 is exactly 5.0 pts (passes); check 0.99 vs 0.90 drop fails:
    strict_bad = tmp_path / "strict_bad.json"
    strict_bad.write_text(
        '{"schemas": {"EarningsRelease": {"overall_accuracy": 1.05}}}',
        encoding="utf-8",
    )
    fail_gate = check_baseline_regression(results, strict_bad, max_drop=0.05)
    assert fail_gate["passed"] is False
