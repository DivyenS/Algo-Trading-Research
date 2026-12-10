"""Research report generators (strategy reports and sizing comparison)."""

from engine.reports.rule_reports import (
    BootstrapSummary,
    SizingComparisonRow,
    bootstrap_sizing_drawdowns,
    run_all_rule_backtests_and_reports,
    run_sizing_comparison,
)

__all__ = [
    "BootstrapSummary",
    "SizingComparisonRow",
    "bootstrap_sizing_drawdowns",
    "run_all_rule_backtests_and_reports",
    "run_sizing_comparison",
]
