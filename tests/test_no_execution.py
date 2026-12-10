"""CI guard: recommendations only (no order execution) and no yfinance in the pipeline."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Directories containing executable code to audit
CODE_ROOTS = ("packages", "services", "scripts", "db", "notebooks")

# Forbidden broker execution patterns (no-execution rule)
FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("alpaca.trading", re.compile(r"\balpaca\.trading\b")),
    ("TradingClient", re.compile(r"\bTradingClient\b")),
    ("/v2/orders", re.compile(r"/v2/orders\b")),
    ("ALPACA_TRADING_BASE_URL", re.compile(r"\bALPACA_TRADING_BASE_URL\b")),
    ("paper-api.alpaca.markets", re.compile(r"paper-api\.alpaca\.markets")),
    ("api.alpaca.markets", re.compile(r"(?<!data\.)\bapi\.alpaca\.markets\b")),
)

# Optional manual cross-check script allowed to import yfinance (rate-limit rule)
YFINANCE_ALLOWED_RELATIVE = Path("scripts") / "crosscheck_yf.py"


def _iter_python_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for subdir in CODE_ROOTS:
        base = root / subdir
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            if any(part in {".venv", "__pycache__", ".mypy_cache"} for part in path.parts):
                continue
            files.append(path)
    return sorted(files)


def scan_source_for_violations(source: str, rel_path: Path) -> list[str]:
    """Return no-execution / rate-limit rule violations found in Python source text."""
    violations: list[str] = []

    # Text/regex scan for execution clients, trading URLs, and /v2/orders
    for label, pattern in FORBIDDEN_TEXT_PATTERNS:
        for lineno, line in enumerate(source.splitlines(), start=1):
            if pattern.search(line):
                violations.append(f"{rel_path}:{lineno}: forbidden reference '{label}'")

    # AST import scan for alpaca.trading, TradingClient, and pipeline yfinance
    try:
        tree = ast.parse(source, filename=str(rel_path))
    except SyntaxError:
        return violations

    allow_yfinance = rel_path == YFINANCE_ALLOWED_RELATIVE
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "alpaca.trading" or name.startswith("alpaca.trading."):
                    violations.append(f"{rel_path}:{node.lineno}: forbidden import '{name}'")
                if not allow_yfinance and (name == "yfinance" or name.startswith("yfinance.")):
                    violations.append(
                        f"{rel_path}:{node.lineno}: forbidden pipeline import '{name}'"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "alpaca.trading" or mod.startswith("alpaca.trading."):
                violations.append(f"{rel_path}:{node.lineno}: forbidden import from '{mod}'")
            if not allow_yfinance and (mod == "yfinance" or mod.startswith("yfinance.")):
                violations.append(
                    f"{rel_path}:{node.lineno}: forbidden pipeline import from '{mod}'"
                )
            for alias in node.names:
                if alias.name == "TradingClient":
                    violations.append(f"{rel_path}:{node.lineno}: forbidden import 'TradingClient'")

    return violations


@pytest.mark.unit
def test_no_execution_code_in_repository() -> None:
    """Fail CI if any broker execution code, trading URL, or pipeline yfinance appears."""
    all_violations: list[str] = []
    for path in _iter_python_files(REPO_ROOT):
        rel = path.relative_to(REPO_ROOT)
        source = path.read_text(encoding="utf-8")
        all_violations.extend(scan_source_for_violations(source, rel))

    assert not all_violations, "no-execution rule/8 violations found:\n" + "\n".join(all_violations)


@pytest.mark.unit
def test_no_execution_scanner_catches_forbidden_patterns() -> None:
    """Verify the scanner detects forbidden execution imports, endpoints, and yfinance."""
    bad_samples = [
        "from alpaca.trading.client import TradingClient\n",
        "url = 'https://paper-api.alpaca.markets/v2/orders'\n",
        "url = 'https://api.alpaca.markets/v2/account'\n",
        "import yfinance as yf\n",
    ]
    for sample in bad_samples:
        hits = scan_source_for_violations(sample, Path("services/engine/src/engine/bad.py"))
        assert hits, f"Expected scanner to flag: {sample!r}"

    # Verify allowed patterns pass cleanly
    good_sample = (
        "from alpaca.data.historical import StockHistoricalDataClient\n"
        "url = 'https://data.alpaca.markets/v2/stocks/bars'\n"
    )
    assert scan_source_for_violations(good_sample, Path("services/ingestion/src/a.py")) == []

    # Verify yfinance is allowed ONLY in scripts/crosscheck_yf.py
    assert (
        scan_source_for_violations("import yfinance as yf\n", Path("scripts/crosscheck_yf.py"))
        == []
    )
