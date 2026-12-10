"""Unit tests for common.sp500 PIT membership, alias disambiguation, and SEC SIC sector mapping."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from common.sp500 import (
    SicSectorMapper,
    SP500AliasConfig,
    SP500Membership,
    normalize_sp500_ticker,
    parse_wikipedia_constituents_html,
)


@pytest.mark.unit
def test_alias_config_disambiguates_renames_and_reused_tickers() -> None:
    """Canonical renames, stitched renames, and reused-ticker date rules resolve cleanly."""
    cfg = SP500AliasConfig.from_yaml()

    # Canonical 1:1 renames
    assert cfg.resolve_membership_symbol("FI", date(2024, 1, 15)) == "FISV"
    assert cfg.resolve_membership_symbol("FB", date(2020, 6, 1)) == "META"
    assert cfg.resolve_membership_symbol("MMC", date(2025, 1, 1)) == "MRSH"
    assert cfg.resolve_membership_symbol("BK", date(2025, 1, 1)) == "BNY"

    # Stitched 1:1 renames map membership to canonical symbol
    assert cfg.resolve_membership_symbol("TSO", date(2016, 6, 1)) == "ANDV"
    assert cfg.resolve_membership_symbol("COG", date(2020, 1, 2)) == "CTRA"
    assert len(cfg.stitched_sources_for("CTRA")) == 1
    assert cfg.stitched_sources_for("CTRA")[0].old_symbol == "COG"

    # Reused ticker: SNDK pre-2016 SanDisk Corp never merges with 2025 Sandisk spinoff
    assert cfg.resolve_membership_symbol("SNDK", date(2016, 3, 1)) == "SNDK_2016"
    assert cfg.resolve_membership_symbol("SNDK", date(2016, 5, 12)) == "SNDK_2016"
    assert cfg.resolve_membership_symbol("SNDK", date(2025, 11, 28)) == "SNDK"

    # Reused ticker bar date filters block unrelated entities
    assert cfg.filter_bar_date("STI", date(2019, 12, 6)) is True
    assert cfg.filter_bar_date("STI", date(2022, 5, 2)) is False
    assert cfg.filter_bar_date("CTRA", date(2021, 10, 1)) is False
    assert cfg.filter_bar_date("CTRA", date(2021, 10, 4)) is True
    assert cfg.filter_bar_date("PARA", date(2023, 6, 1)) is False
    assert cfg.filter_bar_date("AAPL", date(2024, 1, 2)) is True


@pytest.mark.unit
def test_membership_with_aliases_and_reentry_intervals(tmp_path: Path) -> None:
    """Membership applies alias rules per snapshot and tracks exit + re-entry intervals."""
    csv_path = tmp_path / "sp500.csv"
    csv_path.write_text(
        "\n".join(
            [
                "date,tickers",
                '2016-01-04,"AAPL,FB,SNDK,COG,REENT"',
                '2016-05-13,"AAPL,FB,COG"',
                '2022-06-09,"AAPL,META,CTRA,REENT"',
                '2025-11-28,"AAPL,META,CTRA,REENT,SNDK"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = SP500AliasConfig.from_yaml()
    mem = SP500Membership.from_csv(csv_path, alias_config=cfg)

    assert "META" in mem.members_as_of(date(2016, 1, 4))
    assert "FB" not in mem.members_as_of(date(2016, 1, 4))
    assert "SNDK_2016" in mem.members_as_of(date(2016, 1, 4))
    assert "SNDK" not in mem.members_as_of(date(2016, 1, 4))
    assert "CTRA" in mem.members_as_of(date(2016, 1, 4))
    assert "SNDK" in mem.members_as_of(date(2025, 11, 28))
    assert "SNDK_2016" not in mem.members_as_of(date(2025, 11, 28))

    intervals = mem.membership_intervals(date(2016, 1, 4), date(2025, 11, 28))
    reent_intervals = [iv for iv in intervals if iv[0] == "REENT"]
    assert reent_intervals == [
        ("REENT", date(2016, 1, 4), date(2016, 5, 13)),
        ("REENT", date(2022, 6, 9), None),
    ]
    sndk_old = [iv for iv in intervals if iv[0] == "SNDK_2016"]
    sndk_new = [iv for iv in intervals if iv[0] == "SNDK"]
    assert sndk_old == [("SNDK_2016", date(2016, 1, 4), date(2016, 5, 13))]
    assert sndk_new == [("SNDK", date(2025, 11, 28), None)]


@pytest.mark.unit
def test_sic_sector_mapper_exact_ranges_and_unknown_fallback() -> None:
    """SEC 4-digit SIC codes map to the 11 canonical sectors, with Unknown fallback."""
    mapper = SicSectorMapper.from_yaml()

    assert mapper.map_sic("3674") == "Technology"
    assert mapper.map_sic(7372) == "Technology"
    assert mapper.map_sic("2834") == "Health Care"
    assert mapper.map_sic("6021") == "Financials"
    assert mapper.map_sic("6798") == "Real Estate"
    assert mapper.map_sic("1311") == "Energy"
    assert mapper.map_sic("4911") == "Utilities"
    assert mapper.map_sic("3826") == "Health Care"
    assert mapper.map_sic("3559") == "Technology"
    assert mapper.map_sic(None) == "Unknown"
    assert mapper.map_sic("") == "Unknown"
    assert mapper.map_sic("invalid") == "Unknown"
    assert mapper.map_sic(9999) == "Unknown"
    assert mapper.sector_etf_for("Technology") == "XLK"
    assert mapper.sector_etf_for("Unknown") is None


@pytest.mark.unit
def test_parse_wikipedia_constituents_html() -> None:
    """Stdlib HTML parser extracts Symbol, Security, GICS Sector, and zero-padded CIK."""
    sample = (
        '<html><body><table id="constituents" class="wikitable">'
        "<tr><th>Symbol</th><th>Security</th><th>GICS Sector</th>"
        "<th>Sub</th><th>HQ</th><th>Date added</th><th>CIK</th></tr>"
        '<tr><td><a href="#">BRK-B</a></td><td>Berkshire Hathaway</td>'
        "<td>Financials</td><td>Multi</td><td>Omaha</td>"
        "<td>2010-02-16</td><td>1067983</td></tr>"
        "<tr><td>NVDA</td><td>Nvidia</td><td>Information Technology</td>"
        "<td>Semi</td><td>Santa Clara</td><td>2001-11-30</td><td>0001045810</td></tr>"
        "</table></body></html>"
    )
    rows = parse_wikipedia_constituents_html(sample)
    assert len(rows) == 2
    assert normalize_sp500_ticker("BRK-B") == "BRK.B"
    assert rows[0].symbol == "BRK.B"
    assert rows[0].cik == "0001067983"
    assert rows[1].symbol == "NVDA"
    assert rows[1].cik == "0001045810"
