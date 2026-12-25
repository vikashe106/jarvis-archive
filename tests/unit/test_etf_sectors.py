"""Fund sector classification.

The bug this fixes was found by running the sector limit against the real
account, not by reading the code: XLE and XLV -- the Energy and Health Care
Select SPDRs -- both classified UNKNOWN, because SIC describes what a company
does and a fund does not do anything.
"""

from __future__ import annotations

from jarvis.providers.etf_sectors import (
    DIVERSIFIED,
    ETF_SECTORS,
    fund_sector,
    is_fund,
)
from jarvis.providers.sic import SECTORS
from jarvis.risk.manager import RiskManager


def test_the_sector_spdrs_resolve_to_their_sectors() -> None:
    """A limit blind to sector funds is blind to the most explicit sector
    exposure it is possible to hold."""
    assert fund_sector("XLE") == "Energy"
    assert fund_sector("XLV") == "Healthcare"
    assert fund_sector("XLF") == "Financials"
    assert fund_sector("XLK") == "Technology"


def test_broad_market_funds_are_diversified_not_a_sector() -> None:
    """VOO at 34.7% of a book is the market, not a concentration. Counting it
    against a sector limit would block trades to fix a problem that does not
    exist, and a limit that fires for a bad reason gets ignored."""
    for symbol in ("SPY", "VOO", "VTI", "IWM", "QQQ"):
        assert fund_sector(symbol) == DIVERSIFIED, symbol


def test_an_unlisted_ticker_returns_none_not_diversified() -> None:
    """None distinguishes 'a fund with broad exposure' from 'never heard of
    it'. Collapsing them would let an unrecognised ticker silently inherit the
    exemption, which is the one answer that makes a limit not apply."""
    assert fund_sector("NOTATICKER") is None
    assert not is_fund("NOTATICKER")


def test_lookup_is_case_and_whitespace_insensitive() -> None:
    assert fund_sector(" xle ") == "Energy"
    assert is_fund("voo")


def test_every_named_sector_is_one_the_sic_map_also_uses() -> None:
    """Otherwise a fund and a stock in the same sector land in different
    buckets and neither limit sees the combined exposure."""
    named = {v for v in ETF_SECTORS.values() if v != DIVERSIFIED}
    assert named <= set(SECTORS), named - set(SECTORS)


def test_diversified_is_not_a_sector_name() -> None:
    assert DIVERSIFIED not in SECTORS


# -- how the risk manager uses it -------------------------------------------


def test_a_fund_mandate_overrides_a_declared_sector() -> None:
    """SIC would file a fund under investment offices, which is true and
    useless for measuring what it exposes the book to."""
    assert RiskManager.sector_of("XLE", "Financials") == "Energy"


def test_a_stock_keeps_its_declared_sector() -> None:
    assert RiskManager.sector_of("DASH", "Technology") == "Technology"


def test_an_unclassified_name_becomes_its_own_bucket() -> None:
    """Skipping it would let a book concentrate entirely in the population the
    classifier could not identify."""
    assert RiskManager.sector_of("WEIRD", None) == "UNKNOWN"
    assert RiskManager.sector_of("WEIRD", "") == "UNKNOWN"
    assert RiskManager.sector_of("WEIRD", "   ") == "UNKNOWN"


def test_the_real_account_positions_now_classify() -> None:
    """The five holdings that exposed the gap."""
    assert RiskManager.sector_of("VOO") == DIVERSIFIED
    assert RiskManager.sector_of("XLE") == "Energy"
    assert RiskManager.sector_of("XLV") == "Healthcare"
    assert RiskManager.sector_of("S", "Technology") == "Technology"
    assert RiskManager.sector_of("DASH", "Technology") == "Technology"
