"""Concentration limits must group both sides with the same classifier.

The sector limit was fixed once already, and it was still broken. `sector_of`
learned to resolve AAPL to Technology, but the held side of the comparison came
from `portfolio.exposure_by("sector")`, which reads `Position.sector` -- a field
the broker adapter never populates. So every holding grouped under "unknown"
while the candidate resolved to "Energy", `by_sector.get("Energy")` was always
zero, and the limit compared the new position against an empty bucket.

That is the same failure as an unfed limit, one layer further down, and it is
worth its own file: a concentration limit whose two sides use different
classifiers cannot accumulate, and it fails silently and permissively.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from jarvis.core.enums import DataType, Provider, TradingMode
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.provenance import Provenance
from jarvis.risk.manager import RiskManager
from jarvis.risk.policy import RiskPolicy

NOW = dt.datetime(2026, 9, 5, 15, 0, tzinfo=dt.UTC)


def prov(symbol: str | None = None) -> Provenance:
    return Provenance(
        provider=Provider.ROBINHOOD,
        data_type=DataType.POSITION,
        symbol=symbol,
        event_time=NOW,
    )


def position(symbol: str, value: str, **kw) -> Position:
    return Position(
        symbol=symbol,
        quantity=Decimal("1"),
        last_price=Decimal(value),
        provenance=prov(symbol),
        **kw,
    )


def book(*positions: Position, cash: str = "0") -> PortfolioState:
    invested = sum((p.market_value or Decimal("0") for p in positions), Decimal("0"))
    return PortfolioState(
        account_number="test",
        cash=Decimal(cash),
        total_value=invested + Decimal(cash),
        positions=tuple(positions),
        provenance=prov(),
    )


def manager() -> RiskManager:
    return RiskManager(
        RiskPolicy.load(), trading_mode=TradingMode.LIVE, live_capital_limit=None
    )


# -- the bug: the broker never fills in Position.sector -----------------------


def test_the_broker_adapter_does_not_populate_position_sector() -> None:
    """The fact the whole file rests on. If this ever changes, the grouping
    below can be revisited -- but it must not be *assumed* to have changed."""
    import inspect

    from jarvis.providers.broker import adapter

    source = inspect.getsource(adapter)
    assert "sector=" not in source
    assert "industry=" not in source


def test_a_position_carries_no_sector_by_default() -> None:
    assert position("XOM", "100").sector is None


def test_grouping_by_the_raw_field_would_lose_every_holding() -> None:
    """Demonstrates the defect directly rather than describing it. This is what
    the limit used to do, and it is why it could never accumulate."""
    held = book(position("XOM", "40"), position("CVX", "40"), cash="20")
    naive = held.exposure_by("sector")
    assert set(naive) == {"unknown"}
    assert naive.get("Energy") is None


# -- the fix: both sides resolved by sector_of --------------------------------


def test_held_positions_are_grouped_by_the_same_classifier() -> None:
    held = book(position("XOM", "40"), position("CVX", "40"), cash="20")
    grouped = manager()._exposure_by_sector(held)
    assert grouped.get("Energy") == Decimal("80")


def test_a_declared_sector_on_a_position_still_wins() -> None:
    held = book(position("XOM", "40", sector="Utilities"))
    grouped = manager()._exposure_by_sector(held)
    assert grouped.get("Utilities") == Decimal("40")
    assert "Energy" not in grouped


def test_an_etf_and_a_constituent_land_in_one_bucket() -> None:
    """The property the limit needs. XLE holds XOM; counting them separately
    would let the book take the same energy exposure twice."""
    held = book(position("XLE", "30"), position("XOM", "30"), cash="40")
    assert manager()._exposure_by_sector(held).get("Energy") == Decimal("60")


def test_positions_with_no_market_value_are_skipped() -> None:
    held = book(position("XOM", "40"), Position(
        symbol="GHOST", quantity=Decimal("1"), provenance=prov("GHOST")
    ))
    grouped = manager()._exposure_by_sector(held)
    assert grouped == {"Energy": Decimal("40")}


def test_the_gate_uses_the_helper_not_the_raw_field() -> None:
    import inspect

    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "_exposure_by_sector" in source
    assert 'exposure_by("sector")' not in source


# -- industry, one level finer ------------------------------------------------


def test_two_drug_makers_share_an_industry() -> None:
    """Five pharmaceutical names are one bet on drug pricing and one FDA
    calendar. The sector limit counts them against a Healthcare bucket that
    also holds hospitals, insurers and device makers."""
    built = manager()
    assert built.industry_of("PFE") == built.industry_of("MRK")
    assert built.industry_of("PFE") == "Pharmaceutical Preparations"


def test_industry_is_finer_than_sector() -> None:
    built = manager()
    assert built.sector_of("AAPL") == "Technology"
    assert built.industry_of("AAPL") == "Electronic Computers"
    assert built.industry_of("AAPL") != built.industry_of("JPM")


def test_a_fund_answers_at_sector_granularity() -> None:
    """Deliberate: every energy ETF is the same bet whatever industries it
    holds, and splitting them apart would let a book buy four of them."""
    assert manager().industry_of("XLE") == "Energy"


def test_held_industries_are_grouped_by_the_same_classifier() -> None:
    held = book(position("PFE", "20"), position("MRK", "20"), cash="60")
    assert manager()._exposure_by_industry(held).get(
        "Pharmaceutical Preparations"
    ) == Decimal("40")


def test_an_unclassified_industry_is_skipped_not_bucketed() -> None:
    """Unlike the sector check. At this granularity the unclassified population
    is large and diverse, and capping it as one industry would refuse ordinary
    books for a concentration that is an artefact of the classifier."""
    import inspect

    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "if industry != UNKNOWN_GROUP:" in source


def test_the_gate_consults_the_industry_limit() -> None:
    import inspect

    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "max_industry_pct" in source
    assert "_exposure_by_industry" in source


def test_the_shipped_policy_caps_industry_below_sector() -> None:
    """A finer bucket with a looser cap could never bind before the sector one
    did, which would make the limit decorative."""
    portfolio = RiskPolicy.load().portfolio
    assert portfolio.max_industry_pct < portfolio.max_sector_pct
