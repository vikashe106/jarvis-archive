"""Quotes, bars, portfolio arithmetic, provenance, and the quota manager."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.core.enums import DataType, Provider, QualityFlag
from jarvis.core.market import Bar, PriceBook, Quote, Tradability
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.provenance import (
    DEFAULT_FRESHNESS_POLICIES,
    Provenance,
    StaleDataError,
)
from jarvis.providers.quota import BudgetSpec, QuotaExceeded, RequestBudget
from tests.conftest import make_provenance

NOW = dt.datetime(2026, 9, 1, 18, 0, tzinfo=dt.UTC)


# -- provenance and freshness ----------------------------------------------


def test_freshness_is_measured_from_event_time_not_retrieval() -> None:
    """A just-fetched quote with a ten-minute-old tick is ten minutes stale."""
    prov = Provenance(
        provider=Provider.ROBINHOOD,
        data_type=DataType.QUOTE,
        symbol="X",
        event_time=NOW - dt.timedelta(minutes=10),
        retrieval_time=NOW,
    )
    assert prov.age(NOW) == dt.timedelta(minutes=10)
    assert prov.is_fresh(NOW) is False


def test_non_decision_critical_data_does_not_raise_when_old() -> None:
    prov = Provenance(
        provider=Provider.TIINGO,
        data_type=DataType.NEWS,
        event_time=NOW - dt.timedelta(days=3),
    )
    assert prov.is_fresh(NOW) is False
    prov.require_fresh(NOW)  # news is not decision-critical; must not raise


def test_decision_critical_data_raises_when_old() -> None:
    prov = make_provenance(DataType.PORTFOLIO, NOW - dt.timedelta(hours=1))
    with pytest.raises(StaleDataError):
        prov.require_fresh(NOW)


def test_quote_freshness_budget_is_seconds_not_minutes() -> None:
    assert DEFAULT_FRESHNESS_POLICIES[DataType.QUOTE].max_age <= dt.timedelta(
        seconds=30
    )
    assert DEFAULT_FRESHNESS_POLICIES[DataType.QUOTE].decision_critical


def test_quality_flags_accumulate_without_duplicates() -> None:
    prov = make_provenance(DataType.QUOTE, NOW, symbol="X")
    flagged = prov.with_flag(QualityFlag.WIDE_SPREAD).with_flag(QualityFlag.WIDE_SPREAD)
    assert flagged.quality_flags == (QualityFlag.WIDE_SPREAD,)
    assert flagged.has_defects


# -- quotes -----------------------------------------------------------------


def make_quote(bid: str, ask: str, last: str = "100") -> Quote:
    return Quote(
        provenance=make_provenance(DataType.QUOTE, NOW, symbol="X"),
        symbol="X",
        bid=Decimal(bid),
        ask=Decimal(ask),
        last_trade_price=Decimal(last),
        last_trade_time=NOW,
    )


def test_spread_in_basis_points() -> None:
    quote = make_quote("99.95", "100.05")
    assert quote.mid == Decimal("100.00")
    assert quote.spread == Decimal("0.10")
    assert quote.spread_bps == Decimal("10")


def test_crossed_book_is_detected() -> None:
    assert make_quote("100.10", "100.00").is_crossed is True
    assert make_quote("99.95", "100.05").is_crossed is False


def test_effective_price_prefers_the_more_recent_session_print() -> None:
    """After hours, the extended print is the current price."""
    quote = Quote(
        provenance=make_provenance(DataType.QUOTE, NOW, symbol="X"),
        symbol="X",
        last_trade_price=Decimal("100"),
        last_trade_time=NOW - dt.timedelta(hours=3),
        last_extended_price=Decimal("101"),
        last_extended_time=NOW,
    )
    assert quote.effective_price == Decimal("101")


def test_wide_spread_is_flagged_as_a_quality_issue() -> None:
    quote = make_quote("20.43", "20.76", last="20.60")
    issues = quote.quality_issues(max_spread_bps=Decimal("50"))
    assert QualityFlag.WIDE_SPREAD in issues
    assert quote.is_tradeable_now(Decimal("50")) is False


def test_halted_quote_is_not_tradeable() -> None:
    quote = make_quote("99.95", "100.05").model_copy(update={"state": "halted"})
    assert QualityFlag.HALTED in quote.quality_issues(Decimal("50"))


# -- bars -------------------------------------------------------------------


def make_bar(o: str, h: str, low: str, c: str) -> Bar:
    return Bar(
        provenance=make_provenance(DataType.BAR_DAILY, NOW, symbol="X"),
        symbol="X",
        start=NOW,
        interval="day",
        open=Decimal(o),
        high=Decimal(h),
        low=Decimal(low),
        close=Decimal(c),
        volume=Decimal("1000"),
    )


def test_incoherent_bar_is_rejected() -> None:
    """A high below the low is corrupt data, not a tradeable observation."""
    with pytest.raises(ValueError, match="below low"):
        make_bar("100", "99", "101", "100")


def test_close_outside_the_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="close"):
        make_bar("100", "101", "99", "105")


def test_interpolated_bars_are_not_usable_observations() -> None:
    bar = make_bar("100", "101", "99", "100").model_copy(
        update={"interpolated": True}
    )
    assert bar.is_usable is False


def test_dollar_volume_uses_typical_price() -> None:
    bar = make_bar("100", "102", "98", "100")
    assert bar.dollar_volume == Decimal("100") * Decimal("1000")


# -- price book -------------------------------------------------------------


def test_depth_within_band_counts_only_nearby_levels() -> None:
    book = PriceBook(
        provenance=make_provenance(DataType.PRICE_BOOK, NOW, symbol="X"),
        symbol="X",
        bids=(
            (Decimal("100.00"), Decimal("100")),
            (Decimal("99.90"), Decimal("200")),   # within 0.5%
            (Decimal("95.00"), Decimal("5000")),  # far away, must be excluded
        ),
    )
    assert book.depth_within("buy", Decimal("0.005")) == Decimal("300")


# -- portfolio --------------------------------------------------------------


def test_sellable_quantity_excludes_shares_held_by_resting_orders() -> None:
    position = Position(
        provenance=make_provenance(DataType.POSITION, NOW, symbol="S"),
        symbol="S",
        quantity=Decimal("8"),
        shares_available_for_sells=Decimal("0"),
        shares_held_for_sells=Decimal("8"),
    )
    assert position.sellable_quantity == Decimal("0")


def test_fractional_position_is_detected() -> None:
    position = Position(
        provenance=make_provenance(DataType.POSITION, NOW, symbol="VOO"),
        symbol="VOO",
        quantity=Decimal("0.748731"),
    )
    assert position.is_fractional is True


def test_overnight_quantity_excludes_intraday_shares() -> None:
    position = Position(
        provenance=make_provenance(DataType.POSITION, NOW, symbol="S"),
        symbol="S",
        quantity=Decimal("8"),
        intraday_quantity=Decimal("5"),
    )
    assert position.overnight_quantity == Decimal("3")


def test_unrealized_pnl_arithmetic() -> None:
    position = Position(
        provenance=make_provenance(DataType.POSITION, NOW, symbol="X"),
        symbol="X",
        quantity=Decimal("10"),
        average_buy_price=Decimal("100"),
        last_price=Decimal("110"),
    )
    assert position.unrealized_pnl == Decimal("100")
    assert position.unrealized_pnl_pct == Decimal("0.1")


def test_exposure_aggregates_by_sector() -> None:
    state = PortfolioState(
        provenance=make_provenance(DataType.PORTFOLIO, NOW),
        account_number="X",
        total_value=Decimal("1000"),
        positions=(
            Position(
                provenance=make_provenance(DataType.POSITION, NOW, symbol="A"),
                symbol="A",
                quantity=Decimal("1"),
                last_price=Decimal("100"),
                sector="Technology",
            ),
            Position(
                provenance=make_provenance(DataType.POSITION, NOW, symbol="B"),
                symbol="B",
                quantity=Decimal("2"),
                last_price=Decimal("50"),
                sector="Technology",
            ),
            Position(
                provenance=make_provenance(DataType.POSITION, NOW, symbol="C"),
                symbol="C",
                quantity=Decimal("1"),
                last_price=Decimal("75"),
                sector="Energy",
            ),
        ),
    )
    exposure = state.exposure_by("sector")
    assert exposure["Technology"] == Decimal("200")
    assert exposure["Energy"] == Decimal("75")
    assert state.gross_exposure == Decimal("275")


# -- tradability ------------------------------------------------------------

def test_broker_no_overrides_everything() -> None:
    t = Tradability(
        provenance=make_provenance(DataType.TRADABILITY, NOW, symbol="X"),
        symbol="X",
        tradeable=False,
        fractional=True,
        all_day_tradable=True,
    )
    assert t.is_open_for_business is False


def test_account_type_restriction_blocks_trading() -> None:
    t = Tradability(
        provenance=make_provenance(DataType.TRADABILITY, NOW, symbol="X"),
        symbol="X",
        tradeable=True,
        account_type_tradable=False,
    )
    assert t.is_open_for_business is False


# -- quota ------------------------------------------------------------------


def test_daily_quota_is_enforced() -> None:
    budget = RequestBudget(
        {Provider.MARKETAUX: BudgetSpec(provider=Provider.MARKETAUX, per_day=3)}
    )
    for _ in range(3):
        budget.try_consume(Provider.MARKETAUX, NOW)
    with pytest.raises(QuotaExceeded):
        budget.try_consume(Provider.MARKETAUX, NOW)


def test_minimum_interval_between_calls_is_enforced() -> None:
    budget = RequestBudget(
        {
            Provider.GDELT: BudgetSpec(
                provider=Provider.GDELT, min_interval_seconds=5.0
            )
        }
    )
    budget.try_consume(Provider.GDELT, NOW)
    assert budget.check(Provider.GDELT, NOW) == pytest.approx(5.0, abs=0.01)
    assert budget.check(Provider.GDELT, NOW + dt.timedelta(seconds=5)) == 0


def test_quota_frees_up_as_the_window_rolls() -> None:
    budget = RequestBudget(
        {Provider.FINNHUB: BudgetSpec(provider=Provider.FINNHUB, per_minute=2)}
    )
    budget.try_consume(Provider.FINNHUB, NOW)
    budget.try_consume(Provider.FINNHUB, NOW)
    assert budget.check(Provider.FINNHUB, NOW) > 0
    later = NOW + dt.timedelta(seconds=61)
    assert budget.check(Provider.FINNHUB, later) == 0


def test_snapshot_reports_estimate_flag() -> None:
    """The dashboard must be able to say which limits are guesses."""
    budget = RequestBudget()
    snapshot = budget.snapshot()
    assert snapshot[Provider.MARKETAUX]["limits_are_estimates"] is True
    assert snapshot[Provider.FRED]["limits_are_estimates"] is False


def test_cache_hits_are_tracked_separately_from_calls() -> None:
    budget = RequestBudget()
    budget.record_cache_hit(Provider.TIINGO)
    budget.try_consume(Provider.TIINGO, NOW)
    usage = budget.usage(Provider.TIINGO)
    assert usage.cache_hits == 1
    assert usage.calls_today == 1
    assert usage.cache_hit_rate == 0.5
