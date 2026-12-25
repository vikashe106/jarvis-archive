"""FX conversion inside the feature computation, tested on what must NOT move.

Ledger 46 is about four ratios that divide a filing figure by a USD price.
Everything else in the scorecard is filing-over-filing, where the currency
appears top and bottom and cancels. The risk in fixing the first group is
disturbing the second, and that is most of what these tests check.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.research.fundamental_features import (
    compute_features,
    convert_facts_to_usd,
)
from jarvis.research.fundamentals import XbrlFact
from jarvis.research.fx import FxTable

DAY = dt.date(2026, 6, 30)
FILED = dt.date(2026, 7, 31)
TABLE = FxTable({"cny": {FILED: 0.14, dt.date(2026, 4, 30): 0.13}})


def _fact(value: float, filed: dt.date, unit: str = "CNY") -> XbrlFact:
    return XbrlFact(
        concept="us-gaap:Revenues",
        unit=unit,
        value=value,
        period_end=filed - dt.timedelta(days=30),
        filed=filed,
        form="10-Q",
        accession="x",
    )


class TestConvertFacts:
    def test_each_fact_converts_at_its_own_filing_date(self):
        """Not at the latest date. CNY moved ~7% over the last year, and a TTM
        sum spans four filings, so converting the aggregate carries that drift
        into the numerator."""
        facts = [_fact(100.0, dt.date(2026, 4, 30)), _fact(100.0, FILED)]
        converted = convert_facts_to_usd(facts, "cny", TABLE)
        assert [f.value for f in converted] == [pytest.approx(13.0), pytest.approx(14.0)]

    def test_usd_facts_pass_through_untouched(self):
        facts = [_fact(100.0, FILED, unit="USD")]
        assert convert_facts_to_usd(facts, "usd", TABLE) == facts

    def test_a_fact_with_no_rate_is_dropped_not_carried_at_face_value(self):
        """Keeping it would mix currencies inside one sum -- a subtler version
        of the bug this exists to fix, and it would look like a number."""
        facts = [_fact(100.0, dt.date(2020, 1, 1)), _fact(100.0, FILED)]
        converted = convert_facts_to_usd(facts, "cny", TABLE)
        assert len(converted) == 1
        assert converted[0].value == pytest.approx(14.0)

    def test_the_unit_is_restamped_so_a_later_reader_is_not_misled(self):
        converted = convert_facts_to_usd([_fact(100.0, FILED)], "cny", TABLE)
        assert converted[0].unit == "USD"

    def test_an_unknown_currency_converts_nothing(self):
        assert convert_facts_to_usd([_fact(100.0, FILED)], "brl", TABLE) == []


# The synthetic stub that used to live here could not drive `_ttm`, which needs
# facts genuinely spanning twelve months. Rather than build an elaborate fixture
# to test a property, these run against real cached filings and skip when the
# cache is absent -- which is stronger evidence than a stub would have been, and
# is how the operating-margin regression was actually found.


def _real(symbol: str):
    """(company, price, currency) from the local caches, or None."""
    from jarvis.apex.filers import FilerRegistry
    from jarvis.research.fundamentals import FundamentalsRepository, TickerMap
    from jarvis.storage.bars import BarRepository

    try:
        repo = FundamentalsRepository("data/fundamentals")
        tickers = TickerMap.load("data/reference/sec_tickers.json")
        bars = BarRepository("data/historical")
        filers = FilerRegistry.load()
    except Exception:
        return None
    cik = tickers.cik(symbol)
    company = repo.read(cik) if cik else None
    frame = bars.read(symbol, adjustment="none")
    if company is None or frame.empty:
        return None
    return company, float(frame["close"].dropna().iloc[-1]), filers.reporting_currency(symbol)


def _live_table():
    from jarvis.research.fx import load_fx_table

    table = load_fx_table()
    if not len(table):
        pytest.skip("no FX cache; run scripts/fetch_fx_rates.py")
    return table


AS_OF = dt.date(2026, 9, 18)

#: Ratios whose currency cancels. None of these may EVER move.
CANCELLING = (
    "return_on_equity", "return_on_assets", "operating_margin", "accruals",
    "debt_to_equity", "cash_to_assets", "revenue_growth", "earnings_growth",
)


@pytest.mark.parametrize("symbol", ["AAPL", "MSFT", "CINF"])
def test_a_usd_filer_is_bit_for_bit_unchanged(symbol):
    """The control that makes the whole fix trustworthy."""
    found = _real(symbol)
    if found is None:
        pytest.skip(f"{symbol} not in the local cache")
    company, price, currency = found
    table = _live_table()

    before = compute_features(company, AS_OF, price=price)
    after = compute_features(
        company, AS_OF, price=price, reporting_currency=currency, fx=table
    )
    for field in (
        "earnings_yield", "sales_yield", "book_to_market",
        "operating_cash_flow_yield", *CANCELLING,
    ):
        assert getattr(before, field) == getattr(after, field), field


@pytest.mark.parametrize("symbol", ["TCOM", "BABA", "JD", "PDD"])
def test_only_the_market_cap_ratios_move_for_a_foreign_filer(symbol):
    """The regression this file exists for.

    Feeding converted values into a cancelling ratio looks harmless and is not:
    conversion drops facts whose rate is missing, so a dropped revenue quarter
    beside a kept income quarter leaves two sums covering different periods.
    BABA's operating margin moved exactly that way and it must not.
    """
    found = _real(symbol)
    if found is None:
        pytest.skip(f"{symbol} not in the local cache")
    company, price, currency = found
    if not currency or currency.lower() == "usd":
        pytest.skip(f"{symbol} reports USD in this cache")
    table = _live_table()

    before = compute_features(company, AS_OF, price=price)
    after = compute_features(
        company, AS_OF, price=price, reporting_currency=currency, fx=table
    )

    assert after.earnings_yield != before.earnings_yield
    assert after.earnings_yield < before.earnings_yield  # CNY is worth < 1 USD
    for field in CANCELLING:
        assert getattr(before, field) == getattr(after, field), field


def test_omitting_fx_preserves_the_previous_behaviour_exactly():
    """Every existing caller must keep computing what it computed before."""
    found = _real("AAPL")
    if found is None:
        pytest.skip("AAPL not in the local cache")
    company, price, _ = found
    without = compute_features(company, AS_OF, price=price)
    explicit_none = compute_features(company, AS_OF, price=price, fx=None)
    assert without.earnings_yield == explicit_none.earnings_yield
    assert without.book_to_market == explicit_none.book_to_market


def test_an_empty_fx_table_discards_rather_than_guessing():
    """The old, safe behaviour: a non-USD filer's market-cap ratios go None."""
    found = _real("TCOM")
    if found is None:
        pytest.skip("TCOM not in the local cache")
    company, price, currency = found
    if not currency or currency.lower() == "usd":
        pytest.skip("TCOM reports USD in this cache")

    after = compute_features(
        company, AS_OF, price=price, reporting_currency=currency, fx=FxTable({})
    )
    assert after.earnings_yield is None
    # And the cancelling ratios still compute, because they never needed it.
    assert after.operating_margin is not None
