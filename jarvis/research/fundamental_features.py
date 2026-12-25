"""Point-in-time fundamental features.

Every feature here is computed from facts filed on or before its date, joined to
the price on that date. Nothing else in this project has had access to
non-price information, which is why every feature tested so far collapsed into a
proxy for realised volatility.

Four design decisions worth stating.

**Yields, not multiples.** `earnings_yield` rather than P/E, `book_to_market`
rather than P/B. A company with near-zero earnings has a P/E near infinity and
one with negative earnings has a negative P/E that sorts below a profitable
company -- both of which corrupt a cross-sectional ranking. The reciprocal is
continuous through zero and orders correctly at both extremes.

**A ratio outside its possible range is a concept mismatch, not a discovery.**
An operating margin above 100% means the filer's revenue and operating-income
concepts are not comparable -- true of banks and insurers -- so it is dropped
rather than clipped. Clipping would invent a plausible number that nothing
downstream could distinguish from a real one.

**Ratios need a denominator that exists.** A margin on zero revenue, a return on
zero equity, and a growth rate from a zero base are all undefined rather than
large. Each returns None, and None means excluded from that ranking, never
zero-filled -- filling zero puts the companies we know least about in the middle
of every sort.

**Growth compares like with like.** Year-on-year against the same fiscal quarter,
not the previous quarter, because most businesses are seasonal and a
quarter-on-quarter figure mostly measures the calendar.

**Filing metadata is a feature.** The reporting lag and whether a figure was
later restated are both observable at the time and both say something about the
filer that the numbers themselves do not. Measured across the cached filers the
median lag is 40 days and 31% of company-periods get restated, so there is real
variation here.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass

import numpy as np

from jarvis.research.fundamentals import (
    CompanyFacts,
    XbrlFact,
    trailing_twelve_months,
)

__all__ = [
    "FEATURE_NAMES",
    "PLAUSIBLE_MARGIN",
    "FundamentalFeatures",
    "compute_features",
    "safe_ratio",
]


# An operating margin cannot exceed revenue in a normal income statement. When
# it does, the two concepts are not comparable for that filer rather than the
# company being extraordinarily profitable: banks report "revenues" excluding
# major income lines, and Bank of Hawaii comes out at 215% on the cached data.
# Admitting that number would put it at the top of any margin sort.
#
# The lower bound is loose on purpose. A development-stage company really can
# lose ten times its revenue, and that is information rather than an error.
PLAUSIBLE_MARGIN = (-10.0, 1.05)


def _bounded(value: float | None, bounds: tuple[float, float]) -> float | None:
    """None outside a range the quantity cannot occupy.

    Clipping to the bound would be worse than dropping: it invents a plausible
    number for a filer whose concepts do not line up, and nothing downstream
    could tell it from a real one.
    """
    if value is None:
        return None
    low, high = bounds
    return value if low <= value <= high else None


def safe_ratio(
    numerator: float | None,
    denominator: float | None,
    *,
    allow_negative_denominator: bool = False,
) -> float | None:
    """A ratio, or None where it has no meaning.

    A denominator at or near zero does not make the ratio large, it makes it
    undefined -- and a near-zero denominator produces an enormous number that
    dominates any cross-sectional sort while carrying no information. Negative
    denominators are refused by default because a negative-equity company's
    return on equity has the wrong sign for the wrong reason.
    """
    if numerator is None or denominator is None:
        return None
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return None
    if denominator == 0:
        return None
    if denominator < 0 and not allow_negative_denominator:
        return None
    # Guard against a denominator small enough to make the ratio meaningless.
    if abs(denominator) < 1e-9:
        return None
    result = numerator / denominator
    return float(result) if np.isfinite(result) else None


@dataclass(frozen=True)
class FundamentalFeatures:
    """One company on one date, from what was knowable then."""

    cik: str
    as_of: dt.date

    # Valuation. Yields rather than multiples, so the ordering survives zero.
    earnings_yield: float | None = None
    sales_yield: float | None = None
    book_to_market: float | None = None
    operating_cash_flow_yield: float | None = None

    # Quality.
    return_on_equity: float | None = None
    return_on_assets: float | None = None
    operating_margin: float | None = None
    accruals: float | None = None

    # Growth, year on year against the same fiscal period.
    revenue_growth: float | None = None
    earnings_growth: float | None = None

    # Balance sheet.
    debt_to_equity: float | None = None
    cash_to_assets: float | None = None

    # Filing behaviour, observable at the time and not in the numbers.
    reporting_lag_days: float | None = None
    reporting_lag_change: float | None = None
    was_restated: float | None = None

    # Provenance for auditing a row back to its filings.
    market_cap: float | None = None
    latest_period_end: dt.date | None = None
    latest_filed: dt.date | None = None

    @property
    def completeness(self) -> float:
        """Share of the feature set actually computable for this row."""
        values = [getattr(self, name) for name in FEATURE_NAMES]
        return sum(1 for v in values if v is not None) / len(FEATURE_NAMES)

    def to_dict(self) -> dict:
        return asdict(self)


FEATURE_NAMES: tuple[str, ...] = (
    "earnings_yield",
    "sales_yield",
    "book_to_market",
    "operating_cash_flow_yield",
    "return_on_equity",
    "return_on_assets",
    "operating_margin",
    "accruals",
    "revenue_growth",
    "earnings_growth",
    "debt_to_equity",
    "cash_to_assets",
    "reporting_lag_days",
    "reporting_lag_change",
    "was_restated",
)


def convert_facts_to_usd(facts, currency, table):
    """Convert a fact series to USD, EACH AT ITS OWN FILING DATE.

    Component-wise rather than converting the aggregate, and the difference is
    not cosmetic. A trailing-twelve-month sum spans four filings; CNY moved
    about 7% over the last year, so converting the sum at the latest date
    carries that drift into the numerator. Converting each quarter at the rate
    on the day it was filed is what a point-in-time repository is for.

    A fact whose rate is unavailable is DROPPED, not carried at its face value.
    Keeping it would mix currencies inside one sum, which is a subtler version
    of the bug this whole path exists to fix -- and it would look like a number.
    """
    from dataclasses import replace

    if not facts:
        return []
    if currency is None or currency.lower() == "usd":
        return list(facts)

    converted = []
    for fact in facts:
        usd = table.to_usd(fact.value, currency, fact.filed)
        if usd is None:
            continue
        converted.append(replace(fact, value=usd, unit="USD"))
    return converted


def _ttm(
    company: CompanyFacts,
    chain: str,
    as_of: dt.date,
    *,
    currency: str | None = None,
    fx=None,
) -> float | None:
    """Trailing twelve months for a flow concept, via the filer's own concept.

    The concept is resolved once through the chain and then held fixed, so the
    twelve months are not assembled from two different concepts either side of a
    taxonomy change.
    """
    concept = company.reported_concept(chain, as_of)
    if concept is None:
        return None
    history = company.history(concept, as_of)
    if fx is not None:
        history = convert_facts_to_usd(history, currency, fx)
    return trailing_twelve_months(history, as_of)


def _instant(
    company: CompanyFacts,
    chain: str,
    as_of: dt.date,
    *,
    currency: str | None = None,
    fx=None,
) -> float | None:
    """Latest balance-sheet value known on `as_of`, in USD when asked."""
    found = company.first_available(chain, as_of)
    if found is None:
        return None
    if fx is None or currency is None or currency.lower() == "usd":
        return found.value
    return fx.to_usd(found.value, currency, found.filed)


def _year_on_year(
    company: CompanyFacts, chain: str, as_of: dt.date
) -> float | None:
    """Growth against the same fiscal period a year earlier.

    Matched by period length and by an end date roughly 365 days back, so a
    seasonal business is compared with its own comparable quarter rather than
    with the previous one.
    """
    concept = company.reported_concept(chain, as_of)
    if concept is None:
        return None
    history = [f for f in company.history(concept, as_of) if not f.is_instant]
    if len(history) < 2:
        return None

    latest = history[-1]
    span = latest.period_days
    if span is None:
        return None

    target = latest.period_end - dt.timedelta(days=365)
    candidates = [
        f
        for f in history[:-1]
        if f.period_days is not None
        and abs(f.period_days - span) <= 15
        and abs((f.period_end - target).days) <= 25
    ]
    if not candidates:
        return None
    prior = min(candidates, key=lambda f: abs((f.period_end - target).days))
    # A negative or zero base makes the growth rate meaningless: shrinking from
    # -10 to -5 is not -50% growth in any useful sense.
    return safe_ratio(latest.value - prior.value, abs(prior.value))


def _lag_features(
    company: CompanyFacts, as_of: dt.date
) -> tuple[float | None, float | None, float | None, XbrlFact | None]:
    """Reporting lag, its change, and whether the last figure was restated.

    A lag that lengthens against a filer's own history is one of the few genuinely
    informative things in filing metadata, so it is measured relative to that
    filer rather than to a cross-sectional norm.
    """
    concept = company.reported_concept("assets", as_of) or company.reported_concept(
        "net_income", as_of
    )
    if concept is None:
        return None, None, None, None
    history = company.history(concept, as_of)
    if not history:
        return None, None, None, None

    latest = history[-1]
    lag = float(latest.reporting_lag_days)

    prior_lags = [float(f.reporting_lag_days) for f in history[:-1][-8:]]
    change = (
        lag - float(np.median(prior_lags)) if len(prior_lags) >= 3 else None
    )
    restated = float(company.was_restated(concept, latest.period_end))
    return lag, change, restated, latest


def compute_features(
    company: CompanyFacts,
    as_of: dt.date,
    price: float | None = None,
    shares_outstanding: float | None = None,
    *,
    reporting_currency: str | None = None,
    fx=None,
    split_events=None,
    price_basis: dt.date | None = None,
) -> FundamentalFeatures:
    """Every feature for one company on one date.

    `price` and `shares_outstanding` are optional: without them the valuation
    yields are None and the quality, growth and filing features still compute.
    That is deliberate -- a missing price should not silently remove a company
    from a quality screen.

    **`fx` closes ledger 46.** A foreign private issuer files in its home
    currency while `market_cap` is `price * shares` in USD, so the four
    market-cap ratios divide one currency by another and inflate by the exchange
    rate -- TCOM at a 126% earnings yield, a 7x error. Passing an `FxTable` and
    the filer's declared `reporting_currency` converts each fact at its OWN
    filing date first.

    ONLY the four market-cap ratios use converted figures. `return_on_equity`,
    `operating_margin`, `accruals`, `debt_to_equity`, `cash_to_assets` and both
    growth rates are filing-over-filing: the same currency appears top and
    bottom and CANCELS, so they are computed from the native values.

    That separation is load-bearing rather than tidy. Conversion drops any fact
    whose rate is unavailable, so feeding converted values into a cancelling
    ratio can leave its numerator and denominator summing different periods --
    BABA's operating margin moved when it should have been untouchable, which is
    how this was found.

    Omitting `fx` preserves the previous behaviour exactly, so every existing
    caller keeps computing what it computed before.

    **`split_events` puts the filed share count on the price's split basis.**
    A count filed before a split is in pre-split shares; a back-adjusted price
    has divided out every split after its own date. Pass the bar store's split
    events and, for a back-adjusted series, `price_basis` (its last bar date).
    See `jarvis.research.share_basis`. Omitted, the count is used as filed, as
    before -- which is wrong across any split, so new callers should pass them.
    """
    # TWO sets of figures, and the separation is load-bearing.
    #
    # The native ones feed every filing-over-filing ratio, where the same
    # currency appears top and bottom and cancels. The converted ones feed only
    # the four market-cap ratios, where a filing figure meets a USD price.
    #
    # Computing the cancelling ratios from CONVERTED values looks harmless and
    # is not: conversion drops any fact whose rate is unavailable, so a dropped
    # revenue quarter beside a kept operating-income quarter leaves two TTM sums
    # covering different periods, and the ratio moves. Caught by an assertion on
    # BABA, whose operating margin shifted when it should have been untouchable.
    revenue = _ttm(company, "revenue", as_of)
    net_income = _ttm(company, "net_income", as_of)
    operating_income = _ttm(company, "operating_income", as_of)
    operating_cash_flow = _ttm(company, "operating_cash_flow", as_of)

    assets = _instant(company, "assets", as_of)
    liabilities = _instant(company, "liabilities", as_of)
    equity = _instant(company, "equity", as_of)
    cash = _instant(company, "cash", as_of)

    if fx is not None and reporting_currency and reporting_currency.lower() != "usd":
        kw = {"currency": reporting_currency, "fx": fx}
        usd_revenue = _ttm(company, "revenue", as_of, **kw)
        usd_net_income = _ttm(company, "net_income", as_of, **kw)
        usd_ocf = _ttm(company, "operating_cash_flow", as_of, **kw)
        usd_equity = _instant(company, "equity", as_of, **kw)
    else:
        usd_revenue, usd_net_income = revenue, net_income
        usd_ocf, usd_equity = operating_cash_flow, equity

    if shares_outstanding is None:
        found = company.first_available("shares_outstanding", as_of)
        shares_outstanding = found.value if found is not None else None
        if found is not None and split_events:
            from jarvis.research.share_basis import shares_on_basis

            shares_outstanding = shares_on_basis(
                found.value,
                concept=found.concept,
                period_end=found.period_end,
                filed=found.filed,
                as_of=as_of,
                events=split_events,
                basis=price_basis,
            ).value
    market_cap = (
        price * shares_outstanding
        if price is not None and shares_outstanding is not None
        else None
    )

    lag, lag_change, restated, latest = _lag_features(company, as_of)

    return FundamentalFeatures(
        cik=company.cik,
        as_of=as_of,
        # The four that divide a filing figure by a USD price. Only these.
        earnings_yield=safe_ratio(usd_net_income, market_cap),
        sales_yield=safe_ratio(usd_revenue, market_cap),
        book_to_market=safe_ratio(usd_equity, market_cap),
        operating_cash_flow_yield=safe_ratio(usd_ocf, market_cap),
        return_on_equity=safe_ratio(net_income, equity),
        return_on_assets=safe_ratio(net_income, assets),
        operating_margin=_bounded(
            safe_ratio(operating_income, revenue), PLAUSIBLE_MARGIN
        ),
        # The accrual anomaly: earnings a company reports but has not collected.
        # Positive accruals have historically predicted weaker forward returns.
        accruals=safe_ratio(
            (net_income - operating_cash_flow)
            if net_income is not None and operating_cash_flow is not None
            else None,
            assets,
        ),
        revenue_growth=_year_on_year(company, "revenue", as_of),
        earnings_growth=_year_on_year(company, "net_income", as_of),
        debt_to_equity=safe_ratio(liabilities, equity),
        cash_to_assets=safe_ratio(cash, assets),
        reporting_lag_days=lag,
        reporting_lag_change=lag_change,
        was_restated=restated,
        market_cap=market_cap,
        latest_period_end=latest.period_end if latest else None,
        latest_filed=latest.filed if latest else None,
    )
