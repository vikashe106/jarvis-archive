"""DCF sensitivity, reverse DCF and comparables, from SEC filings only.

A discounted-cash-flow value is two assumptions -- growth and the discount rate
-- dressed as a number. So this never prints one "fair value":

  reverse DCF   the growth today's price already implies. The honest question:
                not "what is it worth" but "what must happen for this price to
                be right", which needs no growth forecast at all.
  grid          value per share over growth x discount, so the reader sees how
                much of the answer is the assumption.
  comps         the same company beside peers on multiples computed the same
                way from the same filings.

**Inputs are measured; assumptions are labelled.** Free cash flow, debt, cash,
shares, revenue and income come from EDGAR `companyfacts`, each cited by form,
filing date and accession. Price comes from the bar store with its date. The
risk-free rate is FRED's 10-year Treasury yield with its date. What is *not*
measured -- the equity risk premium, terminal growth, the central growth rate --
is printed as ASSUMPTION beside every number it touches.

**One balance-sheet date.** Debt and cash are read at the newest balance-sheet
date only. A company can stop using a concept: Alphabet's `LongTermDebt` was
last tagged in its February 10-K while its September 10-Q carries the current
figure under `LongTermDebtNoncurrent`, and taking the newest value of each
concept independently would mix a February debt with September cash.

**Refusals.** Non-positive free cash flow refuses the DCF (many growth names
live there; value them another way). A balance sheet tagging no debt concept is
reported as UNVERIFIED zero, never silently. A missing input is UNKNOWN.

The two-stage model is the one in `mac/dcf.py` (growth fading linearly to the
terminal rate, Gordon terminal value), ported so it can be fed SEC inputs and
tested here; the Mac version reads yfinance.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from jarvis.research.fundamentals import (
    ANNUAL_FORMS,
    CONCEPT_CHAINS,
    QUARTERLY_FORMS,
    CompanyFacts,
    XbrlFact,
    reporting_currency,
)

__all__ = [
    "Comparable",
    "DcfInputs",
    "Sourced",
    "dcf_value",
    "implied_growth",
    "inputs_from_filings",
    "multiples",
    "sensitivity_grid",
    "ttm",
]

STATEMENT_FORMS = ANNUAL_FORMS | QUARTERLY_FORMS

#: ASSUMPTIONS -- printed wherever they are used. None of these is measured.
DEFAULT_ERP = 0.05  # equity risk premium
DEFAULT_TERMINAL_GROWTH = 0.025  # roughly long-run nominal GDP
DEFAULT_YEARS = 10
GROWTH_CAP = 0.25  # the central growth case never exceeds this

CAPEX = ("us-gaap:PaymentsToAcquirePropertyPlantAndEquipment",
         "us-gaap:PaymentsToAcquireProductiveAssets",
         "us-gaap:PaymentsForCapitalImprovements",
         "ifrs-full:PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities")
DILUTED_SHARES = ("us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding",)
#: Liquid investments counted with cash, first match at the balance-sheet date.
#: Strategic equity stakes are deliberately not counted: they are not cash.
INVESTMENTS = ("us-gaap:MarketableSecuritiesCurrent", "us-gaap:ShortTermInvestments",
               "us-gaap:AvailableForSaleSecuritiesDebtSecuritiesCurrent",
               "us-gaap:DebtSecuritiesCurrent")
#: Total debt: a single total if tagged, else the sum of the parts.
DEBT_TOTAL = ("us-gaap:LongTermDebt", "us-gaap:DebtLongtermAndShorttermCombinedAmount")
#: Noncurrent debt comes under either name: Verizon tags $142B as
#: LongTermDebtAndCapitalLeaseObligations and nothing as LongTermDebtNoncurrent,
#: and reading only the first name counted its current portion alone.
DEBT_PARTS = (("us-gaap:LongTermDebtNoncurrent", "us-gaap:LongTermDebtAndCapitalLeaseObligations",
               "us-gaap:SeniorLongTermNotes"),
              ("us-gaap:LongTermDebtCurrent", "us-gaap:DebtCurrent"),
              ("us-gaap:ShortTermBorrowings",),
              ("us-gaap:CommercialPaper",))


@dataclass(frozen=True)
class Sourced:
    """A number and where it came from. `value is None` means UNKNOWN."""

    value: float | None
    source: str

    @property
    def known(self) -> bool:
        return self.value is not None


def _cite(f: XbrlFact) -> str:
    return f"{f.concept} {f.form} filed {f.filed} ({f.accession})"


# ---------------------------------------------------------------------------
# Reading the filings


def _durations(company: CompanyFacts, concept: str, currency: str | None) -> list[XbrlFact]:
    return [f for f in company.facts
            if f.concept == concept and f.form in STATEMENT_FORMS and not f.is_instant
            and (currency is None or f.unit == currency)]


def _latest_version(facts: Sequence[XbrlFact]) -> dict[tuple, XbrlFact]:
    best: dict[tuple, XbrlFact] = {}
    for f in facts:
        key = (f.period_start, f.period_end)
        if key not in best or f.filed > best[key].filed:
            best[key] = f
    return best


def _ttm_one(company: CompanyFacts, concept: str, currency: str | None) -> tuple[Sourced, dt.date] | None:
    facts = _latest_version(_durations(company, concept, currency))
    annual = [f for f in facts.values() if f.is_annual]
    if not annual:
        return None
    year = max(annual, key=lambda f: f.period_end)
    ytd = [f for f in facts.values()
           if not f.is_annual and f.period_start is not None and year.period_start is not None
           and abs((f.period_start - year.period_end).days) <= 7 and f.period_end > year.period_end]
    if not ytd:
        return Sourced(year.value, f"FY to {year.period_end}: {_cite(year)}"), year.period_end
    now = max(ytd, key=lambda f: f.period_end)
    prior = [f for f in facts.values()
             if f.period_start is not None and f.period_days is not None
             and abs((now.period_end - f.period_end).days - 365) <= 10
             and abs(f.period_days - (now.period_days or 0)) <= 10]
    if not prior:
        return (Sourced(year.value, f"FY to {year.period_end} (no prior-year YTD to roll forward): "
                                    f"{_cite(year)}"), year.period_end)
    before = max(prior, key=lambda f: f.filed)
    return (Sourced(year.value + now.value - before.value,
                    f"TTM to {now.period_end} = FY {_cite(year)} + YTD {_cite(now)} "
                    f"- prior YTD {_cite(before)}"), now.period_end)


def ttm(company: CompanyFacts, chain: Sequence[str], *, currency: str | None = "USD") -> Sourced:
    """Trailing twelve months: last fiscal year + this year to date - last year to date.

    10-Q cash-flow statements are year-to-date and Q4 is never filed on its own,
    so four quarters rarely tile. The year plus the YTD difference is how an
    analyst builds TTM by hand, and every leg is cited. Falls back to the latest
    fiscal year (labelled so) when no later YTD exists.

    Every leg uses ONE concept. Across the chain, the concept reaching the most
    recent period wins, ties going to chain order: filers switch concepts
    mid-year (Dominion and NextEra left the first revenue concept after Q1
    2026), and taking the first concept that exists froze them at March.
    """
    best: tuple[Sourced, dt.date] | None = None
    for concept in chain:
        found = _ttm_one(company, concept, currency)
        if found and (best is None or found[1] > best[1]):
            best = found
    return best[0] if best else Sourced(None, f"UNKNOWN: none of {', '.join(chain)} filed")


def balance_sheet_date(company: CompanyFacts) -> dt.date | None:
    """Period end of the newest balance sheet (assets as of the latest filing)."""
    assets = [f for f in company.facts if f.concept in CONCEPT_CHAINS["assets"]
              and f.is_instant and f.form in STATEMENT_FORMS]
    if not assets:
        return None
    return max(assets, key=lambda f: (f.filed, f.period_end)).period_end


def _at(company: CompanyFacts, concepts: Sequence[str], date: dt.date, unit: str) -> XbrlFact | None:
    for concept in concepts:
        found = [f for f in company.facts if f.concept == concept and f.is_instant
                 and f.unit == unit and f.period_end == date and f.form in STATEMENT_FORMS]
        if found:
            return max(found, key=lambda f: f.filed)
    return None


def debt_and_cash(company: CompanyFacts, currency: str) -> tuple[Sourced, Sourced, dt.date | None]:
    date = balance_sheet_date(company)
    if date is None:
        return Sourced(None, "UNKNOWN: no balance sheet"), Sourced(None, "UNKNOWN"), None
    total = _at(company, DEBT_TOTAL, date, currency)
    if total is not None:
        debt = Sourced(total.value, f"{_cite(total)} at {date}")
    else:
        parts = [p for p in (_at(company, group, date, currency) for group in DEBT_PARTS) if p]
        if parts:
            debt = Sourced(sum(p.value for p in parts),
                           " + ".join(_cite(p) for p in parts) + f" at {date}")
        else:
            debt = Sourced(0.0, f"UNVERIFIED 0: no debt concept tagged on the {date} balance sheet")
    cash = _at(company, CONCEPT_CHAINS["cash"], date, currency)
    invest = _at(company, INVESTMENTS, date, currency)
    if cash is None:
        return debt, Sourced(None, f"UNKNOWN: no cash concept at {date}"), date
    total_cash = cash.value + (invest.value if invest else 0.0)
    src = _cite(cash) + (f" + {_cite(invest)}" if invest else " (no marketable securities tagged)")
    return debt, Sourced(total_cash, f"{src} at {date}"), date


def diluted_shares(company: CompanyFacts, *, split_events=None,
                   as_of: dt.date | None = None) -> Sourced:
    """Latest filed weighted-average diluted count, on the price's split basis.

    With `split_events` and `as_of` (the price's date), a split after the filing
    is applied so `price * shares` is one unit of account. Without them the
    count is returned as filed, which is wrong across a split.
    """
    found = [f for f in company.facts if f.concept in DILUTED_SHARES and f.unit == "shares"
             and not f.is_instant and f.form in STATEMENT_FORMS
             and (as_of is None or f.filed <= as_of)]
    if not found:
        return Sourced(None, "UNKNOWN: no diluted share count filed")
    latest = max(found, key=lambda f: (f.period_end, f.filed))
    source = f"{_cite(latest)}, period to {latest.period_end}"
    if split_events and as_of is not None:
        from jarvis.research.share_basis import shares_on_basis

        adj = shares_on_basis(latest.value, concept=latest.concept, period_end=latest.period_end,
                              filed=latest.filed, as_of=as_of, events=split_events)
        if adj.applied:
            return Sourced(adj.value, f"{source}; {adj.note}")
    return Sourced(latest.value, source)


def revenue_cagr(company: CompanyFacts, currency: str, years: int = 3) -> Sourced:
    """Compound annual revenue growth over the last `years` fiscal years."""
    for concept in CONCEPT_CHAINS["revenue"]:
        annual = {f.period_end: f for f in _latest_version(_durations(company, concept, currency)).values()
                  if f.is_annual}
        if len(annual) <= years:
            continue
        ends = sorted(annual)
        last = annual[ends[-1]]
        first = next((annual[e] for e in ends if abs((last.period_end - e).days - 365 * years) <= 20), None)
        if first is None or first.value <= 0 or last.value <= 0:
            continue
        rate = (last.value / first.value) ** (1 / years) - 1
        return Sourced(rate, f"{concept} FY {first.period_end} {first.value:,.0f} -> "
                             f"FY {last.period_end} {last.value:,.0f}")
    return Sourced(None, f"UNKNOWN: fewer than {years + 1} fiscal years of revenue")


@dataclass
class DcfInputs:
    symbol: str
    company: str
    currency: str
    price: Sourced
    shares: Sourced
    revenue_ttm: Sourced
    net_income_ttm: Sourced
    ocf_ttm: Sourced
    capex_ttm: Sourced
    debt: Sourced
    cash: Sourced
    balance_date: dt.date | None
    revenue_cagr: Sourced
    notes: list[str] = field(default_factory=list)

    @property
    def fcf(self) -> Sourced:
        if not (self.ocf_ttm.known and self.capex_ttm.known):
            return Sourced(None, "UNKNOWN: needs operating cash flow and capex")
        return Sourced(self.ocf_ttm.value - self.capex_ttm.value,  # type: ignore[operator]
                       "operating cash flow less capex, both TTM")

    @property
    def net_debt(self) -> Sourced:
        if not (self.debt.known and self.cash.known):
            return Sourced(None, "UNKNOWN")
        return Sourced(self.debt.value - self.cash.value, "debt less cash and investments")  # type: ignore[operator]

    @property
    def market_cap(self) -> Sourced:
        if not (self.price.known and self.shares.known):
            return Sourced(None, "UNKNOWN")
        return Sourced(self.price.value * self.shares.value, "price x diluted shares")  # type: ignore[operator]


def inputs_from_filings(symbol: str, company: CompanyFacts, price: Sourced, *,
                        split_events=None, price_date: dt.date | None = None) -> DcfInputs:
    currency = reporting_currency(company)
    debt, cash, date = debt_and_cash(company, currency)
    capex = ttm(company, CAPEX, currency=currency)
    out = DcfInputs(
        symbol=symbol, company=company.name, currency=currency, price=price,
        shares=diluted_shares(company, split_events=split_events, as_of=price_date),
        revenue_ttm=ttm(company, CONCEPT_CHAINS["revenue"], currency=currency),
        net_income_ttm=ttm(company, CONCEPT_CHAINS["net_income"], currency=currency),
        ocf_ttm=ttm(company, CONCEPT_CHAINS["operating_cash_flow"], currency=currency),
        capex_ttm=capex, debt=debt, cash=cash, balance_date=date,
        revenue_cagr=revenue_cagr(company, currency),
    )
    if currency != "USD":
        out.notes.append(f"Reports in {currency}: price is USD, so per-share values are not "
                         f"comparable without FX conversion. Refusing the DCF.")
    return out


# ---------------------------------------------------------------------------
# The model


def dcf_value(fcf_base: float, growth: float, discount: float, *, years: int = DEFAULT_YEARS,
              terminal_growth: float = DEFAULT_TERMINAL_GROWTH, net_debt: float = 0.0,
              shares: float = 1.0) -> float:
    """Value per share. Growth fades linearly from `growth` in year 1 to the
    terminal rate in year `years`; Gordon terminal value; equity = EV - net debt."""
    if fcf_base <= 0:
        raise ValueError("DCF not applicable: free cash flow is not positive")
    if shares <= 0:
        raise ValueError("shares must be positive")
    if discount <= terminal_growth:
        raise ValueError("discount rate must exceed terminal growth")
    pv, fcf = 0.0, float(fcf_base)
    for year in range(1, years + 1):
        g = growth + (terminal_growth - growth) * (year - 1) / (years - 1) if years > 1 else growth
        fcf *= 1 + g
        pv += fcf / (1 + discount) ** year
    terminal = fcf * (1 + terminal_growth) / (discount - terminal_growth)
    pv += terminal / (1 + discount) ** years
    return (pv - net_debt) / shares


def implied_growth(price: float, fcf_base: float, discount: float, *, net_debt: float,
                   shares: float, years: int = DEFAULT_YEARS,
                   terminal_growth: float = DEFAULT_TERMINAL_GROWTH) -> float | None:
    """Year-1 growth (fading to terminal) at which the DCF equals `price`.

    None when it lies outside -50%..+100%: the price is then not describing a
    growth path this model can express, and a clamped number would pretend it is.
    """
    def f(g: float) -> float:
        return dcf_value(fcf_base, g, discount, years=years, terminal_growth=terminal_growth,
                         net_debt=net_debt, shares=shares) - price

    lo, hi = -0.5, 1.0
    if f(lo) > 0 or f(hi) < 0:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sensitivity_grid(fcf_base: float, growth: float, discount: float, *, net_debt: float,
                     shares: float, growth_steps: Sequence[float] = (-0.04, -0.02, 0, 0.02, 0.04),
                     discount_steps: Sequence[float] = (-0.02, -0.01, 0, 0.01, 0.02),
                     terminal_growth: float = DEFAULT_TERMINAL_GROWTH
                     ) -> tuple[list[float], list[float], list[list[float | None]]]:
    growths = [growth + s for s in growth_steps]
    discounts = [discount + s for s in discount_steps]
    cells: list[list[float | None]] = []
    for g in growths:
        row: list[float | None] = []
        for d in discounts:
            try:
                row.append(dcf_value(fcf_base, g, d, terminal_growth=terminal_growth,
                                     net_debt=net_debt, shares=shares))
            except ValueError:
                row.append(None)
        cells.append(row)
    return growths, discounts, cells


def capm(rf: float, beta: float, erp: float = DEFAULT_ERP) -> float:
    return rf + beta * erp


def _week_ends(frame):
    """Last observation of each ISO week. (`resample` raises a deprecation
    warning inside pandas on this version, which the test suite treats as an
    error.)"""
    iso = frame.index.isocalendar()
    return frame.groupby([iso.year.values, iso.week.values]).tail(1)


def weekly_beta(stock, bench, *, weeks: int = 104, min_weeks: int = 52) -> Sourced:
    """Beta from weekly returns over two years: the usual convention for a cost
    of equity. Daily betas over six months (the X-ray's) answer a different,
    shorter-horizon question and are noisier for this one."""
    import pandas as pd

    frame = pd.concat({"s": stock, "b": bench}, axis=1).dropna()
    weekly = _week_ends(frame).pct_change().dropna().tail(weeks)
    if len(weekly) < min_weeks:
        return Sourced(None, f"UNKNOWN: only {len(weekly)} weeks of overlapping prices")
    cov = weekly.cov()
    beta = float(cov.loc["s", "b"] / cov.loc["b", "b"])
    return Sourced(beta, f"{len(weekly)} weekly returns to {weekly.index[-1].date()} vs benchmark")


# ---------------------------------------------------------------------------
# Comparables


@dataclass
class Comparable:
    symbol: str
    company: str
    market_cap: float | None
    ev_revenue: float | None
    pe: float | None
    fcf_yield: float | None
    net_margin: float | None
    revenue_growth: float | None
    period: str


def _ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b == 0:
        return None
    return a / b


def multiples(inp: DcfInputs) -> Comparable:
    """Valuation multiples computed identically for every company in the table.

    P/E is left UNKNOWN when TTM earnings are not positive (a negative P/E
    ranks a loss-maker as the cheapest company in the table).
    """
    mcap = inp.market_cap.value
    ev = mcap + inp.net_debt.value if mcap is not None and inp.net_debt.known else None  # type: ignore[operator]
    ni = inp.net_income_ttm.value
    return Comparable(
        symbol=inp.symbol, company=inp.company, market_cap=mcap,
        ev_revenue=_ratio(ev, inp.revenue_ttm.value),
        pe=_ratio(mcap, ni) if ni is not None and ni > 0 else None,
        fcf_yield=_ratio(inp.fcf.value, mcap),
        net_margin=_ratio(ni, inp.revenue_ttm.value),
        revenue_growth=inp.revenue_cagr.value,
        period=_period_label(inp.revenue_ttm),
    )


def median(values: Sequence[float | None]) -> float | None:
    xs = sorted(v for v in values if v is not None and math.isfinite(v))
    if not xs:
        return None
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


def latest_period_end(s: Sourced) -> dt.date | None:
    """The period end a TTM or FY figure runs to, read from its own citation."""
    import re

    m = re.search(r"(?:TTM|FY) to (\d{4}-\d{2}-\d{2})", s.source)
    return dt.date.fromisoformat(m.group(1)) if m else None


def _period_label(s: Sourced) -> str:
    end = latest_period_end(s)
    if end is None:
        return "UNKNOWN"
    return ("TTM to " if s.source.startswith("TTM") else "FY to ") + str(end)
