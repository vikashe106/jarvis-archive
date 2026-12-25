"""Two-source fundamentals: SEC first, a free vendor as the check.

The research playbook's zero-fabrication contract says a decision-critical
number needs two sources. This is that rule for company financials.

**SEC is the value; the vendor is the check.** Precedence for company claims is
filing > reporting > aggregator, so the figure reported is always the one parsed
from EDGAR `companyfacts`, cited by form, filing date and accession number. The
vendor never replaces it. A disagreement is shown, with both numbers, and left
for a human: resolving it automatically would mean picking whichever number
looked better.

**What a check actually catches.** Every vendor here ultimately reads the same
filings, so agreement does not prove the filing is right. What it does catch is
everything between the filing and the number: the wrong concept in a fallback
chain, a year-to-date figure taken for a quarter, one share class taken for the
company, a foreign filer's currency, a stale cache. Those are exactly the errors
this project has shipped before (ledger 46; the multi-class share counts in
`apex/sharecount.py`), and none of them raises.

**Same period or no comparison.** A vendor's TTM and ours can differ only
because they end on different dates. So periods are matched on the period end
(within a few days) and compared figure by figure: the latest fiscal year and
the latest quarter. A vendor period with no SEC counterpart means the local
cache is behind, and is reported as such rather than as a disagreement.

**Vendor chain**, all free tiers, each behind `FreeStack`'s budget meter:

  annual    FMP income + cash-flow statements  ->  Finnhub financials-reported
  quarter   FMP income statement (Finnhub's quarterly is year-to-date and lags)
  shares    Finnhub profile

Alpha Vantage is not in the chain: its company overview became a premium
endpoint (checked 2026-11-28). When every vendor is unavailable the result is
SEC_ONLY, never a guess.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from jarvis.research.fundamentals import (
    ANNUAL_FORMS,
    CONCEPT_CHAINS,
    QUARTERLY_FORMS,
    CompanyFacts,
    XbrlFact,
    reporting_currency,
)

__all__ = [
    "METRICS",
    "Check",
    "CrossCheck",
    "VendorPeriod",
    "cross_check",
    "finnhub_annual_periods",
    "finnhub_shares",
    "fmp_periods",
]

#: Concept chains per metric. Revenue, income and cash flow reuse the research
#: module's chains so there is one definition of "revenue" in the project.
METRICS: dict[str, tuple[str, ...]] = {
    "revenue": CONCEPT_CHAINS["revenue"],
    "net_income": CONCEPT_CHAINS["net_income"],
    "eps_diluted": ("us-gaap:EarningsPerShareDiluted", "ifrs-full:DilutedEarningsLossPerShare"),
    "operating_cash_flow": CONCEPT_CHAINS["operating_cash_flow"],
}
PER_SHARE = {"eps_diluted"}

#: Relative tolerance. Statement figures should match to the dollar; the slack
#: is for vendors that round to thousands. EPS also gets an absolute cent,
#: because filings round it to two decimals.
REL_TOL = 0.005
EPS_ABS_TOL = 0.011
SHARES_REL_TOL = 0.03  # cover-page date and vendor date differ by weeks
PERIOD_MATCH_DAYS = 4
#: A vendor's latest period older than this checks history, not the present.
MAX_VENDOR_AGE_DAYS = 500
STATEMENT_FORMS = ANNUAL_FORMS | QUARTERLY_FORMS

AGREE = "AGREE"
DISAGREE = "DISAGREE"
SEC_ONLY = "SEC_ONLY"
VENDOR_ONLY = "VENDOR_ONLY"


@dataclass(frozen=True)
class VendorPeriod:
    kind: str  # "FY" or "Q"
    period_end: dt.date
    values: dict[str, float]
    source: str
    label: str = ""  # vendor's own name for the period, e.g. "Q4"
    #: The concept the vendor read each value from, where it says.
    concepts: dict[str, str] = field(default_factory=dict)


@dataclass
class Check:
    metric: str
    period: str
    sec: float | None
    vendor: float | None
    status: str
    sec_source: str = ""
    vendor_source: str = ""
    note: str = ""

    @property
    def difference(self) -> float | None:
        if self.sec is None or self.vendor is None:
            return None
        scale = max(abs(self.sec), abs(self.vendor))
        return 0.0 if scale == 0 else (self.vendor - self.sec) / scale


@dataclass
class CrossCheck:
    symbol: str
    company: str
    currency: str
    checks: list[Check] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def disagreements(self) -> list[Check]:
        return [c for c in self.checks if c.status == DISAGREE]

    def verdict(self) -> str:
        if self.disagreements:
            return f"{len(self.disagreements)} DISAGREEMENT(S): check the filing before using these"
        compared = [c for c in self.checks if c.status == AGREE]
        if not compared:
            return "NOT CROSS-CHECKED: single source only"
        return f"{len(compared)} of {len(self.checks)} figures confirmed by a second source"

    def render(self) -> str:
        out = [f"{self.symbol}  {self.company}  (reports in {self.currency})", f"  {self.verdict()}"]
        out.append(f"  {'metric':<20}{'period':<20}{'SEC':>18}{'vendor':>18}{'diff':>9}  status")
        for c in self.checks:
            diff = "" if c.difference is None else f"{c.difference * 100:+.2f}%"
            out.append(f"  {c.metric:<20}{c.period:<20}{_fmt(c.sec, c.metric):>18}"
                       f"{_fmt(c.vendor, c.metric):>18}{diff:>9}  {c.status}")
            if c.note:
                out.append(f"      {c.note}")
        sources = sorted({c.sec_source for c in self.checks if c.sec_source})
        vendors = sorted({c.vendor_source for c in self.checks if c.vendor_source})
        for s in sources:
            out.append(f"  SEC: {s}")
        for v in vendors:
            out.append(f"  check: {v}")
        out.extend(f"  {n}" for n in self.notes)
        return "\n".join(out)


def _fmt(value: float | None, metric: str) -> str:
    if value is None:
        return "-"
    if metric in PER_SHARE:
        return f"{value:,.2f}"
    if abs(value) >= 1e9:
        return f"{value / 1e9:,.3f}B"
    if abs(value) >= 1e6:
        return f"{value / 1e6:,.2f}M"
    return f"{value:,.0f}"


def _agrees(metric: str, a: float, b: float) -> bool:
    if metric in PER_SHARE and abs(a - b) <= EPS_ABS_TOL:
        return True
    tol = SHARES_REL_TOL if metric == "shares_outstanding" else REL_TOL
    scale = max(abs(a), abs(b))
    return scale == 0 or abs(a - b) / scale <= tol


# ---------------------------------------------------------------------------
# The SEC side


def _unit_ok(metric: str, fact: XbrlFact, currency: str) -> bool:
    unit = fact.unit.lower()
    if metric in PER_SHARE:
        return unit.endswith("/shares")
    if metric == "shares_outstanding":
        return unit == "shares"
    return unit == currency.lower()


def _near(a: dt.date, b: dt.date) -> bool:
    return abs((a - b).days) <= PERIOD_MATCH_DAYS


def _cite(fact: XbrlFact) -> str:
    return f"{fact.form} filed {fact.filed}, accession {fact.accession}"


def sec_versions(company: CompanyFacts, metric: str, kind: str, period_end: dt.date,
                 currency: str) -> list[XbrlFact]:
    """Every filed version of one period's figure, for the first concept in the
    chain that reports that period. Oldest filing first."""
    for concept in METRICS[metric]:
        found = [
            f for f in company.facts
            if f.concept == concept and _unit_ok(metric, f, currency) and _near(f.period_end, period_end)
            and (f.is_annual if kind == "FY" else f.is_quarterly)
        ]
        if found:
            # A proxy statement (DEF 14A) re-tags net income for pay-versus-
            # performance tables. It is the same number at best and should
            # never be the one cited when the 10-K or 10-Q carries it.
            statements = [f for f in found if f.form in STATEMENT_FORMS]
            return sorted(statements or found, key=lambda f: f.filed)
    return []


def _derived_q4(company: CompanyFacts, metric: str, period_end: dt.date,
                currency: str) -> tuple[float, str] | None:
    """Fourth quarter = fiscal year minus nine months year-to-date.

    Filers do not tag a standalone Q4; the 10-K carries the year and the third
    10-Q carries nine months, so the quarter exists only as the difference.
    Not done for EPS, which does not subtract (the share count moves).
    """
    if metric in PER_SHARE:
        return None
    annual = sec_versions(company, metric, "FY", period_end, currency)
    if not annual:
        return None
    year = annual[-1]
    for concept in (year.concept,):
        nine = [
            f for f in company.facts
            if f.concept == concept and f.unit == year.unit and f.period_start is not None
            and year.period_start is not None and _near(f.period_start, year.period_start)
            and 255 <= (f.period_days or 0) <= 285
        ]
        if nine:
            ytd = max(nine, key=lambda f: f.filed)
            return year.value - ytd.value, f"{_cite(year)} less {_cite(ytd)}"
    return None


def _explain(company: CompanyFacts, metric: str, vp: VendorPeriod, vendor_value: float,
             currency: str, used: XbrlFact) -> str:
    """Name another concept in the chain that matches the vendor, if one does.

    Most disagreements are a choice of concept, not a wrong number: a filer can
    tag both the ASC 606 contract revenue and a broader total, and the chain's
    specificity order picks the narrower one.
    """
    for concept in METRICS[metric]:
        if concept == used.concept:
            continue
        for f in company.facts:
            if (f.concept == concept and _unit_ok(metric, f, currency) and _near(f.period_end, vp.period_end)
                    and (f.is_annual if vp.kind == "FY" else f.is_quarterly)
                    and _agrees(metric, f.value, vendor_value)):
                return (f"SEC used {used.concept}; the same filing's {concept} is "
                        f"{_fmt(f.value, metric)}, which matches the vendor")
    vendor_concept = vp.concepts.get(metric)
    return f"SEC used {used.concept}" + (f"; vendor used {vendor_concept}" if vendor_concept else "")


def latest_shares(company: CompanyFacts) -> XbrlFact | None:
    """The newest cover-page share count, `dei:EntityCommonStockSharesOutstanding`.

    For a multi-class filer this can be ONE class. That is a known trap and the
    cross-check is how it shows up: the vendor's company-wide count disagrees.
    """
    found = [f for f in company.facts
             if f.concept == "dei:EntityCommonStockSharesOutstanding" and f.unit == "shares"]
    if not found:
        return None
    newest = max((f.filed, f.period_end) for f in found)
    same = [f for f in found if (f.filed, f.period_end) == newest]
    # Several different values on one cover page are several share classes.
    # Neither summing nor picking one is safe without knowing the classes, so
    # the caller is told and the figure is left for the vendor to contradict.
    return max(same, key=lambda f: f.value)


def cover_page_values(company: CompanyFacts) -> int:
    """How many different share counts the newest cover page carries."""
    found = [f for f in company.facts
             if f.concept == "dei:EntityCommonStockSharesOutstanding" and f.unit == "shares"]
    if not found:
        return 0
    newest = max((f.filed, f.period_end) for f in found)
    return len({f.value for f in found if (f.filed, f.period_end) == newest})


# ---------------------------------------------------------------------------


def cross_check(
    symbol: str,
    company: CompanyFacts,
    periods: Sequence[VendorPeriod],
    *,
    vendor_shares: tuple[float, str] | None = None,
    as_of: dt.date | None = None,
) -> CrossCheck:
    """Compare SEC figures with each vendor period, metric by metric."""
    currency = reporting_currency(company)
    result = CrossCheck(symbol=symbol, company=company.name, currency=currency)
    if currency not in ("USD", "UNKNOWN"):
        result.notes.append(
            f"Reports in {currency}, not USD: any ratio against a USD price needs FX conversion."
        )

    newest_filed = max((f.filed for f in company.facts), default=None)
    today = as_of or dt.date.today()
    fresh = []
    for vp in periods:
        if (today - vp.period_end).days > MAX_VENDOR_AGE_DAYS:
            result.notes.append(f"Ignored {vp.source}: its latest period ends {vp.period_end}, "
                                f"too old to check current figures.")
        else:
            fresh.append(vp)
    periods = fresh
    for vp in periods:
        label = f"{vp.label or vp.kind} {vp.period_end}"
        for metric, vendor_value in vp.values.items():
            if metric not in METRICS:
                continue
            versions = sec_versions(company, metric, vp.kind, vp.period_end, currency)
            check = Check(metric=metric, period=label, sec=None, vendor=vendor_value,
                          status=VENDOR_ONLY, vendor_source=vp.source)
            if versions:
                latest = versions[-1]
                check.sec, check.sec_source = latest.value, f"{latest.concept}: {_cite(latest)}"
            elif vp.kind == "Q":
                derived = _derived_q4(company, metric, vp.period_end, currency)
                if derived:
                    check.sec, check.sec_source = derived[0], f"derived Q4: {derived[1]}"
            if check.sec is None:
                behind = newest_filed is None or newest_filed < vp.period_end
                # Usually not a stale cache: vendors publish a quarter from the
                # earnings release (an 8-K) days or weeks before the 10-Q that
                # tags it. NVDA's Q3 FY2027 was exactly this on 2026-11-28.
                check.note = (
                    f"no 10-Q/10-K for this period in the SEC data (filed through "
                    f"{newest_filed}); the vendor figure likely comes from an earnings "
                    f"release, not yet a filing" if behind
                    else "SEC has no figure for this period"
                )
            elif _agrees(metric, check.sec, vendor_value):
                check.status = AGREE
            elif any(_agrees(metric, v.value, vendor_value) for v in versions[:-1]):
                check.status = AGREE
                check.note = "vendor shows an earlier filed version; the latest filing revised it"
            else:
                check.status = DISAGREE
                check.note = _explain(company, metric, vp, vendor_value, currency, versions[-1])
            result.checks.append(check)

    if not periods:
        result.notes.append("No usable vendor period: these figures are single-source.")
        result.checks.extend(_sec_only(company, currency))

    shares = latest_shares(company)
    if shares is not None or vendor_shares is not None:
        check = Check(
            metric="shares_outstanding",
            period=f"cover {shares.period_end}" if shares else "latest",
            sec=shares.value if shares else None,
            vendor=vendor_shares[0] if vendor_shares else None,
            status=SEC_ONLY if vendor_shares is None else VENDOR_ONLY,
            sec_source=f"dei:EntityCommonStockSharesOutstanding: {_cite(shares)}" if shares else "",
            vendor_source=vendor_shares[1] if vendor_shares else "",
        )
        if shares is not None and vendor_shares is not None:
            check.status = AGREE if _agrees("shares_outstanding", shares.value, vendor_shares[0]) else DISAGREE
            if check.status == DISAGREE:
                check.note = ("a multi-class filer's cover page may count one class; "
                              "check the 10-K cover before using a market cap")
        if cover_page_values(company) > 1:
            check.note = (check.note + "; " if check.note else "") + (
                "the cover page lists several counts (share classes): showing the largest, "
                "company total UNKNOWN from this source")
        result.checks.append(check)
    return result


def _sec_only(company: CompanyFacts, currency: str) -> list[Check]:
    """The latest fiscal year's figures from SEC alone, marked as unchecked."""
    annual = [f for f in company.facts if f.is_annual and f.form in STATEMENT_FORMS
              and f.concept in METRICS["revenue"] and _unit_ok("revenue", f, currency)]
    if not annual:
        return []
    end = max(f.period_end for f in annual)
    out = []
    for metric in METRICS:
        versions = sec_versions(company, metric, "FY", end, currency)
        if versions:
            v = versions[-1]
            out.append(Check(metric=metric, period=f"FY {v.period_end}", sec=v.value, vendor=None,
                             status=SEC_ONLY, sec_source=f"{v.concept}: {_cite(v)}"))
    return out


# ---------------------------------------------------------------------------
# Vendor adapters. Each takes a FreeStack and raises ProviderUnavailable when it
# cannot serve, so the caller can fall through the chain.

_DAY = 24 * 3600


def _date(text: Any) -> dt.date:
    return dt.date.fromisoformat(str(text)[:10])


def fmp_periods(stack: Any, symbol: str) -> list[VendorPeriod]:
    """Latest fiscal year (income + cash flow) and latest quarter, from FMP."""
    key = stack.keys.get("fmp", "")
    base = "https://financialmodelingprep.com/stable"
    annual = stack._get("fmp", f"{base}/income-statement?symbol={symbol}&apikey={key}",
                        ttl=_DAY, cache_key=f"fmp:is:FY:{symbol}")
    quarter = stack._get("fmp", f"{base}/income-statement?symbol={symbol}&period=quarter&apikey={key}",
                         ttl=_DAY, cache_key=f"fmp:is:Q:{symbol}")
    cash = stack._get("fmp", f"{base}/cash-flow-statement?symbol={symbol}&apikey={key}",
                      ttl=_DAY, cache_key=f"fmp:cf:FY:{symbol}")
    out: list[VendorPeriod] = []
    if annual:
        row = max(annual, key=lambda r: r["date"])
        values = {"revenue": row.get("revenue"), "net_income": row.get("netIncome"),
                  "eps_diluted": row.get("epsDiluted")}
        flow = next((c for c in cash or [] if c.get("date") == row["date"]), None)
        if flow:
            values["operating_cash_flow"] = flow.get("netCashProvidedByOperatingActivities")
        out.append(VendorPeriod(
            "FY", _date(row["date"]), {k: float(v) for k, v in values.items() if v is not None},
            f"FMP statements, FY {row.get('fiscalYear')} filed {row.get('filingDate')}", "FY",
        ))
    if quarter:
        row = max(quarter, key=lambda r: r["date"])
        values = {"revenue": row.get("revenue"), "net_income": row.get("netIncome"),
                  "eps_diluted": row.get("epsDiluted")}
        out.append(VendorPeriod(
            "Q", _date(row["date"]), {k: float(v) for k, v in values.items() if v is not None},
            f"FMP statements, {row.get('period')} FY{row.get('fiscalYear')} filed {row.get('filingDate')}",
            str(row.get("period") or "Q"),
        ))
    return out


_FINNHUB_CONCEPTS = {
    "revenue": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "eps_diluted": ("EarningsPerShareDiluted",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
}


def finnhub_annual_periods(stack: Any, symbol: str) -> list[VendorPeriod]:
    """Latest 10-K as Finnhub parsed it. Annual only: its quarterly is year-to-date."""
    key = stack.keys.get("finnhub", "")
    data = stack._get(
        "finnhub",
        f"https://finnhub.io/api/v1/stock/financials-reported?symbol={symbol}&freq=annual&token={key}",
        ttl=_DAY, cache_key=f"finnhub:fr:annual:{symbol}",
    )
    rows = (data or {}).get("data") or []
    if not rows:
        return []
    row = max(rows, key=lambda r: r.get("endDate", ""))
    items: dict[str, float] = {}
    for section in ("ic", "cf"):
        for item in (row.get("report") or {}).get(section, []):
            name = str(item.get("concept", "")).split("_", 1)[-1]
            if item.get("value") is not None:
                items.setdefault(name, float(item["value"]))
    values: dict[str, float] = {}
    concepts: dict[str, str] = {}
    for metric, names in _FINNHUB_CONCEPTS.items():
        for n in names:
            if n in items:
                values[metric], concepts[metric] = items[n], f"us-gaap:{n}"
                break
    return [VendorPeriod(
        "FY", _date(row["endDate"]), values,
        f"Finnhub financials-reported, {row.get('form')} accession {row.get('accessNumber')}", "FY",
        concepts,
    )]


def finnhub_shares(stack: Any, symbol: str) -> tuple[float, str] | None:
    key = stack.keys.get("finnhub", "")
    data = stack._get("finnhub", f"https://finnhub.io/api/v1/stock/profile2?symbol={symbol}&token={key}",
                      ttl=_DAY, cache_key=f"finnhub:profile2:{symbol}")
    millions = (data or {}).get("shareOutstanding")
    if not millions:
        return None
    return float(millions) * 1e6, "Finnhub profile (company-wide, millions, rounded)"


# ---------------------------------------------------------------------------
# One symbol end to end: vendor chain, SEC refresh, comparison. Shared by
# `jarvis fundamentals` and `jarvis note` so both report the same check.


class Checker:
    """Holds the vendor stack, ticker map and SEC cache for a batch of symbols."""

    def __init__(self, data: Any, settings: Any, *, refresh: bool = True) -> None:
        from jarvis.providers.free_stack import from_settings
        from jarvis.research.fundamentals import FundamentalsRepository, TickerMap

        self.settings = settings
        self.refresh_enabled = refresh
        self.stack = from_settings(settings, data / "cache/free_stack")
        self.tickers = TickerMap.load(data / "reference/sec_tickers.json")
        self.repo = FundamentalsRepository(data / "fundamentals")
        self.siblings: dict[str, list[str]] = {}
        for t, c in self.tickers._by_ticker.items():
            self.siblings.setdefault(c, []).append(t)

    def _refresh(self, cik: str) -> str:
        import asyncio

        from jarvis.providers.clients import SecEdgarClient

        async def fetch() -> dict:
            async with SecEdgarClient(self.settings) as client:
                return await client.get_company_facts(cik)

        try:
            self.repo.write(cik, asyncio.run(fetch()))
            return "refreshed from SEC EDGAR"
        except Exception as exc:  # the cached copy is still a valid, older answer
            return f"SEC refresh failed ({type(exc).__name__}); using the cached filings"

    def _vendor_periods(self, symbol: str, cik: str) -> tuple[list[VendorPeriod], list[str]]:
        from jarvis.providers.free_stack import ProviderUnavailable

        tried: list[str] = []
        for ticker in [symbol] + [t for t in self.siblings.get(cik, []) if t != symbol]:
            for name, adapter in (("FMP", fmp_periods), ("Finnhub", finnhub_annual_periods)):
                try:
                    periods = adapter(self.stack, ticker)
                except ProviderUnavailable as exc:
                    tried.append(f"{name} {ticker}: {str(exc).split(':', 1)[-1].strip()[:40]}")
                    continue
                if any((dt.date.today() - p.period_end).days <= MAX_VENDOR_AGE_DAYS for p in periods):
                    return periods, tried
                tried.append(f"{name} {ticker}: latest period too old")
        return [], tried

    def check(self, symbol: str) -> CrossCheck | str:
        """The cross-check, or a one-line reason there is none."""
        from jarvis.providers.etf_sectors import fund_sector
        from jarvis.providers.free_stack import ProviderUnavailable

        symbol = symbol.upper()
        if fund_sector(symbol):
            return f"{symbol}  a fund: no company financials to check"
        cik = self.tickers.cik(symbol)
        if not cik:
            return f"{symbol}  not in the SEC ticker map: UNKNOWN"
        notes: list[str] = []
        periods, tried = self._vendor_periods(symbol, cik)
        company = self.repo.read(cik)
        newest = max((f.filed for f in company.facts), default=None) if company else None
        wanted = max((p.period_end for p in periods), default=None)
        path = self.repo.path_for(cik)
        fresh_copy = path.exists() and (dt.datetime.now().timestamp() - path.stat().st_mtime) < 12 * 3600
        behind = company is None or (wanted is not None and (newest is None or newest < wanted))
        # A vendor ahead of EDGAR is usually an earnings release with no 10-Q
        # yet, so refetching every run would download the same file for weeks.
        if self.refresh_enabled and behind and not fresh_copy:
            notes.append(self._refresh(cik))
            company = self.repo.read(cik)
        if company is None:
            return f"{symbol}  no SEC filings available: UNKNOWN"
        shares = None
        try:
            shares = finnhub_shares(self.stack, symbol)
        except ProviderUnavailable as exc:
            tried.append(f"Finnhub shares: {str(exc).split(':', 1)[-1].strip()[:40]}")
        result = cross_check(symbol, company, periods, vendor_shares=shares)
        result.notes.extend(notes)
        if tried:
            result.notes.append("vendors that could not serve: " + "; ".join(tried))
        return result
