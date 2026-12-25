"""Point-in-time company fundamentals from SEC XBRL.

Every feature tested so far has been derived from price, which is why they all
end up proxying realised volatility. This is the other half of the input space,
and it is free, primary-source, and point-in-time by construction -- provided
one field is respected.

**`filed` is the only date that governs availability.** An XBRL fact carries
`end` (the period it describes) and `filed` (the day the filing became public).
A fiscal quarter ending 2023-12-31 is typically filed in February 2024, so a
backtest that selects on `end` is trading on figures nobody had. Every query
here gates on `filed <= as_of`, and there is no parameter to turn that off.

**Restatements are kept, not collapsed.** The same concept and period reappear
across later filings with revised values under a new accession number. The
revised figure is the better estimate of what was true; the original is what was
knowable. A backtest needs the original, so `as_of` returns the most recently
filed version *among those filed by that date*, never the newest overall. The
full history stays available for research into revision behaviour, which is a
signal in its own right.

**Duration and instant facts are different things.** Balance-sheet concepts are
instantaneous (a value at a date); income and cash-flow concepts cover a span,
and many issuers report them year-to-date rather than per quarter, so a "Q3"
revenue figure may be nine months of revenue. `period_days` is preserved so a
caller can tell a quarter from a year instead of silently summing them.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

__all__ = [
    "ANNUAL_FORMS",
    "CONCEPT_CHAINS",
    "QUARTERLY_FORMS",
    "CompanyFacts",
    "FundamentalsRepository",
    "TickerMap",
    "XbrlFact",
    "parse_company_facts",
    "reporting_currency",
    "trailing_twelve_months",
]

ANNUAL_FORMS = frozenset({"10-K", "10-K/A", "20-F", "20-F/A", "40-F"})
QUARTERLY_FORMS = frozenset({"10-Q", "10-Q/A"})

# US-GAAP concepts are not stable across time, and a feature built on a single
# concept name silently covers a fraction of the universe. Measured on 39 real
# filers: `Revenues` alone appears for 28%, because ASC 606 (effective 2018)
# moved most issuers to `RevenueFromContractWithCustomerExcludingAssessedTax`.
# Neither name is wrong; both are the same economic quantity reported under
# different taxonomy versions, so the query tries them in order.
#
# Order is by specificity, not popularity: the narrower concept comes first so a
# filer reporting both does not get the broader, less comparable one.
#
# A missing value after every fallback is frequently correct rather than a gap.
# Measured on the same 39 filers, the ones still reporting no revenue are SPACs
# and blank-cheque vehicles (no revenue by construction), pre-revenue biotech,
# and closed-end funds filing under the `cef` taxonomy. Treating those as
# missing data and imputing them would invent revenue for companies that have
# none; treating them as zero would put shells in a value screen. They should be
# excluded from a fundamental universe instead, which is a screening decision,
# not a data-repair one.
CONCEPT_CHAINS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
        "us-gaap:Revenues",
        "us-gaap:SalesRevenueNet",
        "us-gaap:SalesRevenueGoodsNet",
        "us-gaap:RevenuesNetOfInterestExpense",
        # Foreign private issuers file 20-F/40-F under IFRS, not US-GAAP, and
        # are otherwise invisible to every chain here.
        "ifrs-full:Revenue",
        "ifrs-full:RevenueFromContractsWithCustomers",
    ),
    "net_income": (
        "us-gaap:NetIncomeLoss",
        "us-gaap:ProfitLoss",
        "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic",
        "ifrs-full:ProfitLoss",
    ),
    "operating_income": (
        "us-gaap:OperatingIncomeLoss",
        "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "ifrs-full:ProfitLossFromOperatingActivities",
    ),
    "assets": ("us-gaap:Assets", "ifrs-full:Assets"),
    "liabilities": (
        "us-gaap:Liabilities",
        "us-gaap:LiabilitiesAndStockholdersEquity",
        "ifrs-full:Liabilities",
    ),
    "equity": (
        "us-gaap:StockholdersEquity",
        "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "ifrs-full:Equity",
    ),
    "cash": (
        "us-gaap:CashAndCashEquivalentsAtCarryingValue",
        "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "us-gaap:CashAndDueFromBanks",
        "ifrs-full:CashAndCashEquivalents",
    ),
    "operating_cash_flow": (
        "us-gaap:NetCashProvidedByUsedInOperatingActivities",
        "us-gaap:NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        "ifrs-full:CashFlowsFromUsedInOperatingActivities",
    ),
    "shares_outstanding": (
        "dei:EntityCommonStockSharesOutstanding",
        "us-gaap:CommonStockSharesOutstanding",
        "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding",
        "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic",
    ),
}

# A duration fact within this many days of a quarter or a year is treated as
# that period. Fiscal calendars drift: a "quarter" runs 88 to 95 days and a
# "year" 360 to 371, so exact arithmetic would reject most real filings.
_QUARTER_DAYS = (80, 100)
_YEAR_DAYS = (350, 380)


@dataclass(frozen=True, slots=True)
class XbrlFact:
    """One reported number, with everything needed to know when it was knowable."""

    concept: str
    unit: str
    value: float
    period_end: dt.date
    filed: dt.date
    form: str
    accession: str
    period_start: dt.date | None = None
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    frame: str | None = None

    @property
    def is_instant(self) -> bool:
        """Balance-sheet style: a value at a moment, not over a span."""
        return self.period_start is None

    @property
    def period_days(self) -> int | None:
        if self.period_start is None:
            return None
        return (self.period_end - self.period_start).days

    @property
    def is_quarterly(self) -> bool:
        days = self.period_days
        return days is not None and _QUARTER_DAYS[0] <= days <= _QUARTER_DAYS[1]

    @property
    def is_annual(self) -> bool:
        days = self.period_days
        return days is not None and _YEAR_DAYS[0] <= days <= _YEAR_DAYS[1]

    @property
    def reporting_lag_days(self) -> int:
        """How long after the period end the number became public.

        Worth watching in its own right: a lag that suddenly lengthens is one of
        the few genuinely informative things in filing metadata.
        """
        return (self.filed - self.period_end).days

    @property
    def is_amendment(self) -> bool:
        return self.form.endswith("/A")


def parse_company_facts(payload: dict[str, Any]) -> list[XbrlFact]:
    """Flatten the SEC `companyfacts` document into facts.

    The source nests taxonomy -> concept -> unit -> list of observations, and
    the same observation appears once per filing that reported it. Nothing is
    deduplicated here; that decision belongs to the query, which knows the
    as-of date.
    """
    facts: list[XbrlFact] = []
    taxonomies = payload.get("facts", {})
    if not isinstance(taxonomies, dict):
        return facts

    for taxonomy, concepts in taxonomies.items():
        if not isinstance(concepts, dict):
            continue
        for concept, body in concepts.items():
            units = (body or {}).get("units", {})
            if not isinstance(units, dict):
                continue
            qualified = f"{taxonomy}:{concept}"
            for unit, observations in units.items():
                if not isinstance(observations, list):
                    continue
                for observation in observations:
                    fact = _parse_observation(qualified, unit, observation)
                    if fact is not None:
                        facts.append(fact)
    return facts


def _parse_observation(concept: str, unit: str, observation: Any) -> XbrlFact | None:
    if not isinstance(observation, dict):
        return None
    # An observation without `filed` cannot be placed in time, and one without
    # `end` or `val` describes nothing. Dropping them is correct; guessing a
    # date would silently create look-ahead.
    try:
        end = dt.date.fromisoformat(observation["end"])
        filed = dt.date.fromisoformat(observation["filed"])
        value = float(observation["val"])
    except (KeyError, TypeError, ValueError):
        return None

    start_raw = observation.get("start")
    try:
        start = dt.date.fromisoformat(start_raw) if start_raw else None
    except (TypeError, ValueError):
        start = None

    return XbrlFact(
        concept=concept,
        unit=unit,
        value=value,
        period_end=end,
        filed=filed,
        form=str(observation.get("form", "")),
        accession=str(observation.get("accn", "")),
        period_start=start,
        fiscal_year=observation.get("fy"),
        fiscal_period=observation.get("fp"),
        frame=observation.get("frame"),
    )


class CompanyFacts:
    """Every fact for one company, queryable as of any date."""

    def __init__(self, cik: str, facts: Sequence[XbrlFact], name: str = "") -> None:
        self.cik = str(cik).lstrip("0").zfill(10)
        self.name = name
        # Sorted by filing date so an as-of query is a prefix scan and the
        # "latest filed by then" rule is unambiguous.
        self.facts = sorted(facts, key=lambda f: (f.filed, f.period_end, f.accession))

    def __len__(self) -> int:
        return len(self.facts)

    def concepts(self) -> set[str]:
        return {f.concept for f in self.facts}

    def available(self, as_of: dt.date, concept: str | None = None) -> list[XbrlFact]:
        """Every fact that had been filed by `as_of`.

        This is the only gate. A fact whose period ended long before `as_of` is
        still unavailable if it had not been filed.
        """
        return [
            f
            for f in self.facts
            if f.filed <= as_of and (concept is None or f.concept == concept)
        ]

    def as_of(
        self,
        concept: str,
        as_of: dt.date,
        *,
        unit: str | None = None,
        annual: bool | None = None,
        max_age_days: int | None = 550,
    ) -> XbrlFact | None:
        """The most recent value for a concept that was public on `as_of`.

        "Most recent" means the latest *period* known by then, and where the
        same period was reported more than once, the version filed most recently
        on or before `as_of`. A later restatement is deliberately not used: it
        was not knowable, and using it is the subtlest form of look-ahead in
        fundamental backtesting.

        `max_age_days` refuses a figure whose period ended more than that long
        before the query. A company that stopped filing 3 years ago should not
        keep supplying its last known revenue forever; the correct answer is
        that nothing is available.
        """
        candidates = [
            f
            for f in self.facts
            if f.concept == concept
            and f.filed <= as_of
            and (unit is None or f.unit == unit)
        ]
        if annual is True:
            candidates = [f for f in candidates if f.is_annual]
        elif annual is False:
            candidates = [f for f in candidates if f.is_quarterly]
        if max_age_days is not None:
            candidates = [
                f for f in candidates if (as_of - f.period_end).days <= max_age_days
            ]
        if not candidates:
            return None
        # Latest period first; among equal periods, the most recently filed.
        return max(candidates, key=lambda f: (f.period_end, f.filed))

    def first_available(
        self,
        chain: str | Sequence[str],
        as_of: dt.date,
        *,
        unit: str | None = None,
        annual: bool | None = None,
        max_age_days: int | None = 550,
    ) -> XbrlFact | None:
        """The first concept in a chain that this filer actually reports.

        Concept names are not stable across taxonomy versions, so a single name
        covers a fraction of the universe. Accepts a key from `CONCEPT_CHAINS`
        or an explicit sequence.

        Tries each in order and returns the first hit rather than the newest
        across all of them: a filer reporting both the narrow and broad revenue
        concepts should get the narrow one consistently, because switching
        between them mid-series creates a jump that is not economic.
        """
        concepts = (
            CONCEPT_CHAINS.get(chain, ()) if isinstance(chain, str) else tuple(chain)
        )
        if not concepts:
            raise ValueError(
                f"unknown concept chain {chain!r}; known chains are "
                f"{sorted(CONCEPT_CHAINS)}"
            )
        for concept in concepts:
            found = self.as_of(
                concept,
                as_of,
                unit=unit,
                annual=annual,
                max_age_days=max_age_days,
            )
            if found is not None:
                return found
        return None

    def reported_concept(self, chain: str | Sequence[str], as_of: dt.date) -> str | None:
        """Which concept in the chain this filer uses. Needed for consistency.

        A series assembled from two different concepts at different dates has a
        discontinuity at the switch that is a taxonomy artefact, not news.
        """
        found = self.first_available(chain, as_of)
        return found.concept if found else None

    def history(
        self, concept: str, as_of: dt.date, *, unit: str | None = None
    ) -> list[XbrlFact]:
        """One value per period, each as it was known on `as_of`.

        Deduplicated by period, keeping the version filed most recently by the
        as-of date, so this is the series a strategy could have computed then.
        """
        chosen: dict[dt.date, XbrlFact] = {}
        for fact in self.facts:
            if fact.concept != concept or fact.filed > as_of:
                continue
            if unit is not None and fact.unit != unit:
                continue
            existing = chosen.get(fact.period_end)
            if existing is None or fact.filed > existing.filed:
                chosen[fact.period_end] = fact
        return [chosen[k] for k in sorted(chosen)]

    def revisions(self, concept: str, period_end: dt.date) -> list[XbrlFact]:
        """Every version of one period's figure, oldest filing first.

        How much a company revises, and in which direction, is a research
        question this makes answerable.
        """
        return sorted(
            (
                f
                for f in self.facts
                if f.concept == concept and f.period_end == period_end
            ),
            key=lambda f: f.filed,
        )

    def was_restated(
        self, concept: str, period_end: dt.date, *, as_of: dt.date | None = None,
        selected: XbrlFact | None = None,
    ) -> bool:
        """Compare like-for-like facts known at the cutoff, in filing order."""
        seen: dict[tuple[str, dt.date | None], tuple[dt.date, float]] = {}
        for fact in self.revisions(concept, period_end):
            if as_of is not None and fact.filed > as_of:
                continue
            key = (fact.unit, fact.period_start)
            if selected is not None and key != (selected.unit, selected.period_start):
                continue
            prior = seen.get(key)
            value = round(fact.value, 6)
            if prior is None:
                seen[key] = (fact.filed, value)
            elif prior[0] < fact.filed and prior[1] != value:
                return True
        return False


# Units that appear on monetary-looking concepts but are not currencies.
_NON_CURRENCY_UNITS = frozenset({"shares", "pure", "usd/shares"})

# Concepts whose unit actually indicates what the filer reports in. A segment
# note in a foreign currency does not make the filer a foreign reporter, so the
# vote is restricted to the core statements.
_CURRENCY_BEARING = (
    "revenue",
    "netincome",
    "operatingincome",
    "assets",
    "stockholdersequity",
    "netcashprovided",
)


def reporting_currency(company: CompanyFacts) -> str:
    """The currency the company states its own core financials in.

    Decided by majority of monetary observations on the core statements rather
    than by presence anywhere, because a US filer can report a handful of
    foreign-currency facts in a segment note without those being the numbers
    anyone values it on. Returns "UNKNOWN" when nothing qualifies.

    **This is the authoritative answer to the ledger-46 question and it is free.**
    Foreign private issuers file in their own currency, `parse_company_facts`
    pools every unit into one fact list, and a CNY numerator over a USD market
    cap inflates every market-cap ratio by the exchange rate. The unit the filer
    tagged is the ground truth for which names that applies to.

    Measured against Tiingo's declared `reportingCurrency` on the scanned
    universe, the two agree on every case checked, including the hard ones --
    BZ/CNY, ASX/TWD, TAL/USD. The advantage of this one is coverage: it answers
    for every company in the local cache, including the OTC foreign ordinaries
    Tiingo's meta does not list at all, where the only alternative was guessing
    from the shape of the ticker. That guess was wrong for Millicom and
    ArcelorMittal, both of which tag USD.
    """
    counts: dict[str, int] = {}
    for fact in getattr(company, "facts", ()):
        unit = str(getattr(fact, "unit", "")).lower()
        if unit in _NON_CURRENCY_UNITS or "/" in unit or not unit:
            continue
        if not any(key in fact.concept.lower() for key in _CURRENCY_BEARING):
            continue
        counts[unit.upper()] = counts.get(unit.upper(), 0) + 1
    if not counts:
        return "UNKNOWN"
    return max(counts.items(), key=lambda kv: kv[1])[0]


def primary_ticker_map(
    symbols: Iterable[str],
    cik_of: Callable[[str], str | None],
    volumes: Mapping[str, float] | None = None,
) -> dict[str, str]:
    """CIK to the ticker that should represent it: the most traded one.

    **"First symbol wins" was choosing badly for 219 of 2,263 CIKs, 9.7%.**
    Callers iterated the bar store in alphabetical order and kept the first
    ticker mapping to each CIK, and alphabetical position has nothing to do with
    where a company actually trades. Two distinct failures came out of it.

    *Wrong listing for the right company.* Deutsche Bank was priced off ADZCF,
    an illiquid OTC foreign-ordinary line, rather than DB, its NYSE ADR; Amcor
    off AMCCF rather than AMCR. The fundamentals are right and the price comes
    from a line that barely trades, so every market-cap ratio is divided by the
    wrong denominator.

    *Funds inheriting an operating company's CIK.* An ETN is issued by a bank
    and files under that bank's CIK. AMJB, a JPMorgan ETN, was scored with
    JPMorgan Chase's financials and returned an earnings yield of 56.8%. AGQ, a
    leveraged silver ETF, was scored against PROSHARES TRUST II at 16.5% --
    inside the plausibility band, so it passed straight into the ranking. AIQD
    drew on Bank of Montreal.

    Ranking by dollar volume fixes both at once and needs no special case for
    funds: the most-traded ticker on JPMorgan's CIK is JPM, not an ETN issued
    against it, so the bank is scored correctly and the ETN simply stops being
    the representative.

    A symbol absent from `volumes` sorts below every symbol present. Ties keep
    the FIRST candidate, because `max` returns the first maximal element and the
    callers iterate alphabetically -- so a CIK whose tickers are all unknown to
    the volume map keeps exactly the ticker the old first-wins code gave it.
    That equivalence is asserted in the tests; getting it backwards would
    silently re-point every uncovered CIK at a different ticker.
    """
    volumes = volumes or {}
    candidates: dict[str, list[str]] = {}
    for symbol in symbols:
        cik = cik_of(symbol)
        if cik:
            candidates.setdefault(cik, []).append(symbol)
    return {
        cik: max(tickers, key=lambda s: volumes.get(s, -1.0))
        for cik, tickers in candidates.items()
    }


def trailing_twelve_months(
    facts: Iterable[XbrlFact], as_of: dt.date, *, tolerance_days: int = 45
) -> float | None:
    """TTM from period facts known by `as_of`, or None when it cannot be built.

    Prefers a single annual figure. Falls back to four consecutive quarters,
    but only if they are genuinely consecutive and genuinely quarterly -- many
    issuers report year-to-date figures, so naively adding four "quarterly"
    rows can count the first quarter four times.

    Returning None is a normal outcome and better than a number assembled from
    periods that do not tile.
    """
    usable = [f for f in facts if f.filed <= as_of and not f.is_instant]
    if not usable:
        return None

    annual = [f for f in usable if f.is_annual]
    if annual:
        latest = max(annual, key=lambda f: (f.period_end, f.filed))
        if (as_of - latest.period_end).days <= 365 + tolerance_days:
            return latest.value

    quarters: dict[dt.date, XbrlFact] = {}
    for fact in usable:
        if not fact.is_quarterly:
            continue
        existing = quarters.get(fact.period_end)
        if existing is None or fact.filed > existing.filed:
            quarters[fact.period_end] = fact

    ordered = [quarters[k] for k in sorted(quarters, reverse=True)][:4]
    if len(ordered) < 4:
        return None

    # The four must tile a year without gaps or overlaps.
    ordered.reverse()
    for earlier, later in pairwise(ordered):
        if later.period_start is None or earlier.period_end is None:
            return None
        if abs((later.period_start - earlier.period_end).days) > 5:
            return None
    span = (ordered[-1].period_end - ordered[0].period_start).days  # type: ignore[operator]
    if not _YEAR_DAYS[0] <= span <= _YEAR_DAYS[1]:
        return None
    return float(sum(f.value for f in ordered))


class TickerMap:
    """Ticker to CIK, from the SEC's own published mapping.

    Deliberately not inferred from anything else: CIK is the only stable company
    identifier across ticker changes, and a wrong mapping attaches one company's
    financials to another's price series, which produces a plausible and
    completely fictitious backtest.
    """

    def __init__(self, mapping: dict[str, str]) -> None:
        self._by_ticker = {k.upper(): v for k, v in mapping.items()}

    @classmethod
    def from_payload(cls, payload: Any) -> TickerMap:
        """Parse `company_tickers.json`, which is keyed by row index."""
        rows = payload.values() if isinstance(payload, dict) else payload
        mapping: dict[str, str] = {}
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            ticker = row.get("ticker")
            cik = row.get("cik_str", row.get("cik"))
            if ticker and cik is not None:
                mapping[str(ticker).upper()] = str(cik).lstrip("0").zfill(10)
        return cls(mapping)

    @classmethod
    def load(cls, path: Path) -> TickerMap:
        """Read either the SEC's own file or one this class saved.

        The two shapes differ -- the SEC keys rows by index and nests
        `{"cik_str": ..., "ticker": ...}`, while `save` writes a flat
        ticker-to-CIK mapping -- so `load` distinguishes them rather than
        assuming. Without this a saved map could not be read back, which is
        exactly the bug a round-trip test caught.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(payload, dict) and all(
            isinstance(v, str) for v in payload.values()
        ):
            return cls(payload)
        return cls.from_payload(payload)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self._by_ticker), encoding="utf-8")

    def cik(self, ticker: str) -> str | None:
        return self._by_ticker.get(ticker.upper())

    def __len__(self) -> int:
        return len(self._by_ticker)


class FundamentalsRepository:
    """Local cache of raw `companyfacts` documents.

    The raw payload is stored rather than a parsed projection, because the
    parsing rules here will change and re-deriving from source is free while
    re-downloading 500 companies is not.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, cik: str) -> Path:
        return self.root / f"CIK{str(cik).lstrip('0').zfill(10)}.json"

    def has(self, cik: str) -> bool:
        return self.path_for(cik).exists()

    def write(self, cik: str, payload: dict[str, Any]) -> Path:
        path = self.path_for(cik)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def read(self, cik: str) -> CompanyFacts | None:
        path = self.path_for(cik)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return CompanyFacts(
            cik=cik,
            facts=parse_company_facts(payload),
            name=str(payload.get("entityName", "")),
        )

    def cached_ciks(self) -> list[str]:
        return sorted(p.stem.removeprefix("CIK") for p in self.root.glob("CIK*.json"))
