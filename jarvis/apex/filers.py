"""Who files in what currency, and which tickers are depositary receipts.

This module exists to close ledger entry 46 with a measurement instead of a
guess, and it is the highest-value thing the paid Tiingo subscription produces.

**The problem it solves.** Foreign private issuers file in their own currency.
`parse_company_facts` pools every unit into one fact list, so a CNY net income
divided by a USD market cap produces an earnings yield inflated by the exchange
rate. TCOM's "124.9%" earnings yield is a 7.1x currency error. That failure has
now surfaced twice -- once in the value screen, once in the first APEX scan --
and both times it was caught only because a human recognised a name at the top
of a ranking.

**What was tried first, and why it was not enough.** `conviction.py` carries a
plausibility band that rejects ratios too large to be true. It works, and it is
still there as a second line, but it is inference: it concludes a currency error
from a number looking wrong. It cannot distinguish a genuinely cheap company
from a mispriced one at the boundary, and it says nothing at all about a foreign
filer whose ratios happen to land inside the band.

**What this uses instead.** `GET /tiingo/fundamentals/meta` returns 20,306 rows
carrying `reportingCurrency` and `isADR` for every ticker Tiingo covers. It is
ONE request for the entire universe -- 14MB, no per-ticker cost -- and the
currency is the filer's own declared reporting currency rather than an inference
from a ratio.

After de-duplicating on upper-cased ticker the registry holds 19,520 names:
18,062 report in USD, 1,054 report in something else, 404 do not say, and 2,306
are depositary receipts. The raw payload's 20,306 rows collapse to 19,520
because Tiingo lists some tickers in more than one case form.

**The daily fundamentals endpoint is NOT available on this plan and this is
worth recording.** `GET /tiingo/fundamentals/{ticker}/daily` returns HTTP 400
with "Free and Power plans are limited to the DOW 30" for anything outside the
Dow. `scripts/fetch_market_caps.py` describes itself as verified and entitled;
that verification used AAPL, which is a Dow constituent, so it generalised from
the one sample that could not fail. Real market caps for the wider universe
would need a paid add-on. The meta endpoint carries no such restriction.

**Currency and ADS scaling are two different faults.** A non-USD filer's
market-cap ratios are wrong by the exchange rate. A depositary receipt can be
wrong by the ADS ratio -- the filing reports ordinary shares while the price is
per receipt, which for ASX overstated market cap 5.6x -- and that error survives
even when the filer reports in USD. VIST reports in USD and is an ADR. So the
two flags are kept separate and treated differently: a non-USD currency is
grounds to discard the market-cap ratios outright, while an ADR is grounds to
distrust them and let the plausibility band decide.

**Unknown is never treated as USD.** A ticker absent from the meta file, or one
whose currency is null, returns None and the caller must decide. Defaulting an
unknown to USD would silently restore exactly the behaviour this module exists
to remove.

**Tickers get reused, and the file says so if you let it.** 763 of the 19,520
tickers carry more than one row -- one for the company that holds the symbol now
and one for a company that held it before and was delisted. The first version of
this module took whichever row came last, which is frequently the defunct one.

BZ is the case that exposed it. The file holds `Kanzhun Ltd` (isActive true,
reportingCurrency cny, isADR true) and `Boise Inc` (isActive false, usd, not an
ADR). Last-wins picked Boise, so the guard believed BZ was a domestic filer,
did not discard its market-cap ratios, and BZ ranked inside the top ten on an
earnings yield of 19.9% and a book-to-market of 1.456 -- the exact inflated
shape a CNY numerator over a USD price produces. SEC confirms the CIK behind
that ticker is KANZHUN LIMITED.

So the active row wins. Where several rows are active the last is taken; where
none is, the last row is used and the entry is marked `stale_identity` so the
caller can see the identity is not confirmed. 33 tickers had a different
declared currency on their active row than on their last row.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

__all__ = [
    "DEFAULT_META_PATH",
    "FilerRegistry",
    "load_registry",
]


DEFAULT_META_PATH = (
    Path(__file__).resolve().parents[2] / "data/reference/tiingo_meta.json"
)


@dataclass(frozen=True)
class FilerFacts:
    """What is known about one ticker. Any field may be None."""

    symbol: str
    reporting_currency: str | None
    is_adr: bool | None
    is_active: bool | None
    name: str | None = None
    stale_identity: bool = False
    """True when no active row existed for this ticker, so the facts describe a
    company that may no longer hold the symbol."""

    @property
    def usd_reporting(self) -> bool | None:
        """True, False, or None for unknown. Never defaults to True."""
        if self.reporting_currency is None:
            return None
        return self.reporting_currency == "usd"


class FilerRegistry:
    """Ticker to filing facts, loaded once from the cached Tiingo meta file."""

    def __init__(self, facts: dict[str, FilerFacts]) -> None:
        self._facts = facts

    def __len__(self) -> int:
        return len(self._facts)

    @classmethod
    def from_payload(cls, payload: list[dict]) -> FilerRegistry:
        # Group first, then choose. Taking rows in file order and overwriting
        # lets a delisted company win the ticker whenever its row happens to
        # come last, which for BZ meant a CNY filer was read as a domestic one.
        grouped: dict[str, list[dict]] = {}
        for row in payload:
            symbol = str(row.get("ticker", "")).upper()
            if symbol:
                grouped.setdefault(symbol, []).append(row)

        facts: dict[str, FilerFacts] = {}
        for symbol, rows in grouped.items():
            active = [r for r in rows if r.get("isActive") is True]
            row = active[-1] if active else rows[-1]
            stale_identity = not active and len(rows) > 0
            currency = row.get("reportingCurrency")
            # Tiingo fills ungated-but-unavailable fields with a sentence rather
            # than a null, and that sentence is not a currency code. Anything
            # that is not a short code is treated as unknown.
            if not isinstance(currency, str) or len(currency) > 5:
                currency = None
            facts[symbol] = FilerFacts(
                symbol=symbol,
                reporting_currency=currency.lower() if currency else None,
                is_adr=row.get("isADR") if isinstance(row.get("isADR"), bool) else None,
                is_active=(
                    row.get("isActive") if isinstance(row.get("isActive"), bool) else None
                ),
                name=row.get("name") if isinstance(row.get("name"), str) else None,
                stale_identity=stale_identity,
            )
        return cls(facts)

    def stale_identities(self) -> list[str]:
        """Tickers whose only rows describe companies no longer listed."""
        return sorted(f.symbol for f in self._facts.values() if f.stale_identity)

    @classmethod
    def load(cls, path: Path | None = None) -> FilerRegistry:
        """Load the cached meta file, or an EMPTY registry if it is absent.

        An empty registry answers None to everything, which the scorecard treats
        as unknown rather than as clean. A missing reference file therefore
        degrades to the plausibility heuristic instead of silently passing every
        foreign filer through.
        """
        target = path or DEFAULT_META_PATH
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls({})
        if not isinstance(payload, list):
            return cls({})
        return cls.from_payload(payload)

    def facts(self, symbol: str) -> FilerFacts | None:
        return self._facts.get(symbol.upper())

    def reporting_currency(self, symbol: str) -> str | None:
        found = self.facts(symbol)
        return found.reporting_currency if found else None

    def is_adr(self, symbol: str) -> bool | None:
        found = self.facts(symbol)
        return found.is_adr if found else None

    def usd_reporting(self, symbol: str) -> bool | None:
        found = self.facts(symbol)
        return found.usd_reporting if found else None

    def summary(self) -> str:
        currencies = [f.reporting_currency for f in self._facts.values()]
        usd = sum(1 for c in currencies if c == "usd")
        foreign = sum(1 for c in currencies if c and c != "usd")
        unknown = sum(1 for c in currencies if not c)
        adrs = sum(1 for f in self._facts.values() if f.is_adr)
        return (
            f"{len(self._facts):,} tickers: {usd:,} USD-reporting, "
            f"{foreign:,} foreign, {unknown:,} unknown currency, {adrs:,} ADRs"
        )


@lru_cache(maxsize=1)
def load_registry(path: str | None = None) -> FilerRegistry:
    """Cached loader. The meta file is 14MB, so parsing it per symbol is not on.

    Cached by path so a test can load a fixture without poisoning the default.
    """
    return FilerRegistry.load(Path(path) if path else None)
