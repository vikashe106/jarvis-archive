"""Does the share count that built this market cap describe the traded security?

Every market-cap ratio in the scorecard -- E/P, S/P, B/M, OCF/P -- divides a
filing figure by `price * shares`, and the share count comes from one place:
`dei:EntityCommonStockSharesOutstanding`. That is the filer's cover page. For a
single-class US company it is the right number. For an Up-C or multi-class
structure it names ONE class, while the price is per share of that class and the
earnings are consolidated across the whole entity. The market cap is then
understated by the class ratio and all four ratios are inflated by it.

Measured on 2026-09-19 against an independent market cap:

    name   repo cap    independent   ratio
    IBKR   $39.70B     $153.83B      0.258
    EE      $1.20B       $4.08B      0.293
    KNTK    $3.84B       $8.69B      0.441
    CINF   $26.08B      $25.94B      1.005   <- control
    AAPL   $4,918B      $4,906B      1.003   <- control

The controls are what make it the share count's fault rather than the method's:
`price * shares` is right when the count is right. All three bad names were in
that day's top 15, and all three are US filers, so neither the reporting-currency
guard nor the ADR flag in `conviction.py` fires on any of them.

**This notes; it does not correct.** Same discipline as the currency guard. A
correction needs to know WHICH class the earnings belong to, and that is not
decidable from a share count -- IBKR's consolidated earnings are not all
attributable to the listed class, so scaling the market cap alone would trade
one wrong number for a different wrong number. Flagging the name is honest and
sufficient: the operator reads 25 names, and "this one's market cap is wrong by
3.9x" is the whole of what they need to skip it.

**Unknown is never reported as agreement.** A name the profile source does not
cover, or a source that is down, produces `UNCHECKED` and says so in the digest.
Silence here would be a false clean bill on exactly the ratio most likely to be
wrong, which is worse than no check at all.

**Only the surfaced names are checked.** The full snapshot is ~2,250 symbols
against a 60-call/minute tier -- about 38 minutes per refresh, on a job that
already runs every 30. The shortlist is capped at 25 by `MAX_SURFACED`, so this
costs one batch of 25 calls and a few seconds. Nothing below the floor is ever
read by anyone, so checking it would buy nothing.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Sequence

REPO = Path(__file__).resolve().parents[2]
FUNDAMENTALS = REPO / "data/fundamentals"
TICKER_MAP = REPO / "data/reference/sec_tickers.json"

__all__ = [
    "PLAUSIBLE_BAND",
    "ShareCountCheck",
    "Verdict",
    "audit",
    "known_mismatch",
    "notes_for",
]

SHARE_CLASS = Path(__file__).with_name("share_class.json")


def known_mismatch(symbol: str, path: Path = SHARE_CLASS) -> float | None:
    """Filed-to-listed share ratio for a VERIFIED mismatch, else None.

    `audit` only runs on the surfaced shortlist, after ranking, so on its own
    it can name a bad ratio but cannot stop that ratio from ranking the name.
    This curated, dated list lets the scorer drop the inflated ratios before
    ranking. None means "not known to be wrong", never "verified correct".
    """
    import json

    try:
        table = json.loads(path.read_text(encoding="utf-8"))["mismatches"]
    except (OSError, ValueError, KeyError):
        return None
    value = table.get(symbol.upper())
    return float(value) if isinstance(value, (int, float)) and value > 0 else None

#: Ratio band inside which the two counts are treated as the same number.
#:
#: They are never identical. The filing count is dated to a cover page and the
#: listing count is current, so a buyback or an issuance between the two moves
#: it by a few percent with nothing wrong. Among the 149 names sampled on
#: 2026-09-19 the agreeing population sat within about 11% either side, and the
#: genuine mismatches were 0.26, 0.29, 0.44, 0.66, 1.65 and worse -- a gap wide
#: enough that the exact edge does not decide any case actually seen. 15% is
#: chosen to sit in that gap with headroom, not to tune a rate.
PLAUSIBLE_BAND = (0.85, 1.15)


class Verdict(str, Enum):
    """Three outcomes, because 'unknown' must not collapse into 'fine'."""

    AGREES = "agrees"
    MISMATCH = "mismatch"
    UNCHECKED = "unchecked"


@dataclass(frozen=True)
class ShareCountCheck:
    symbol: str
    verdict: Verdict
    sec_shares: float | None = None
    listing_shares: float | None = None
    reason: str | None = None

    @property
    def ratio(self) -> float | None:
        if not self.sec_shares or not self.listing_shares:
            return None
        return self.sec_shares / self.listing_shares

    @property
    def misscale(self) -> float | None:
        """How many times the market cap is wrong, as a number above 1.

        The ratio's direction says which way. An operator wants the magnitude:
        a ratio of 0.26 means the market cap is 3.9x too SMALL and every
        market-cap ratio 3.9x too large.
        """
        ratio = self.ratio
        if ratio is None or ratio <= 0:
            return None
        return 1.0 / ratio if ratio < 1 else ratio


def _sec_share_counts(symbols: Sequence[str], as_of: dt.date) -> dict[str, float]:
    """The same count that built the market cap, read the same way.

    Deliberately goes through `FundamentalsRepository.first_available` rather
    than re-parsing: a check that read the filing differently from the scorer
    would be comparing against a number the scorer never used.
    """
    from jarvis.research.fundamentals import FundamentalsRepository, TickerMap

    repo = FundamentalsRepository(FUNDAMENTALS)
    tickers = TickerMap.load(TICKER_MAP)

    out: dict[str, float] = {}
    for symbol in symbols:
        cik = tickers.cik(symbol)
        if not cik:
            continue
        company = repo.read(cik)
        if company is None:
            continue
        found = company.first_available("shares_outstanding", as_of)
        if found is not None and found.value and found.value > 0:
            out[symbol] = float(found.value)
    return out


async def _listing_share_counts_async(symbols: Sequence[str]) -> dict[str, float]:
    from jarvis.config import Settings
    from jarvis.providers.clients import FinnhubClient

    out: dict[str, float] = {}
    client = FinnhubClient(Settings())
    if not client.has_credential:
        return out
    try:
        for symbol in symbols:
            try:
                profile = await client.get_company_profile(symbol)
            except Exception:
                # One name failing is not the audit failing. It becomes
                # UNCHECKED for that name and the rest still get read.
                continue
            value = profile.get("shareOutstanding")
            if value:
                out[symbol] = float(value) * 1e6
    finally:
        await client.aclose()
    return out


def _listing_share_counts(symbols: Sequence[str]) -> dict[str, float]:
    return asyncio.run(_listing_share_counts_async(symbols))


def audit(
    symbols: Iterable[str],
    *,
    as_of: dt.date | None = None,
    listing_source: Callable[[Sequence[str]], dict[str, float]] | None = None,
    sec_source: Callable[[Sequence[str], dt.date], dict[str, float]] | None = None,
) -> list[ShareCountCheck]:
    """Compare the filing share count against the listed one, name by name.

    Both sources are injectable so the logic is testable without a network or a
    fundamentals cache. The default pair is the real one.
    """
    names = [s.upper() for s in symbols]
    if not names:
        return []
    when = as_of or dt.date.today()

    fetch_listing = listing_source or _listing_share_counts
    fetch_sec = sec_source or _sec_share_counts

    try:
        listing = fetch_listing(names)
    except Exception as exc:  # the source being down must not break a scan
        return [
            ShareCountCheck(
                s, Verdict.UNCHECKED, reason=f"listing source unavailable: {exc}"
            )
            for s in names
        ]
    try:
        sec = fetch_sec(names, when)
    except Exception as exc:
        return [
            ShareCountCheck(
                s, Verdict.UNCHECKED, reason=f"filing source unavailable: {exc}"
            )
            for s in names
        ]

    checks: list[ShareCountCheck] = []
    low, high = PLAUSIBLE_BAND
    for symbol in names:
        filed = sec.get(symbol)
        listed = listing.get(symbol)
        if not filed or not listed:
            missing = (
                "no filing share count"
                if not filed
                else "not covered by the listing source"
            )
            checks.append(
                ShareCountCheck(symbol, Verdict.UNCHECKED, filed, listed, missing)
            )
            continue
        ratio = filed / listed
        verdict = Verdict.AGREES if low <= ratio <= high else Verdict.MISMATCH
        checks.append(ShareCountCheck(symbol, verdict, filed, listed))
    return checks


def notes_for(checks: Sequence[ShareCountCheck]) -> list[str]:
    """Digest lines. Mismatches name themselves; unchecked names are counted.

    A mismatch is per-name because the operator acts per name. Unchecked is a
    single aggregate line because the useful content is "this many of the
    shortlist were not verified", not which ones -- but it is never omitted,
    since an absent line would read as a clean bill.
    """
    notes: list[str] = []
    bad = [c for c in checks if c.verdict is Verdict.MISMATCH]
    for check in sorted(bad, key=lambda c: c.ratio or 0.0):
        factor = check.misscale
        ratio = check.ratio
        if factor is None or ratio is None:
            continue
        direction = "understated" if ratio < 1 else "overstated"
        notes.append(
            f"{check.symbol}: share count disagrees with the listed security "
            f"({ratio:.3f}), so its market cap is {direction} about "
            f"{factor:.1f}x and EVERY market-cap ratio (E/P, S/P, B/M, OCF/P) "
            f"is wrong by that factor -- usually a multi-class or Up-C filer "
            f"whose cover page counts one class"
        )
    unchecked = [c for c in checks if c.verdict is Verdict.UNCHECKED]
    if unchecked:
        shown = ", ".join(c.symbol for c in unchecked[:6])
        more = ", ..." if len(unchecked) > 6 else ""
        notes.append(
            f"share count unverified for {len(unchecked)} of {len(checks)} "
            f"surfaced names ({shown}{more}); unverified is NOT a clean bill "
            f"-- the market-cap ratios on these are unchecked"
        )
    return notes
