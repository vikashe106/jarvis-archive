"""How old is the price data, and is anybody going to notice if it dies?

The scan's quiet path and its dead path look identical from the outside. When
inputs have not changed it reports

    inputs unchanged (abc123); ranking cannot have moved, skipped

which is exactly right on a Sunday and exactly wrong six weeks after a feed
stopped answering. Same message, same silence, same absence of alerts. An
operator reading it has no way to tell a calm market from a broken pipeline,
and the failure that matters is the one that looks like success.

**Why this did not exist before, and why it does now.** Price freshness was
checked by hand on 2026-09-19 and deliberately not fixed: median staleness was
2 days, worst was 19, nothing was stale beyond 30 days, and a guard tuned
against a single stale name in the top 40 would have been tuning against
nothing. That was the right call under a live Tiingo subscription which
refreshed the whole universe nightly.

Every premise of it has since changed. Tiingo is being cancelled. Webull
replaces it, and Webull can stop for reasons that produce no error anywhere in
this repository:

  - the access token goes INVALID after 15 unused days, or is revoked
  - the IP allowlist stops matching, because a residential address is an ISP
    lease that changes on a router reboot
  - the OpenAPI market-data subscription lapses

None of those is visible from inside a scan. All of them look like a quiet
market. So staleness stops being a data-quality nicety and becomes the only
thing standing between the operator and a ranking built on frozen prices.

**Measured in SESSIONS, not days.** A Friday close is not stale on Sunday, and
a Thanksgiving Thursday is not stale on Friday morning. Counting calendar days
would cry wolf every weekend, which is the fastest way to teach someone to
ignore a warning. `trading_days_between` already knows the holiday calendar.

**It reports; it does not block.** A stale ranking is still worth reading as
long as the reader knows it is stale -- and a guard that suppressed the digest
would replace a misleading message with no message, which is not an
improvement. The one thing it must never do is stay silent.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from jarvis.core.clock import is_trading_day, trading_days_between

__all__ = [
    "SESSIONS_FRESH",
    "SESSIONS_STALE",
    "SESSIONS_DEAD",
    "Freshness",
    "FreshnessReport",
    "measure",
    "notes_for",
]

#: At or below this many sessions behind, the data is current. One session of
#: lag is normal: the scan runs before a session closes, or bars land overnight.
SESSIONS_FRESH = 2

#: Above this, something is wrong rather than merely late. Chosen against the
#: measured baseline rather than taste: with a live feed, median staleness was
#: 2 sessions and the worst name in the whole universe was 19 days, so a
#: universe-wide median beyond 5 sessions is outside anything a working feed
#: produced.
SESSIONS_STALE = 5

#: Beyond this the feed is not late, it has stopped. Two full trading weeks.
SESSIONS_DEAD = 10


@dataclass(frozen=True)
class Freshness:
    """One symbol's lag, in sessions."""

    symbol: str
    latest: dt.date | None
    sessions_behind: int | None

    @property
    def known(self) -> bool:
        return self.latest is not None and self.sessions_behind is not None


@dataclass
class FreshnessReport:
    """What the shortlist's prices actually are, as of a date."""

    as_of: dt.date
    entries: list[Freshness] = field(default_factory=list)

    @property
    def known(self) -> list[Freshness]:
        return [e for e in self.entries if e.known]

    @property
    def median_sessions(self) -> int | None:
        lags = sorted(e.sessions_behind for e in self.known)  # type: ignore[misc]
        if not lags:
            return None
        return lags[len(lags) // 2]

    @property
    def worst(self) -> Freshness | None:
        known = self.known
        if not known:
            return None
        return max(known, key=lambda e: e.sessions_behind)  # type: ignore[arg-type]

    @property
    def unknown(self) -> list[str]:
        """Symbols with no bars at all. Not stale -- absent, which is worse."""
        return [e.symbol for e in self.entries if not e.known]

    @property
    def verdict(self) -> str:
        """FRESH, LATE, STALE or DEAD, decided on the MEDIAN.

        The median rather than the worst, deliberately. One delisted name 19
        sessions behind is a fact about that name; the whole shortlist moving
        together is a fact about the feed, and only the second one means the
        pipeline has stopped.
        """
        median = self.median_sessions
        if median is None:
            return "UNKNOWN"
        if median > SESSIONS_DEAD:
            return "DEAD"
        if median > SESSIONS_STALE:
            return "STALE"
        if median > SESSIONS_FRESH:
            return "LATE"
        return "FRESH"


def sessions_behind(latest: dt.date, as_of: dt.date) -> int:
    """Trading sessions between a bar's date and now.

    Zero on the session the bar belongs to, and zero across a weekend -- a
    Friday close is not stale on Sunday. `trading_days_between` carries the
    holiday calendar, so this does not re-derive one.
    """
    if latest >= as_of:
        return 0
    spanned = trading_days_between(latest, as_of)
    # The span includes both endpoints where they are sessions; the lag is the
    # number of sessions that have CLOSED since, so the bar's own day does not
    # count against it.
    return max(len(spanned) - 1, 0)


def measure(
    symbols: Iterable[str],
    *,
    as_of: dt.date | None = None,
    prices_dir: Path | None = None,
    latest_for: Callable[[str], dt.date | None] | None = None,
) -> FreshnessReport:
    """Lag per symbol, from the bar store.

    `latest_for` is injectable so the logic is testable without a price store.
    """
    when = as_of or dt.date.today()
    # A non-session as_of measures against the last session that closed.
    while not is_trading_day(when):
        when = when - dt.timedelta(days=1)

    if latest_for is None:
        from jarvis.storage.bars import BarRepository

        root = prices_dir or Path(__file__).resolve().parents[2] / "data/historical"
        repo = BarRepository(root)

        def latest_for(symbol: str) -> dt.date | None:  # type: ignore[misc]
            try:
                frame = repo.read(symbol, adjustment="none")
            except Exception:
                return None
            if frame.empty:
                return None
            return frame["date"].max()

    entries: list[Freshness] = []
    for symbol in symbols:
        latest = latest_for(symbol)
        entries.append(
            Freshness(
                symbol=symbol,
                latest=latest,
                sessions_behind=sessions_behind(latest, when) if latest else None,
            )
        )
    return FreshnessReport(as_of=when, entries=entries)


def notes_for(report: FreshnessReport) -> list[str]:
    """Digest lines. Silent only when the data is genuinely current.

    FRESH produces nothing, because a line on every run is a line nobody reads.
    Everything else says the lag in sessions and what it implies, and the DEAD
    wording names the specific ways this feed stops -- the operator otherwise
    has to remember that a token expires unused and that an ISP lease moves.
    """
    notes: list[str] = []
    verdict = report.verdict
    median = report.median_sessions

    if verdict == "UNKNOWN":
        notes.append(
            "price freshness UNKNOWN: no bars found for any surfaced name, so "
            "the ranking may rest on nothing at all"
        )
        return notes

    if verdict == "DEAD":
        notes.append(
            f"PRICE FEED LOOKS DEAD: the shortlist's median bar is {median} "
            f"sessions old (as of {report.as_of}). This is NOT a quiet market. "
            "Check, in order: the Webull access token (it goes INVALID after 15 "
            "unused days and can be revoked), the IP allowlist (a residential "
            "address changes on a router reboot), and the market-data "
            "subscription. Every ranking below is computed on frozen prices."
        )
    elif verdict == "STALE":
        notes.append(
            f"prices are STALE: median {median} sessions behind as of "
            f"{report.as_of}. Trend and volatility are the dimensions that "
            "decay first, and both feed conviction."
        )
    elif verdict == "LATE":
        notes.append(
            f"prices are {median} sessions behind as of {report.as_of} -- late "
            "rather than broken, but the last refresh did not complete"
        )

    worst = report.worst
    if worst is not None and worst.sessions_behind and worst.sessions_behind > SESSIONS_STALE:
        notes.append(
            f"oldest surfaced name is {worst.symbol} at {worst.sessions_behind} "
            f"sessions ({worst.latest}); a single stale name is about that name, "
            "not about the feed"
        )

    if report.unknown:
        shown = ", ".join(report.unknown[:6])
        more = ", ..." if len(report.unknown) > 6 else ""
        notes.append(
            f"no price bars at all for {len(report.unknown)} surfaced name(s) "
            f"({shown}{more}) -- absent rather than stale, which is worse: "
            "nothing downstream can tell that these were never priced"
        )
    return notes
