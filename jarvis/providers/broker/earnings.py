"""The earnings calendar: broker payload to blackout-ready events.

`RiskManager._earnings_blackout` was written enforceable but unfed -- it took a
`next_earnings_at` that nothing supplied, so in practice it never refused
anything. This is the feed. The broker's `get_earnings_calendar` is free, is
already an approved read-only MCP tool, and returns scheduled reports for the
whole market.

Three things in that payload are easy to get wrong, and each one is a real
trade:

**A report date is not a report time.** `timing` is `am` (before the open) or
`pm` (after the close) -- roughly six and a half hours apart. Collapsing the
date to midnight would put every `pm` report sixteen hours early and would let
an entry through on the afternoon of the report itself, which is precisely the
position this check exists to prevent. So `am` anchors to that session's open
and `pm` to its close, both taken from `regular_session_window` so the 13:00 ET
half-days are right rather than assumed.

**A symbol can appear more than once.** The live payload for this week carries
UROY twice, and NAVN twice under two different fiscal years. Keeping the last
row seen would silently discard the nearer report, so the earliest upcoming one
wins.

**A row with `eps.actual` set has already happened.** The window can look
backwards, and a report the market has already digested is information, not
exposure. Those are not blackouts.
"""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from jarvis.core.clock import (
    ensure_aware,
    is_trading_day,
    next_trading_day,
    regular_session_window,
    utc_now,
)
from jarvis.core.enums import DataType, Provider
from jarvis.core.provenance import Provenance
from jarvis.paths import reference

DEFAULT_CALENDAR_PATH = reference("earnings_calendar.json")


class EarningsEvent(BaseModel):
    """One scheduled report, resolved to a timestamp JARVIS can gate on."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    expected_at: dt.datetime
    timing: str  # "am" | "pm" | "unknown"
    verified: bool
    report_date: dt.date
    eps_estimate: Decimal | None = None
    provenance: Provenance | None = None

    @field_validator("expected_at")
    @classmethod
    def _aware(cls, v: dt.datetime) -> dt.datetime:
        return ensure_aware(v, field="expected_at")

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @property
    def is_tentative(self) -> bool:
        """An unverified date is the company's expected week, not its filing.

        Tentative dates still block. The asymmetry is the whole argument: a
        false block costs one skipped entry out of a universe of hundreds, and
        a false pass costs an unhedgeable overnight gap on a position whose
        stop does not run outside regular hours.
        """
        return not self.verified


def earnings_timestamp(report_date: dt.date, timing: str | None) -> dt.datetime:
    """Resolve a report date and `am`/`pm` flag to an aware UTC instant.

    `am` is the session open and `pm` the session close, because those are the
    moments a regular-hours position first marks against the news. Both come
    from the real session window, so an early close lands at 13:00 ET rather
    than an assumed 16:00.

    A date that is not a trading day -- a foreign issuer reporting on a
    Saturday, or a holiday -- anchors to the next session's open, which is when
    the market can first react to it either way. Timing carries no information
    then, and pretending otherwise would invent precision the payload lacks.
    """
    if not is_trading_day(report_date):
        window = regular_session_window(next_trading_day(report_date))
        assert window is not None  # next_trading_day returns an open day
        return window.start

    window = regular_session_window(report_date)
    assert window is not None
    normalized = (timing or "").strip().lower()
    if normalized == "am":
        return window.start
    if normalized == "pm":
        return window.end
    # Unknown timing is treated as `pm`: it is the later and more conservative
    # of the two, so a position stays blocked across the whole of the report
    # day rather than being cleared at the open.
    return window.end


def _decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None


def _date(value: Any) -> dt.date | None:
    if not value:
        return None
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


class EarningsCalendar:
    """Upcoming reports by symbol, ready for the entry gate.

    Deliberately holds only the *next* report per symbol. The blackout asks one
    question -- is a report too close to open a position -- and the second-next
    report is never the answer to it.
    """

    def __init__(
        self,
        events: list[EarningsEvent],
        *,
        skipped: int = 0,
        retrieved_at: dt.datetime | None = None,
    ) -> None:
        self.retrieved_at = retrieved_at
        self._by_symbol: dict[str, EarningsEvent] = {}
        for event in events:
            existing = self._by_symbol.get(event.symbol)
            if existing is None or event.expected_at < existing.expected_at:
                self._by_symbol[event.symbol] = event
        # Surfaced rather than swallowed: a parse failure that silently became
        # "this symbol has no earnings" would read downstream as a clean pass.
        self.skipped = skipped

    def __len__(self) -> int:
        return len(self._by_symbol)

    def age(self, now: dt.datetime | None = None) -> dt.timedelta | None:
        """How long since this calendar was fetched, or None if unknown.

        A stale calendar under-refuses: it cannot know about a report scheduled
        since it was written. The refresh job runs daily, so anything beyond a
        few days means the job has stopped.
        """
        if self.retrieved_at is None:
            return None
        return (ensure_aware(now) if now else utc_now()) - self.retrieved_at

    @property
    def symbols(self) -> frozenset[str]:
        return frozenset(self._by_symbol)

    def next_for(
        self, symbol: str, now: dt.datetime | None = None
    ) -> dt.datetime | None:
        """The next report time for `symbol`, or None if none is on record.

        None means *unknown*, not *clear*. The caller's blackout treats it as
        not-refusing, and that judgement stays there rather than being
        disguised here as a positive statement of safety.
        """
        event = self._by_symbol.get(symbol.strip().upper())
        if event is None:
            return None
        if now is not None and event.expected_at < ensure_aware(now):
            return None
        return event.expected_at

    def event_for(self, symbol: str) -> EarningsEvent | None:
        return self._by_symbol.get(symbol.strip().upper())


def parse_earnings_calendar(
    payload: Any, *, retrieved_at: dt.datetime | None = None
) -> EarningsCalendar:
    """Build a calendar from the broker's `get_earnings_calendar` payload.

    Rows that have already reported (`eps.actual` populated) are dropped: the
    window can look backwards, and a report the market has digested is
    information rather than exposure.
    """
    retrieved_at = ensure_aware(retrieved_at) if retrieved_at else utc_now()

    rows: Any = payload
    if isinstance(rows, dict):
        rows = rows.get("data", rows)
    if isinstance(rows, dict):
        rows = rows.get("results", [])
    if not isinstance(rows, list):
        return EarningsCalendar([], skipped=0)

    events: list[EarningsEvent] = []
    skipped = 0
    for row in rows:
        if not isinstance(row, dict):
            skipped += 1
            continue
        symbol = str(row.get("symbol") or "").strip().upper()
        report = row.get("report") if isinstance(row.get("report"), dict) else {}
        report_date = _date(report.get("date"))
        if not symbol or report_date is None:
            skipped += 1
            continue

        eps = row.get("eps") if isinstance(row.get("eps"), dict) else {}
        if _decimal(eps.get("actual")) is not None:
            continue  # already reported

        timing = str(report.get("timing") or "").strip().lower()
        events.append(
            EarningsEvent(
                symbol=symbol,
                expected_at=earnings_timestamp(report_date, timing),
                timing=timing or "unknown",
                verified=bool(report.get("verified")),
                report_date=report_date,
                eps_estimate=_decimal(eps.get("estimate")),
                provenance=Provenance(
                    provider=Provider.ROBINHOOD,
                    data_type=DataType.EARNINGS,
                    symbol=symbol,
                    # The calendar is a schedule, not an observation: the fact
                    # it records is "as of this fetch, the company expects to
                    # report then". Dating it by the future report time would
                    # make a forecast look like something already seen.
                    event_time=retrieved_at,
                    publication_time=retrieved_at,
                    retrieval_time=retrieved_at,
                ),
            )
        )
    return EarningsCalendar(events, skipped=skipped, retrieved_at=retrieved_at)


def load_calendar(
    path: Path | str = DEFAULT_CALENDAR_PATH,
) -> EarningsCalendar:
    """The calendar the scheduler last wrote, or an empty one.

    An empty calendar means every symbol reads as unknown, which the entry gate
    treats as not-refusing. That is the behaviour before this feed existed, and
    it is why `age` exists: a calendar nobody refreshed does not fail loudly, it
    quietly stops refusing anything, so staleness has to be observable rather
    than inferred.
    """
    p = Path(path)
    if not p.exists():
        return EarningsCalendar([])
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return EarningsCalendar([])
    retrieved = dt.datetime.fromtimestamp(p.stat().st_mtime, tz=dt.UTC)
    return parse_earnings_calendar(payload, retrieved_at=retrieved)
