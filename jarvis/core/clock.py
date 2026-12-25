"""Market clock: sessions, holidays, and DST-safe time handling.

Every timestamp inside JARVIS is timezone-aware UTC. Wall-clock reasoning about
the trading day is done by converting to US/Eastern via `zoneinfo`, which
handles DST transitions correctly. Naive datetimes are rejected at the boundary
rather than silently assumed to be UTC or local -- a naive-datetime bug in a
trading system is a wrong-by-an-hour bug twice a year.

Session clock (US equities, per the Robinhood MCP `trading://market-hours`
resource, all times US/Eastern):

    Pre-market   07:00 - 09:30
    Regular      09:30 - 16:00
    After-hours  16:00 - 20:00
    Overnight    20:00 - 07:00 (next day)
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

from jarvis.core.enums import MarketSession

ET = ZoneInfo("America/New_York")
UTC = dt.UTC

# Session boundaries in US/Eastern wall-clock time.
PRE_MARKET_OPEN = dt.time(7, 0)
REGULAR_OPEN = dt.time(9, 30)
REGULAR_CLOSE = dt.time(16, 0)
AFTER_HOURS_CLOSE = dt.time(20, 0)
EARLY_CLOSE = dt.time(13, 0)


def utc_now() -> dt.datetime:
    """The single source of 'now' for the whole system (timezone-aware UTC)."""
    return dt.datetime.now(tz=UTC)


def ensure_aware(value: dt.datetime, *, field: str = "timestamp") -> dt.datetime:
    """Reject naive datetimes; normalise everything else to UTC.

    Refusing naive datetimes is deliberate. Silently assuming a timezone is how
    a backtest ends up reading news an hour before it was published.
    """
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError(
            f"{field} must be timezone-aware; got naive datetime {value!r}. "
            "Use jarvis.core.clock.utc_now() or attach an explicit tzinfo."
        )
    return value.astimezone(UTC)


def to_et(value: dt.datetime) -> dt.datetime:
    """Convert an aware datetime to US/Eastern."""
    return ensure_aware(value).astimezone(ET)


# --------------------------------------------------------------------------
# US equity market holiday calendar
# --------------------------------------------------------------------------

def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """The nth `weekday` (Mon=0) of a month, e.g. 3rd Monday of January."""
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    """The last `weekday` of a month, e.g. last Monday of May."""
    nxt = dt.date(year + 1, 1, 1) if month == 12 else dt.date(year, month + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year: int) -> dt.date:
    """Gregorian Easter Sunday (Anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    lam = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * lam) // 451
    month, day = divmod(h + lam - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def _observed(date: dt.date) -> dt.date:
    """Weekend holidays shift: Saturday back to Friday, Sunday on to Monday."""
    if date.weekday() == 5:
        return date - dt.timedelta(days=1)
    if date.weekday() == 6:
        return date + dt.timedelta(days=1)
    return date


def market_holidays(year: int) -> set[dt.date]:
    """Full-day NYSE/Nasdaq closures for a calendar year."""
    holidays = {
        _observed(dt.date(year, 1, 1)),         # New Year
        _nth_weekday(year, 1, 0, 3),            # MLK Jr Day
        _nth_weekday(year, 2, 0, 3),            # Presidents Day
        _easter(year) - dt.timedelta(days=2),   # Good Friday
        _last_weekday(year, 5, 0),              # Memorial Day
        _observed(dt.date(year, 7, 4)),         # Independence Day
        _nth_weekday(year, 9, 0, 1),            # Labor Day
        _nth_weekday(year, 11, 3, 4),           # Thanksgiving
        _observed(dt.date(year, 12, 25)),       # Christmas
    }
    if year >= 2022:  # Juneteenth became a market holiday in 2022
        holidays.add(_observed(dt.date(year, 6, 19)))
    return holidays


def early_close_days(year: int) -> set[dt.date]:
    """Days with a 13:00 ET regular-session close."""
    days: set[dt.date] = set()

    # Day after Thanksgiving.
    days.add(_nth_weekday(year, 11, 3, 4) + dt.timedelta(days=1))

    # Christmas Eve, when it falls on a weekday.
    eve = dt.date(year, 12, 24)
    if eve.weekday() < 5:
        days.add(eve)

    # July 3rd, when both it and Independence Day fall on weekdays.
    july3 = dt.date(year, 7, 3)
    if july3.weekday() < 5 and dt.date(year, 7, 4).weekday() < 5:
        days.add(july3)

    return days - market_holidays(year)


def is_trading_day(date: dt.date) -> bool:
    """True when the regular session opens at all on `date`."""
    if date.weekday() >= 5:
        return False
    return date not in market_holidays(date.year)


def regular_close_time(date: dt.date) -> dt.time:
    """Regular-session close for a date (13:00 ET on early-close days)."""
    return EARLY_CLOSE if date in early_close_days(date.year) else REGULAR_CLOSE


def current_session(now: dt.datetime | None = None) -> MarketSession:
    """Classify an instant into a US equity trading session.

    The overnight session runs across midnight, so an instant before 07:00 ET
    belongs to the overnight session that opened the previous evening. That
    session only exists when the previous day actually traded.
    """
    now_et = to_et(now if now is not None else utc_now())
    today = now_et.date()
    clock = now_et.time()

    if is_trading_day(today):
        close = regular_close_time(today)
        if PRE_MARKET_OPEN <= clock < REGULAR_OPEN:
            return MarketSession.PRE_MARKET
        if REGULAR_OPEN <= clock < close:
            return MarketSession.REGULAR
        if close <= clock < AFTER_HOURS_CLOSE:
            return MarketSession.AFTER_HOURS
        if clock >= AFTER_HOURS_CLOSE:
            # Overnight runs into the next day; only if that day trades.
            return (
                MarketSession.OVERNIGHT
                if is_trading_day(today + dt.timedelta(days=1))
                else MarketSession.CLOSED
            )
        # clock < 07:00 on a trading day: tail of last night's session.
        if is_trading_day(today - dt.timedelta(days=1)):
            return MarketSession.OVERNIGHT

    return MarketSession.CLOSED


def is_regular_hours(now: dt.datetime | None = None) -> bool:
    return current_session(now) is MarketSession.REGULAR


@dataclass(frozen=True)
class SessionWindow:
    """Concrete UTC boundaries of a session on a given date."""

    session: MarketSession
    start: dt.datetime
    end: dt.datetime


def regular_session_window(date: dt.date) -> SessionWindow | None:
    """UTC start/end of the regular session on `date`, or None if closed."""
    if not is_trading_day(date):
        return None
    start = dt.datetime.combine(date, REGULAR_OPEN, tzinfo=ET).astimezone(UTC)
    end = dt.datetime.combine(
        date, regular_close_time(date), tzinfo=ET
    ).astimezone(UTC)
    return SessionWindow(MarketSession.REGULAR, start, end)


def previous_trading_day(date: dt.date) -> dt.date:
    d = date - dt.timedelta(days=1)
    while not is_trading_day(d):
        d -= dt.timedelta(days=1)
    return d


def next_trading_day(date: dt.date) -> dt.date:
    d = date + dt.timedelta(days=1)
    while not is_trading_day(d):
        d += dt.timedelta(days=1)
    return d


def trading_days_between(start: dt.date, end: dt.date) -> list[dt.date]:
    """Trading days in [start, end] inclusive."""
    out: list[dt.date] = []
    d = start
    while d <= end:
        if is_trading_day(d):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def parse_http_date(value: str | None) -> dt.datetime | None:
    """Parse an HTTP `Date` header into an aware UTC datetime, or None.

    RFC 9110 requires the header in every response and requires it in GMT, so
    it is a free reading of a trusted external clock -- no extra call, no time
    service to depend on.
    """
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        # RFC 9110 mandates GMT, so a header without an offset is UTC. This is
        # the one place a naive timestamp may be assumed rather than refused,
        # because the format itself specifies the zone.
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def clock_drift_seconds(
    server_time: dt.datetime | None, local_time: dt.datetime | None = None
) -> float | None:
    """Signed seconds the local clock runs ahead of the server's.

    Positive means the local clock is fast. The sign matters and is worth
    keeping: a fast clock makes fresh data look stale and merely blocks
    trading, while a slow clock makes stale data look fresh, which is how a
    decision gets made on a quote that has already moved.
    """
    if server_time is None:
        return None
    local = ensure_aware(local_time) if local_time else utc_now()
    return (local - ensure_aware(server_time, field="server_time")).total_seconds()


def monitor_cutoff(now: dt.datetime) -> dt.datetime:
    """Earliest admissible five-minute check, allowing 15 regular-session minutes."""
    today = now.astimezone(ET).date()
    window = regular_session_window(today)
    previous = regular_session_window(previous_trading_day(today))
    assert previous is not None
    grace = dt.timedelta(minutes=15)
    if window and now >= window.start:
        elapsed = min(now, window.end) - window.start
        cutoff = (min(now, window.end) - grace if elapsed >= grace
                  else previous.end - (grace - elapsed))
    else:
        cutoff = previous.end - grace
    return cutoff
