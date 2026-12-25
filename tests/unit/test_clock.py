"""Market clock: sessions, holidays, DST.

Timezone bugs in a trading system are silent and seasonal. These tests pin the
two DST transitions specifically, because that is where a "just add 4 hours"
implementation stops being wrong only twice a year.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.core import clock
from jarvis.core.clock import ET, UTC
from jarvis.core.enums import MarketSession


def et(y: int, m: int, d: int, hh: int, mm: int = 0) -> dt.datetime:
    return dt.datetime(y, m, d, hh, mm, tzinfo=ET).astimezone(UTC)


# -- naive datetime rejection ----------------------------------------------


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        clock.ensure_aware(dt.datetime(2026, 9, 1, 12, 0))


def test_aware_datetime_is_normalised_to_utc() -> None:
    value = dt.datetime(2026, 9, 1, 12, 0, tzinfo=ET)
    assert clock.ensure_aware(value).tzinfo is UTC


# -- sessions ---------------------------------------------------------------


@pytest.mark.parametrize(
    "hour,minute,expected",
    [
        (6, 59, MarketSession.OVERNIGHT),
        (7, 0, MarketSession.PRE_MARKET),
        (9, 29, MarketSession.PRE_MARKET),
        (9, 30, MarketSession.REGULAR),
        (15, 59, MarketSession.REGULAR),
        (16, 0, MarketSession.AFTER_HOURS),
        (19, 59, MarketSession.AFTER_HOURS),
        (20, 0, MarketSession.OVERNIGHT),
        (23, 30, MarketSession.OVERNIGHT),
    ],
)
def test_session_boundaries_on_a_normal_tuesday(
    hour: int, minute: int, expected: MarketSession
) -> None:
    # 2026-09-01 is a Tuesday and a normal trading day.
    assert clock.current_session(et(2026, 9, 1, hour, minute)) is expected


def test_weekend_is_closed() -> None:
    # 2026-09-05 is a Saturday.
    assert clock.current_session(et(2026, 9, 5, 12)) is MarketSession.CLOSED


def test_holiday_is_closed() -> None:
    # Labor Day 2026.
    assert clock.current_session(et(2026, 9, 7, 12)) is MarketSession.CLOSED


def test_friday_evening_is_closed_not_overnight() -> None:
    """The overnight session only exists ahead of a trading day."""
    # 2026-09-04 is a Friday; the next trading day is Monday, so Friday 21:00
    # is not a Sunday-night-style overnight session into Saturday.
    assert clock.current_session(et(2026, 9, 4, 21)) is MarketSession.CLOSED


# -- DST --------------------------------------------------------------------


def test_dst_spring_forward_regular_open_is_1330_utc() -> None:
    """After the March transition, 09:30 ET is 13:30 UTC (EDT, UTC-4)."""
    window = clock.regular_session_window(dt.date(2026, 3, 10))
    assert window is not None
    assert window.start.hour == 13 and window.start.minute == 30
    assert window.end.hour == 20


def test_dst_winter_regular_open_is_1430_utc() -> None:
    """In standard time, 09:30 ET is 14:30 UTC (EST, UTC-5)."""
    window = clock.regular_session_window(dt.date(2026, 1, 20))
    assert window is not None
    assert window.start.hour == 14 and window.start.minute == 30
    assert window.end.hour == 21


def test_session_classification_is_stable_across_the_dst_boundary() -> None:
    """10:00 ET is the regular session on both sides of the transition."""
    # US DST 2026 begins Sunday 2026-03-08.
    before = et(2026, 3, 6, 10)   # Friday, EST
    after = et(2026, 3, 10, 10)   # Tuesday, EDT
    assert clock.current_session(before) is MarketSession.REGULAR
    assert clock.current_session(after) is MarketSession.REGULAR
    # And the UTC hours genuinely differ, proving the conversion is real.
    assert before.hour != after.hour


# -- holidays ---------------------------------------------------------------


def test_known_2026_holidays() -> None:
    holidays = clock.market_holidays(2026)
    assert dt.date(2026, 1, 1) in holidays       # New Year
    assert dt.date(2026, 4, 3) in holidays       # Good Friday
    assert dt.date(2026, 6, 19) in holidays      # Juneteenth
    assert dt.date(2026, 9, 7) in holidays       # Labor Day
    assert dt.date(2026, 11, 26) in holidays     # Thanksgiving


def test_july_fourth_observed_on_friday_when_it_falls_on_saturday() -> None:
    """4 July 2026 is a Saturday, so the market closes Friday the 3rd."""
    assert dt.date(2026, 7, 4).weekday() == 5
    assert dt.date(2026, 7, 3) in clock.market_holidays(2026)
    assert clock.is_trading_day(dt.date(2026, 7, 3)) is False


def test_juneteenth_absent_before_2022() -> None:
    assert dt.date(2021, 6, 18) not in clock.market_holidays(2021)
    assert dt.date(2022, 6, 20) in clock.market_holidays(2022)


def test_early_close_day_after_thanksgiving() -> None:
    day_after = dt.date(2026, 11, 27)
    assert day_after in clock.early_close_days(2026)
    assert clock.regular_close_time(day_after) == dt.time(13, 0)


def test_early_close_session_ends_at_1300() -> None:
    """After a 13:00 close, 14:00 ET is after-hours, not regular."""
    assert clock.current_session(et(2026, 11, 27, 14)) is MarketSession.AFTER_HOURS


# -- trading day navigation -------------------------------------------------


def test_previous_trading_day_skips_the_holiday_weekend() -> None:
    # Tuesday after Labor Day 2026 -> previous trading day is Friday the 4th.
    assert clock.previous_trading_day(dt.date(2026, 9, 8)) == dt.date(2026, 9, 4)


def test_next_trading_day_skips_labor_day() -> None:
    assert clock.next_trading_day(dt.date(2026, 9, 4)) == dt.date(2026, 9, 8)


def test_trading_days_between_excludes_weekends_and_holidays() -> None:
    days = clock.trading_days_between(dt.date(2026, 9, 1), dt.date(2026, 9, 10))
    assert dt.date(2026, 9, 5) not in days   # Saturday
    assert dt.date(2026, 9, 7) not in days   # Labor Day
    assert len(days) == 7
