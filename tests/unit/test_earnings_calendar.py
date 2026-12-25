"""The earnings feed that makes the blackout real.

The fixture below is trimmed from an actual `get_earnings_calendar` response
taken on 2026-09-05, duplicates and all. UROY appears twice and NAVN appears
twice under two fiscal years -- that is not a contrived edge case, it is what
one ordinary week of the live payload contains.
"""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

import pytest

from jarvis.core.clock import ET, next_trading_day, regular_session_window
from jarvis.providers.broker.earnings import (
    EarningsCalendar,
    earnings_timestamp,
    parse_earnings_calendar,
)

RETRIEVED = dt.datetime(2026, 9, 5, 14, 0, tzinfo=dt.UTC)


def row(symbol, date, timing="pm", *, verified=True, estimate="1.00", actual=None):
    return {
        "symbol": symbol,
        "eps": {"estimate": estimate, "actual": actual},
        "report": {"date": date, "timing": timing, "verified": verified},
    }


PAYLOAD = {
    "data": {
        "results": [
            row("ABM", "2026-09-08", "am"),
            row("GME", "2026-09-08", "pm"),
            row("ADBE", "2026-09-10", "pm"),
            # Both really present in the live payload.
            row("UROY", "2026-09-10", "pm"),
            row("UROY", "2026-09-10", "pm"),
            row("NAVN", "2026-09-09", "pm"),
            row("NAVN", "2026-09-30", "pm"),
            row("IDWM", "2026-09-10", "pm", verified=False, estimate=None),
        ]
    }
}


def et(year, month, day, hour, minute):
    return dt.datetime(year, month, day, hour, minute, tzinfo=ET).astimezone(dt.UTC)


# -- a report date is not a report time --------------------------------------


def test_a_morning_report_anchors_to_the_open() -> None:
    assert earnings_timestamp(dt.date(2026, 9, 8), "am") == et(2026, 9, 8, 9, 30)


def test_an_afternoon_report_anchors_to_the_close() -> None:
    assert earnings_timestamp(dt.date(2026, 9, 8), "pm") == et(2026, 9, 8, 16, 0)


def test_the_two_are_six_and_a_half_hours_apart() -> None:
    """The whole reason `timing` is parsed. Collapsing both to midnight would
    put every afternoon report sixteen hours early and clear an entry on the
    afternoon of the report itself."""
    morning = earnings_timestamp(dt.date(2026, 9, 8), "am")
    afternoon = earnings_timestamp(dt.date(2026, 9, 8), "pm")
    assert afternoon - morning == dt.timedelta(hours=6, minutes=30)


def test_a_half_day_close_is_taken_from_the_calendar_not_assumed() -> None:
    """The market shuts at 13:00 ET the day after Thanksgiving. A hard-coded
    16:00 would place the report three hours after the market had gone."""
    assert earnings_timestamp(dt.date(2026, 11, 27), "pm") == et(2026, 11, 27, 13, 0)


def test_a_non_trading_date_anchors_to_the_next_session_open() -> None:
    """A foreign issuer reporting on a Saturday. The market can first react at
    the next open, and timing carries no information across a closed day."""
    saturday = dt.date(2026, 9, 12)
    assert saturday.weekday() == 5
    expected = regular_session_window(next_trading_day(saturday))
    assert expected is not None
    for timing in ("am", "pm", None):
        assert earnings_timestamp(saturday, timing) == expected.start


def test_unknown_timing_takes_the_conservative_end_of_the_day() -> None:
    """Blocking across the whole report day beats clearing it at the open."""
    assert earnings_timestamp(dt.date(2026, 9, 8), "") == et(2026, 9, 8, 16, 0)
    assert earnings_timestamp(dt.date(2026, 9, 8), None) == et(2026, 9, 8, 16, 0)


def test_timing_is_read_case_and_whitespace_insensitively() -> None:
    assert earnings_timestamp(dt.date(2026, 9, 8), " AM ") == et(2026, 9, 8, 9, 30)


# -- duplicates ---------------------------------------------------------------


def test_a_repeated_symbol_keeps_the_earliest_report() -> None:
    """NAVN is listed on the 9th and the 30th. Keeping the last row seen would
    discard the report three weeks nearer, which is the one that matters."""
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    assert calendar.next_for("NAVN") == et(2026, 9, 9, 16, 0)


def test_an_exact_duplicate_collapses_to_one_entry() -> None:
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    assert len(calendar) == len(calendar.symbols)
    assert "UROY" in calendar.symbols


def test_order_of_arrival_does_not_change_the_answer() -> None:
    reversed_payload = {
        "data": {"results": list(reversed(PAYLOAD["data"]["results"]))}
    }
    forward = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    backward = parse_earnings_calendar(reversed_payload, retrieved_at=RETRIEVED)
    assert forward.next_for("NAVN") == backward.next_for("NAVN")


# -- already-reported rows ----------------------------------------------------


def test_a_report_that_has_already_happened_is_not_a_blackout() -> None:
    """The window can look backwards. A digested report is information, not
    exposure."""
    payload = {"data": {"results": [row("KR", "2026-09-01", "am", actual="1.15")]}}
    calendar = parse_earnings_calendar(payload, retrieved_at=RETRIEVED)
    assert calendar.next_for("KR") is None
    assert calendar.skipped == 0  # dropped deliberately, not failed to parse


def test_a_zero_actual_still_counts_as_reported() -> None:
    """`0.00` is a real result and is falsy in Python. Testing truthiness here
    instead of nullity would resurrect every company that broke even."""
    payload = {"data": {"results": [row("X", "2026-09-01", "am", actual="0.00")]}}
    assert parse_earnings_calendar(payload, retrieved_at=RETRIEVED).next_for("X") is None


# -- malformed input is visible, not silent -----------------------------------


def test_unparseable_rows_are_counted_rather_than_swallowed() -> None:
    payload = {
        "data": {
            "results": [
                row("ADBE", "2026-09-10", "pm"),
                {"symbol": "BAD", "report": {"date": "not-a-date"}},
                {"report": {"date": "2026-09-10"}},  # no symbol
                "garbage",
            ]
        }
    }
    calendar = parse_earnings_calendar(payload, retrieved_at=RETRIEVED)
    assert calendar.skipped == 3
    assert calendar.symbols == frozenset({"ADBE"})


def test_an_empty_or_shapeless_payload_yields_an_empty_calendar() -> None:
    for payload in ({}, {"data": {}}, {"data": {"results": []}}, None, []):
        assert len(parse_earnings_calendar(payload, retrieved_at=RETRIEVED)) == 0


# -- lookup semantics ---------------------------------------------------------


def test_an_unknown_symbol_is_unknown_not_clear() -> None:
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    assert calendar.next_for("SPY") is None


def test_a_past_report_is_not_returned_once_now_is_supplied() -> None:
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    after = et(2026, 9, 11, 10, 0)
    assert calendar.next_for("ADBE") is not None
    assert calendar.next_for("ADBE", now=after) is None


def test_lookup_is_case_insensitive() -> None:
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    assert calendar.next_for("adbe") == calendar.next_for("ADBE")


def test_a_naive_now_is_refused_rather_than_assumed() -> None:
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    with pytest.raises(ValueError, match="timezone-aware"):
        calendar.next_for("ADBE", now=dt.datetime(2026, 9, 11, 10, 0))


# -- tentative dates ----------------------------------------------------------


def test_an_unverified_date_is_kept_and_flagged() -> None:
    """It still blocks. A false block costs one skipped entry; a false pass
    costs an overnight gap on a position whose stop does not run after hours."""
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    event = calendar.event_for("IDWM")
    assert event is not None and event.is_tentative
    assert calendar.next_for("IDWM") is not None


def test_a_verified_date_is_not_tentative() -> None:
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    event = calendar.event_for("ADBE")
    assert event is not None and not event.is_tentative


def test_a_missing_estimate_is_none_rather_than_zero() -> None:
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)
    assert calendar.event_for("IDWM").eps_estimate is None
    assert calendar.event_for("ADBE").eps_estimate == Decimal("1.00")


# -- provenance ---------------------------------------------------------------


def test_provenance_dates_the_fetch_not_the_future_report() -> None:
    """The calendar is a forecast. Stamping `event_time` with the report time
    would date a fact in the future and make a schedule look like an
    observation, which is exactly the confusion the provenance split exists to
    prevent."""
    event = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED).event_for("ADBE")
    assert event.provenance.event_time == RETRIEVED
    assert event.provenance.event_time < event.expected_at


# -- the whole point ----------------------------------------------------------


def test_the_calendar_feeds_the_blackout_the_gate_already_enforces() -> None:
    """End to end: a real payload, through the parser, into the check that was
    written enforceable but unfed."""
    from jarvis.core.enums import TradingMode
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    manager = RiskManager(
        RiskPolicy.load(), trading_mode=TradingMode.LIVE, live_capital_limit=None
    )
    calendar = parse_earnings_calendar(PAYLOAD, retrieved_at=RETRIEVED)

    # Mid-session on the 9th, ADBE reports after the close on the 10th.
    now = et(2026, 9, 9, 15, 0)
    adbe = calendar.next_for("ADBE", now=now)

    # 25 hours, so the hours window does NOT catch it -- see the test below.
    # The holding-period check does, which is the whole reason it exists.
    assert manager._earnings_blackout(adbe, now) is None
    assert manager._earnings_inside_holding_period(adbe, now, dt.timedelta(days=5))

    # A symbol with nothing on the calendar is not refused by either check.
    spy = calendar.next_for("SPY", now=now)
    assert manager._earnings_blackout(spy, now) is None
    assert manager._earnings_inside_holding_period(spy, now, dt.timedelta(days=5)) is None


def test_the_24h_window_misses_the_report_a_swing_entry_is_held_through() -> None:
    """The measurement that motivated the holding-period check, pinned.

    An afternoon entry on the 9th and a report after the close on the 10th are
    25 hours apart. The report is one hour outside a 24h window and squarely
    inside any swing hold, and against the live calendar on 2026-09-05 the
    hours rule refused 0.0% of the 3,618-name liquid universe for exactly this
    reason. If someone widens the window later, this test should fail and be
    re-reasoned rather than quietly deleted.
    """
    from jarvis.core.enums import TradingMode
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    manager = RiskManager(
        RiskPolicy.load(), trading_mode=TradingMode.LIVE, live_capital_limit=None
    )
    entry = et(2026, 9, 9, 15, 0)
    report = earnings_timestamp(dt.date(2026, 9, 10), "pm")

    assert report - entry == dt.timedelta(hours=25)
    assert manager._earnings_blackout(report, entry) is None
    assert manager._earnings_inside_holding_period(report, entry, dt.timedelta(days=2))


def test_a_report_beyond_the_holding_period_does_not_block() -> None:
    """The check must not become an unconditional refusal. NAVN's second report
    is three weeks out; a two-day hold is finished long before it."""
    from jarvis.core.enums import TradingMode
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    manager = RiskManager(
        RiskPolicy.load(), trading_mode=TradingMode.LIVE, live_capital_limit=None
    )
    now = et(2026, 9, 9, 10, 0)
    mid = earnings_timestamp(dt.date(2026, 9, 22), "pm")  # 13.25 days out
    assert manager._earnings_inside_holding_period(mid, now, dt.timedelta(days=2)) is None
    assert manager._earnings_inside_holding_period(mid, now, dt.timedelta(days=20))

    # NAVN's second report is 21.25 days out, past the 20-day cap, so even the
    # longest swing hold this system permits clears it.
    far = earnings_timestamp(dt.date(2026, 9, 30), "pm")
    assert manager._earnings_inside_holding_period(far, now, dt.timedelta(days=20)) is None


def test_an_unstated_horizon_does_not_block() -> None:
    """A signal with no holding period has made no claim this check can test,
    and inventing one would enforce a number nobody chose."""
    from jarvis.core.enums import TradingMode
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    manager = RiskManager(
        RiskPolicy.load(), trading_mode=TradingMode.LIVE, live_capital_limit=None
    )
    now = et(2026, 9, 9, 10, 0)
    soon = earnings_timestamp(dt.date(2026, 9, 10), "pm")
    assert manager._earnings_inside_holding_period(soon, now, None) is None
    assert manager._earnings_inside_holding_period(soon, now, dt.timedelta(0)) is None


def test_an_absurd_horizon_is_capped_rather_than_blacklisting_everything() -> None:
    """A malformed 400-day horizon must not refuse every name with a report on
    the calendar. The cap is the top of the documented swing range."""
    from jarvis.core.enums import TradingMode
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    manager = RiskManager(
        RiskPolicy.load(), trading_mode=TradingMode.LIVE, live_capital_limit=None
    )
    now = et(2026, 9, 9, 10, 0)
    far = earnings_timestamp(dt.date(2026, 11, 20), "pm")  # ~72 days out
    assert manager._earnings_inside_holding_period(far, now, dt.timedelta(days=400)) is None


def test_an_empty_calendar_does_not_become_a_blanket_refusal() -> None:
    empty = EarningsCalendar([])
    assert empty.next_for("ADBE") is None


# -- persistence: the feed and the job that maintains it ----------------------


def test_a_missing_calendar_file_is_an_empty_calendar(tmp_path) -> None:
    """Which reads as "unknown" for every symbol, and the entry gate treats
    unknown as not-refusing. That is the behaviour before this feed existed."""
    from jarvis.providers.broker.earnings import load_calendar

    calendar = load_calendar(tmp_path / "absent.json")
    assert len(calendar) == 0
    assert calendar.next_for("ADBE") is None


def test_a_corrupt_calendar_file_is_not_fatal(tmp_path) -> None:
    from jarvis.providers.broker.earnings import load_calendar

    p = tmp_path / "cal.json"
    p.write_text("{not json", encoding="utf-8")
    assert len(load_calendar(p)) == 0


def test_a_written_calendar_round_trips(tmp_path) -> None:
    from jarvis.providers.broker.earnings import load_calendar

    p = tmp_path / "cal.json"
    p.write_text(json.dumps(PAYLOAD), encoding="utf-8")
    loaded = load_calendar(p)
    assert "ADBE" in loaded.symbols
    assert loaded.next_for("NAVN") == et(2026, 9, 9, 16, 0)


def test_a_loaded_calendar_knows_how_old_it_is(tmp_path) -> None:
    """A stale calendar does not fail loudly -- it quietly stops refusing
    anything, because it cannot know about a report scheduled since it was
    written. Staleness has to be observable rather than inferred."""
    from jarvis.providers.broker.earnings import load_calendar

    p = tmp_path / "cal.json"
    p.write_text(json.dumps(PAYLOAD), encoding="utf-8")
    age = load_calendar(p).age()
    assert age is not None and age < dt.timedelta(minutes=5)


def test_an_in_memory_calendar_reports_unknown_age() -> None:
    assert EarningsCalendar([]).age() is None


def test_the_scheduler_refreshes_the_calendar() -> None:
    """The feed does not ship without the job that maintains it. Leaving a
    calendar nobody refreshes would repeat the exact defect this work removed:
    a check that looks enforced and silently stops refusing."""
    import sys

    sys.path.insert(0, "scripts")
    import run_scheduler

    names = [job.name for job in run_scheduler.build().jobs]
    assert "earnings_calendar" in names


def test_the_refresh_window_exceeds_the_holding_period_cap() -> None:
    """A report must not be able to fall inside a permitted hold while sitting
    outside the fetched window.

    Rewritten 2026-09-20. This asserted `"days=40" in source` -- a string match
    on a literal, which pinned the NUMBER rather than the property that matters.
    40 turned out to be impossible: the API caps at 31 and every call raised,
    so the job had never once succeeded. The test passed throughout, because it
    was checking that the source contained a particular character sequence
    rather than that the window covered the holding period.

    Now it compares the two quantities directly, so lowering the window to 31
    passes and lowering it below the cap fails.
    """
    import sys

    sys.path.insert(0, "scripts")
    import run_scheduler

    from jarvis.risk.policy import RiskPolicy

    cap = RiskPolicy.load().events.max_earnings_horizon_days
    assert run_scheduler.EARNINGS_WINDOW_DAYS > cap
    # And within what the provider will actually accept.
    assert run_scheduler.EARNINGS_WINDOW_DAYS <= 31
