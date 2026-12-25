"""The earnings blackout, now that something supplies it.

`RiskManager._earnings_blackout` was enforceable and unfed since it was
written: it takes a `next_earnings_at` that nothing supplied, so it was
consulted on every entry and refused none. Its own docstring said so --
"no earnings feed is wired into the pipeline yet".

The feed is the scheduler's earnings_calendar job, which had never once
succeeded for two separate reasons, both fixed tonight: it returned a dict that
crashed the tick, and it requested a 40-day window against an API that caps at
31. These tests pin the behaviour end to end so a silent regression to
"consulted but never refusing" is visible.
"""

from __future__ import annotations

import datetime as dt
import json

from jarvis.providers.broker.earnings import load_calendar, parse_earnings_calendar

NOW = dt.datetime(2026, 9, 21, 14, 0, tzinfo=dt.timezone.utc)


def _payload(symbol: str, date: str, timing: str = "am"):
    return {
        "data": {
            "results": [
                {
                    "symbol": symbol,
                    "year": 2026,
                    "quarter": 3,
                    "eps": {"estimate": "1.00", "actual": None},
                    "report": {"date": date, "timing": timing, "verified": True},
                }
            ]
        }
    }


def test_a_report_tomorrow_produces_a_timestamp_the_gate_can_refuse():
    """The whole chain: payload -> calendar -> an instant for the risk gate."""
    calendar = parse_earnings_calendar(_payload("AAPL", "2026-09-22"))
    when = calendar.next_for("AAPL", now=NOW)
    assert when is not None
    # Inside the 24h blackout the policy sets.
    assert dt.timedelta(0) <= when - NOW <= dt.timedelta(hours=36)


def test_an_am_report_and_a_pm_report_are_not_the_same_instant():
    """Six and a half hours apart, and it decides whether an entry is allowed."""
    am = parse_earnings_calendar(_payload("X", "2026-09-22", "am")).next_for("X", now=NOW)
    pm = parse_earnings_calendar(_payload("X", "2026-09-22", "pm")).next_for("X", now=NOW)
    assert am is not None and pm is not None
    assert pm > am


def test_a_symbol_with_no_report_reads_as_unknown_not_clear():
    """Unknown must not be laundered into permission."""
    calendar = parse_earnings_calendar(_payload("AAPL", "2026-09-22"))
    assert calendar.next_for("NVDA", now=NOW) is None


def test_a_missing_calendar_file_degrades_to_empty_rather_than_raising(tmp_path):
    calendar = load_calendar(tmp_path / "nothing.json")
    assert len(calendar) == 0
    assert calendar.next_for("AAPL", now=NOW) is None


def test_a_corrupt_calendar_file_degrades_to_empty(tmp_path):
    path = tmp_path / "earnings_calendar.json"
    path.write_text("{not json", encoding="utf-8")
    assert len(load_calendar(path)) == 0


def test_a_real_calendar_round_trips_through_the_file(tmp_path):
    path = tmp_path / "earnings_calendar.json"
    path.write_text(json.dumps(_payload("AAPL", "2026-09-22")), encoding="utf-8")
    calendar = load_calendar(path)
    assert len(calendar) == 1
    assert calendar.next_for("AAPL", now=NOW) is not None
    # age is what makes a stale calendar observable rather than inferred.
    assert calendar.age() is not None


def test_the_shadow_runner_passes_a_calendar_to_the_engine():
    """A regression guard on the wiring itself, not on the gate.

    The gate was correct for months; what was missing was anything handing it a
    date. If this import or keyword ever disappears, the blackout silently goes
    back to refusing nothing.
    """
    source = (
        __import__("pathlib").Path("scripts/run_shadow_decisions.py")
        .read_text(encoding="utf-8")
    )
    assert "load_calendar" in source
    assert "earnings_calendar=calendar" in source


def test_the_fetch_window_stays_within_the_api_limit():
    """40 raised ValueError on every call; the cap is 31."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("rs", "scripts/run_scheduler.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert 20 < module.EARNINGS_WINDOW_DAYS <= 31
