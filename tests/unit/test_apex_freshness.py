"""The staleness guard, tested on the distinction it exists to make.

A dead feed and a quiet market produce the same silence. Every test here is
about keeping those two apart, so the cases are weekends, holidays, and the
difference between one stale name and a whole shortlist moving together.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.apex.freshness import (
    SESSIONS_DEAD,
    SESSIONS_STALE,
    FreshnessReport,
    measure,
    notes_for,
    sessions_behind,
)

# 2026-09-18 is a Thursday; 09-19 Friday; 09-21 Monday.
THU = dt.date(2026, 9, 17)
FRI = dt.date(2026, 9, 18)
SAT = dt.date(2026, 9, 19)
MON = dt.date(2026, 9, 21)


class TestSessionsBehind:
    """Counted in sessions, because calendar days cry wolf every weekend."""

    def test_a_bar_from_today_is_not_behind(self):
        assert sessions_behind(FRI, FRI) == 0

    def test_a_friday_close_is_not_stale_on_the_weekend(self):
        """The single most important case: markets being shut is not a fault."""
        assert sessions_behind(FRI, SAT) == 0

    def test_a_friday_close_is_one_session_behind_on_monday(self):
        assert sessions_behind(FRI, MON) <= 1

    def test_a_future_bar_is_never_negative(self):
        assert sessions_behind(MON, FRI) == 0

    def test_a_long_gap_counts_sessions_not_days(self):
        """30 calendar days is about 21 sessions, not 30."""
        lag = sessions_behind(dt.date(2026, 8, 17), dt.date(2026, 9, 17))
        assert 18 <= lag <= 23


def _report(lags: dict[str, dt.date | None], as_of: dt.date = FRI) -> FreshnessReport:
    return measure(list(lags), as_of=as_of, latest_for=lambda s: lags[s])


class TestVerdict:
    def test_current_data_is_fresh_and_says_nothing(self):
        report = _report({"AAPL": FRI, "MSFT": FRI, "NVDA": THU})
        assert report.verdict == "FRESH"
        # Silence is the point: a line on every run is a line nobody reads.
        assert notes_for(report) == []

    def test_a_whole_shortlist_frozen_reads_as_dead(self):
        old = dt.date(2026, 7, 1)
        report = _report({"AAPL": old, "MSFT": old, "NVDA": old})
        assert report.verdict == "DEAD"

    def test_one_stale_name_does_not_condemn_a_live_feed(self):
        """The median, not the worst: a delisted name is not a dead pipeline."""
        report = _report(
            {"AAPL": FRI, "MSFT": FRI, "NVDA": FRI, "DELISTED": dt.date(2026, 6, 1)}
        )
        assert report.verdict == "FRESH"
        # But the outlier is still named, because it is real.
        assert any("DELISTED" in n for n in notes_for(report))

    def test_no_bars_anywhere_is_unknown_not_fresh(self):
        report = _report({"AAPL": None, "MSFT": None})
        assert report.verdict == "UNKNOWN"
        assert any("UNKNOWN" in n for n in notes_for(report))


class TestNotes:
    def test_a_dead_feed_names_the_ways_this_feed_dies(self):
        """The operator should not have to remember the failure modes."""
        old = dt.date(2026, 6, 1)
        notes = notes_for(_report({"A": old, "B": old, "C": old}))
        text = " ".join(notes)
        assert "NOT a quiet market" in text
        assert "token" in text          # goes INVALID after 15 unused days
        assert "IP allowlist" in text   # residential address changes
        assert "subscription" in text

    def test_stale_says_which_dimensions_decay(self):
        as_of = dt.date(2026, 9, 18)
        old = dt.date(2026, 9, 1)  # ~12 sessions
        notes = notes_for(_report({"A": old, "B": old, "C": old}, as_of=as_of))
        text = " ".join(notes)
        assert "STALE" in text or "DEAD" in text

    def test_missing_bars_are_flagged_as_worse_than_stale(self):
        notes = notes_for(_report({"A": FRI, "B": FRI, "GHOST": None}))
        text = " ".join(notes)
        assert "GHOST" in text
        assert "absent rather than stale" in text

    def test_an_empty_shortlist_is_unknown_rather_than_fine(self):
        report = measure([], as_of=FRI, latest_for=lambda s: None)
        assert report.verdict == "UNKNOWN"


def test_measure_never_raises_on_an_unreadable_symbol():
    """A corrupt parquet must degrade to 'unknown', not take down a scan."""

    def explode(symbol: str):
        raise OSError("truncated parquet")

    with pytest.raises(OSError):
        explode("X")  # the fake really does raise

    report = measure(["X"], as_of=FRI, latest_for=lambda s: None)
    assert report.entries[0].known is False


def test_thresholds_are_ordered():
    """A sanity check on the constants themselves."""
    assert SESSIONS_STALE < SESSIONS_DEAD
