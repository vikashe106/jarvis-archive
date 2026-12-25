"""The second clock.

The interesting cases are all about time being lumpy: early closes, a scheduler
that was down when a window passed, weekends, and an event source that fires
twenty times in a minute about one thing.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.core.clock import ET
from jarvis.scheduler.cadence import AfterClose, BeforeClose, Every, OnEvent


def et(year: int, month: int, day: int, hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(year, month, day, hour, minute, tzinfo=ET)


# A normal Tuesday, and the Friday after Thanksgiving 2024, which closes at 13:00.
NORMAL = dt.date(2024, 11, 19)
EARLY_CLOSE = dt.date(2024, 11, 29)


# -- Every: the original behaviour, unchanged -------------------------------


def test_every_runs_immediately_then_waits() -> None:
    cadence = Every(300.0)
    now = et(2024, 11, 19, 10, 0)
    assert cadence.is_due(now, None)
    assert not cadence.is_due(now + dt.timedelta(seconds=100), now)
    assert cadence.is_due(now + dt.timedelta(seconds=301), now)


def test_every_describes_itself_in_readable_units() -> None:
    assert Every(30).describe() == "every 30s"
    assert Every(900).describe() == "every 15m"
    assert Every(7200).describe() == "every 2h"


# -- BeforeClose: the early-close case --------------------------------------


def test_before_close_fires_in_its_window_on_a_normal_day() -> None:
    cadence = BeforeClose(minutes_before=15)
    assert cadence.is_due(et(2024, 11, 19, 15, 50), None)


def test_before_close_does_not_fire_at_midday() -> None:
    assert not BeforeClose(minutes_before=15).is_due(et(2024, 11, 19, 12, 0), None)


def test_before_close_tracks_an_early_close() -> None:
    """The market shuts at 13:00 ET the day after Thanksgiving. A job pinned to
    15:45 would fire nearly three hours after the close while calling itself a
    pre-close job -- a bug that surfaces six times a year and gets blamed on
    the data."""
    cadence = BeforeClose(minutes_before=15)
    assert cadence.is_due(et(2024, 11, 29, 12, 50), None)
    assert not cadence.is_due(et(2024, 11, 29, 15, 50), None)


def test_before_close_never_fires_after_the_close() -> None:
    cadence = BeforeClose(minutes_before=15, window_minutes=60)
    assert not cadence.is_due(et(2024, 11, 19, 16, 30), None)


def test_a_missed_pre_close_window_is_not_made_up() -> None:
    """Running end-of-session work at 18:00 produces conclusions about a state
    that no longer exists, and any decision from it would be acted on next
    morning against stale premises."""
    cadence = BeforeClose(minutes_before=15)
    assert not cadence.is_due(et(2024, 11, 19, 18, 0), None)


def test_before_close_runs_once_per_trading_day() -> None:
    cadence = BeforeClose(minutes_before=30, window_minutes=30)
    first = et(2024, 11, 19, 15, 35)
    assert cadence.is_due(first, None)
    assert not cadence.is_due(et(2024, 11, 19, 15, 45), first)
    assert cadence.is_due(et(2024, 11, 20, 15, 35), first)


def test_before_close_does_not_fire_on_a_weekend() -> None:
    assert not BeforeClose().is_due(et(2024, 11, 23, 15, 50), None)


def test_before_close_does_not_fire_on_a_holiday() -> None:
    """Thanksgiving Day 2024."""
    assert not BeforeClose().is_due(et(2024, 11, 28, 15, 50), None)


def test_before_close_declares_that_it_needs_the_market_open() -> None:
    assert BeforeClose().market_hours_requirement is True


def test_after_close_declares_that_it_needs_the_market_shut() -> None:
    """False rather than None. Left to the job's default of True, an
    after-close job is skipped on every tick and never runs -- silently."""
    assert AfterClose().market_hours_requirement is False


def test_an_interval_cadence_leaves_the_choice_to_the_caller() -> None:
    assert Every(60).market_hours_requirement is None
    assert OnEvent().market_hours_requirement is None


# -- AfterClose: does fire late ----------------------------------------------


def test_after_close_fires_once_the_session_has_ended() -> None:
    assert AfterClose(minutes_after=30).is_due(et(2024, 11, 19, 16, 35), None)


def test_after_close_does_not_fire_before_the_close() -> None:
    assert not AfterClose(minutes_after=30).is_due(et(2024, 11, 19, 15, 30), None)


def test_after_close_does_fire_late() -> None:
    """Overnight research that starts at 23:00 instead of 16:30 is overnight
    research that started late. Nothing is being timed against a live session,
    so there is no stale-state problem to avoid."""
    assert AfterClose(minutes_after=30).is_due(et(2024, 11, 19, 23, 0), None)


def test_after_close_respects_an_early_close() -> None:
    cadence = AfterClose(minutes_after=30)
    assert cadence.is_due(et(2024, 11, 29, 13, 45), None)
    assert not cadence.is_due(et(2024, 11, 29, 13, 15), None)


def test_after_close_runs_once_per_trading_day() -> None:
    cadence = AfterClose(minutes_after=30)
    first = et(2024, 11, 19, 16, 35)
    assert cadence.is_due(first, None)
    assert not cadence.is_due(et(2024, 11, 19, 22, 0), first)
    assert cadence.is_due(et(2024, 11, 20, 16, 35), first)


def test_a_daily_cadence_counts_eastern_days_not_utc_days() -> None:
    """A job at 20:00 ET is 01:00 UTC the next day. Comparing in UTC would let
    it run twice on the same trading day."""
    cadence = AfterClose(minutes_after=30)
    first = et(2024, 11, 19, 20, 0)  # 2024-11-20 01:00 UTC
    assert not cadence.is_due(et(2024, 11, 19, 22, 0), first)


# -- OnEvent -----------------------------------------------------------------


def test_an_event_job_is_never_due_on_a_clock() -> None:
    cadence = OnEvent()
    assert not cadence.is_due(et(2024, 11, 19, 10, 0), None)
    assert not cadence.is_due(et(2025, 11, 19, 10, 0), None)


def test_an_event_job_is_due_once_triggered() -> None:
    cadence = OnEvent()
    cadence.trigger()
    assert cadence.is_due(et(2024, 11, 19, 10, 0), None)


def test_consuming_the_trigger_stops_it_firing_again() -> None:
    cadence = OnEvent()
    cadence.trigger()
    now = et(2024, 11, 19, 10, 0)
    assert cadence.is_due(now, None)
    cadence.consume()
    assert not cadence.is_due(now, now)


def test_a_burst_of_events_is_throttled() -> None:
    """Twenty headlines about one company in a minute would otherwise run the
    job twenty times, and the twentieth run sees the state the first one did."""
    cadence = OnEvent(min_seconds_between=60.0)
    now = et(2024, 11, 19, 10, 0)
    cadence.trigger()
    assert not cadence.is_due(now, now - dt.timedelta(seconds=10))
    assert cadence.is_due(now, now - dt.timedelta(seconds=120))


def test_an_untriggered_event_job_stays_quiet_even_past_the_throttle() -> None:
    cadence = OnEvent(min_seconds_between=60.0)
    now = et(2024, 11, 19, 10, 0)
    assert not cadence.is_due(now, now - dt.timedelta(hours=5))


def test_every_cadence_describes_itself() -> None:
    for cadence in (Every(60), BeforeClose(), AfterClose(), OnEvent()):
        assert cadence.describe()


# -- integration with the scheduler ------------------------------------------


def test_a_cadence_supersedes_the_interval() -> None:
    from jarvis.scheduler.loop import ScheduledJob

    job = ScheduledJob(
        name="eod",
        interval_seconds=1.0,
        run=lambda: "ok",
        cadence=BeforeClose(minutes_before=15),
    )
    assert not job.is_due(et(2024, 11, 19, 12, 0))
    assert job.is_due(et(2024, 11, 19, 15, 50))


def test_an_after_close_job_is_allowed_to_run_when_the_market_is_shut() -> None:
    """Regression: wired with the default, this job was skipped on every tick
    and never ran once."""
    from jarvis.scheduler.loop import ScheduledJob

    job = ScheduledJob(
        name="overnight",
        interval_seconds=0.0,
        run=lambda: "ok",
        cadence=AfterClose(),
    )
    assert not job.market_hours_only


def test_a_pre_close_job_is_marked_market_hours_only_automatically() -> None:
    from jarvis.scheduler.loop import ScheduledJob

    job = ScheduledJob(
        name="eod",
        interval_seconds=1.0,
        run=lambda: "ok",
        market_hours_only=False,
        cadence=BeforeClose(),
    )
    assert job.market_hours_only


def test_triggering_a_non_event_job_raises_rather_than_doing_nothing() -> None:
    """A caller that thinks it triggered something and did not is worse off
    than one that gets an error."""
    from jarvis.scheduler.loop import ScheduledJob

    job = ScheduledJob(name="poll", interval_seconds=60.0, run=lambda: "ok")
    with pytest.raises(TypeError, match="not event-driven"):
        job.trigger()


def test_the_scheduler_can_trigger_an_event_job_by_name() -> None:
    from jarvis.scheduler.loop import ScheduledJob, Scheduler

    ran: list[str] = []
    job = ScheduledJob(
        name="filing",
        interval_seconds=0.0,
        run=lambda: ran.append("x") or "ok",
        market_hours_only=False,
        cadence=OnEvent(),
    )
    scheduler = Scheduler([job])
    now = et(2024, 11, 19, 10, 0)

    scheduler.tick(now)
    assert ran == []

    scheduler.trigger("filing")
    scheduler.tick(now)
    assert ran == ["x"]

    # The trigger is consumed, so the next tick does nothing.
    scheduler.tick(now)
    assert ran == ["x"]


def test_a_failed_event_job_still_consumes_its_trigger() -> None:
    """Otherwise it re-fires every tick, hammering a broken path until the
    failure counter disables it."""
    from jarvis.scheduler.loop import ScheduledJob, Scheduler

    def explode() -> str:
        raise RuntimeError("provider down")

    job = ScheduledJob(
        name="filing",
        interval_seconds=0.0,
        run=explode,
        market_hours_only=False,
        cadence=OnEvent(),
    )
    scheduler = Scheduler([job])
    now = et(2024, 11, 19, 10, 0)
    scheduler.trigger("filing")
    scheduler.tick(now)
    assert job.total_failures == 1
    scheduler.tick(now)
    assert job.total_failures == 1


def test_triggering_an_unknown_job_raises() -> None:
    from jarvis.scheduler.loop import Scheduler

    with pytest.raises(KeyError):
        Scheduler().trigger("ghost")


def test_a_daily_job_is_not_reported_stale_between_firings() -> None:
    """Reporting it stale overnight would mean the scheduler is permanently
    unhealthy after hours, which teaches the operator to ignore the one signal
    staleness exists to raise."""
    from jarvis.scheduler.loop import ScheduledJob, Scheduler

    job = ScheduledJob(
        name="overnight",
        interval_seconds=0.0,
        run=lambda: "ok",
        market_hours_only=False,
        cadence=AfterClose(),
    )
    scheduler = Scheduler([job])
    scheduler.tick(et(2024, 11, 19, 16, 35))
    health = scheduler.health(et(2024, 11, 20, 9, 0))
    assert health.stale_jobs == []
    assert health.is_healthy


def test_health_renders_the_real_schedule_not_a_misleading_interval() -> None:
    from jarvis.scheduler.loop import ScheduledJob, Scheduler

    scheduler = Scheduler(
        [
            ScheduledJob(
                name="overnight",
                interval_seconds=0.0,
                run=lambda: "ok",
                market_hours_only=False,
                cadence=AfterClose(minutes_after=30),
            )
        ]
    )
    text = scheduler.health(et(2024, 11, 19, 17, 0)).render()
    assert "after the close" in text


class TestAfterCloseCatchUp:
    """A missed overnight job runs late rather than never.

    Measured on 2026-09-20 against the live scheduler state: earnings_calendar
    (AfterClose 60m) and apex_snapshot (75m) showed 0 runs and 0 failures since
    registration on 2026-09-06 -- never attempted. Jobs at 30m and 45m had run
    5 times each. Nothing asked the scheduler anything after ~16:50 ET, because
    the Windows task is WakeToRun=False and the machine sleeps, and the old rule
    required `now` to share an Eastern date with the close.
    """

    def test_a_missed_close_still_fires_the_next_morning(self):
        from jarvis.scheduler.cadence import AfterClose

        # Thursday's close was missed; it is now Friday before the open.
        friday_early = et(2026, 9, 18, 8, 0)
        assert AfterClose(minutes_after=75).is_due(friday_early, None)

    def test_it_does_not_fire_during_the_session_it_follows(self):
        """The flaw two existing tests caught in the first version.

        Firing at 13:15 would have overnight_bars store a half-formed bar
        beside completed ones -- the exact corruption its docstring warns of.
        """
        from jarvis.scheduler.cadence import AfterClose

        midday = et(2026, 9, 18, 13, 15)
        assert not AfterClose(minutes_after=30).is_due(midday, None)

    def test_a_job_that_already_ran_after_that_close_does_not_repeat(self):
        from jarvis.scheduler.cadence import AfterClose

        ran = et(2026, 9, 17, 17, 30)          # Thursday, after the close
        friday_early = et(2026, 9, 18, 8, 0)
        assert not AfterClose(minutes_after=75).is_due(friday_early, ran)

    def test_the_same_day_window_still_works(self):
        from jarvis.scheduler.cadence import AfterClose

        after = et(2026, 9, 18, 17, 20)
        assert AfterClose(minutes_after=75).is_due(after, None)

    def test_catch_up_can_be_switched_off(self):
        from jarvis.scheduler.cadence import AfterClose

        friday_early = et(2026, 9, 18, 8, 0)
        assert not AfterClose(minutes_after=75, catch_up=False).is_due(
            friday_early, None
        )

    def test_a_stale_trigger_expires_rather_than_firing_forever(self):
        """A job disabled for a month must not fire on a month-old close."""
        from jarvis.scheduler.cadence import AfterClose

        # A Saturday far from any session the walk-back window reaches.
        assert not AfterClose(minutes_after=75).is_due(
            et(2026, 9, 19, 8, 0), et(2026, 9, 18, 17, 30)
        )
