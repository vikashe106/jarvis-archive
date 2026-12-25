"""When a job is due. The second clock.

The original scheduler had one notion of time: an interval in seconds. That is
right for polling and wrong for everything a swing system actually does on a
schedule. Squaring a book before the close, computing overnight research after
it, and reacting to a filing when it lands are three different kinds of "when",
and expressing them as intervals produces jobs that fire at 3am, jobs that fire
after the bell they were supposed to precede, and jobs that cannot be triggered
by anything except the passage of time.

Four cadences, and the reasoning behind the awkward parts.

**`Every` is the old behaviour**, unchanged, so nothing that worked stops
working.

**`BeforeClose` honours early closes.** The market shuts at 13:00 ET on the day
after Thanksgiving, Christmas Eve and a handful of others. A job hard-coded to
15:45 ET would fire two and three-quarter hours *after* the close on those days
while appearing to be a pre-close job, which is the sort of bug that only
manifests six times a year and is then blamed on the data. `regular_close_time`
already knows the real close for each date, so the trigger is defined relative
to it.

**A missed pre-close window does not fire late.** If the scheduler was down at
15:45 and comes back at 18:00, running the pre-close job then would compute
end-of-session state hours after the session, and any decision derived from it
would be acted on the next morning against stale premises. The window closes
with the market. After-close work behaves the opposite way and does fire late,
because overnight research at 23:00 is merely overnight research that started
late.

**Daily cadences count trading days, not calendar days.** A job that ran on
Friday is not due again on Saturday.

**`OnEvent` is never due on a clock.** It fires only when something triggers it,
which is what makes an event-driven path possible at all. It does not weaken the
scheduler's central invariant: jobs are callables the scheduler holds, the
scheduler holds no broker and no ExecutionEngine, and a triggered job is no
closer to placing an order than a timed one.
"""

from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from dataclasses import dataclass

from jarvis.core.clock import (
    ET,
    REGULAR_OPEN,
    is_trading_day,
    regular_close_time,
    to_et,
)

__all__ = [
    "AfterClose",
    "BeforeClose",
    "Cadence",
    "Every",
    "OnEvent",
]


class Cadence(ABC):
    """Whether a job should run now, given when it last ran."""

    @abstractmethod
    def is_due(self, now: dt.datetime, last_run: dt.datetime | None) -> bool: ...

    @abstractmethod
    def describe(self) -> str: ...

    @property
    def market_hours_requirement(self) -> bool | None:
        """Whether this cadence needs the market open, or None to leave it open.

        Tri-state on purpose. A cadence defined relative to the close knows the
        answer and the caller should not have to remember it -- an after-close
        job left on the default `market_hours_only=True` is skipped on every
        single tick and never runs at all, silently, which is exactly what
        happened the first time the overnight job was wired up. `Every` and
        `OnEvent` return None because an interval says nothing either way.
        """
        return None


@dataclass(frozen=True)
class Every(Cadence):
    """Fixed interval. The original behaviour, unchanged."""

    seconds: float

    def is_due(self, now: dt.datetime, last_run: dt.datetime | None) -> bool:
        if last_run is None:
            return True
        return (now - last_run).total_seconds() >= self.seconds

    def describe(self) -> str:
        if self.seconds >= 3600:
            return f"every {self.seconds / 3600:.0f}h"
        if self.seconds >= 60:
            return f"every {self.seconds / 60:.0f}m"
        return f"every {self.seconds:.0f}s"


def _et_date(moment: dt.datetime) -> dt.date:
    return to_et(moment).date()


def _ran_today(now: dt.datetime, last_run: dt.datetime | None) -> bool:
    """Whether the job has already run during this Eastern trading date.

    Eastern rather than UTC because the trading day is an Eastern concept: a job
    running at 16:30 ET is at 20:30 UTC the same day, but one at 20:00 ET is at
    01:00 UTC the *next* day, and a UTC comparison would let it run twice.
    """
    return last_run is not None and _et_date(last_run) == _et_date(now)


@dataclass(frozen=True)
class BeforeClose(Cadence):
    """Once per trading day, in a window ending at the close.

    `minutes_before` sets when the window opens; it closes when the market does,
    early closes included. A missed window is not made up: running end-of-session
    work after the session produces conclusions about a state that no longer
    exists, and any decision from it would be acted on next morning against
    stale premises.
    """

    minutes_before: int = 15
    window_minutes: int = 20

    def is_due(self, now: dt.datetime, last_run: dt.datetime | None) -> bool:
        eastern = to_et(now)
        date = eastern.date()
        if not is_trading_day(date) or _ran_today(now, last_run):
            return False

        close = dt.datetime.combine(date, regular_close_time(date), tzinfo=ET)
        opens_at = close - dt.timedelta(minutes=self.minutes_before)
        # The window ends at the close itself, never after it.
        ends_at = min(
            opens_at + dt.timedelta(minutes=self.window_minutes), close
        )
        return opens_at <= eastern <= ends_at

    def describe(self) -> str:
        return f"{self.minutes_before}m before the close"

    @property
    def market_hours_requirement(self) -> bool:
        return True


@dataclass(frozen=True)
class AfterClose(Cadence):
    """Once per trading day, any time after the close.

    Unlike `BeforeClose` this does fire late. Overnight research that starts at
    23:00 instead of 16:30 is overnight research that started late; there is no
    equivalent of acting on a stale session state, because the session is over
    either way and nothing is being timed against it.

    `catch_up` extends that to the next morning, and the comment on it records
    the two jobs that had never run once because it did not.
    """

    minutes_after: int = 30

    #: Whether a missed run may still happen after midnight.
    #:
    #: MEASURED, not a preference. The original rule required `now` to be on the
    #: same Eastern date as the close, so a job could only ever fire between
    #: (close + minutes_after) and that midnight. On a machine that sleeps in the
    #: evening, that window is simply missed and the next day is a new date with
    #: a new window, so the job never runs AT ALL rather than running late.
    #:
    #: Measured on 2026-09-20 against the live scheduler state:
    #:
    #:     overnight_bars    AfterClose(30m)  5 runs, last 16:33 ET
    #:     shadow_decisions  AfterClose(45m)  5 runs, last 16:48 ET
    #:     earnings_calendar AfterClose(60m)  0 runs, never once
    #:     apex_snapshot     AfterClose(75m)  0 runs, never once
    #:
    #: Zero runs and zero failures: never attempted, not failing. The cadence
    #: was correct and nothing ever asked it after 16:50 ET, because the task is
    #: registered WakeToRun=False and the machine sleeps. Two jobs the operator
    #: believed were running had never executed since registration on 2026-09-06.
    #:
    #: This is what the class docstring already claims -- "overnight research
    #: that starts at 23:00 instead of 16:30 is overnight research that started
    #: late" -- extended to the case where the machine was not awake at 23:00
    #: either. The job still runs once per close; it is the DEADLINE that moves,
    #: from midnight to the next close.
    catch_up: bool = True

    def is_due(self, now: dt.datetime, last_run: dt.datetime | None) -> bool:
        eastern = to_et(now)
        date = eastern.date()

        close_today = dt.datetime.combine(date, regular_close_time(date), tzinfo=ET)
        ready_today = is_trading_day(date) and eastern >= close_today + dt.timedelta(
            minutes=self.minutes_after
        )

        if ready_today:
            return not _ran_today(now, last_run)

        if not self.catch_up:
            return False

        # NEVER during a session, and this is not a detail. Two existing tests
        # caught the first version firing at 13:15 ET on a trading day, which
        # would have had `overnight_bars` fetch a half-formed bar and store it
        # beside completed ones -- precisely what that job's docstring warns
        # against. A missed overnight job may run late; it may not run DURING
        # the session it was meant to follow.
        if is_trading_day(date):
            open_at = dt.datetime.combine(date, REGULAR_OPEN, tzinfo=ET)
            if open_at <= eastern < close_today + dt.timedelta(
                minutes=self.minutes_after
            ):
                return False

        # Past the window, or on a non-trading day: has a close been missed?
        # Walk back to the most recent session whose post-close window opened,
        # and fire if the job has not run since it. Bounded at a week so a job
        # disabled for a month does not fire on a month-old trigger.
        probe = date - dt.timedelta(days=1)
        for _ in range(7):
            if is_trading_day(probe):
                opened = dt.datetime.combine(
                    probe, regular_close_time(probe), tzinfo=ET
                ) + dt.timedelta(minutes=self.minutes_after)
                return last_run is None or to_et(last_run) < opened
            probe -= dt.timedelta(days=1)
        return False

    def describe(self) -> str:
        return f"{self.minutes_after}m after the close"

    @property
    def market_hours_requirement(self) -> bool:
        # False, not None. The whole point of this cadence is to run when the
        # market is shut, so leaving it to the caller's default guarantees a
        # job that never fires.
        return False


@dataclass
class OnEvent(Cadence):
    """Never due on a clock. Fires only when triggered.

    This is the event-driven half of the two-clock architecture: a filing, a
    halt, a gap through a stop. `min_seconds_between` exists because an event
    source that emits a burst -- twenty headlines about one company in a minute
    -- would otherwise run the job twenty times, and the twentieth run sees the
    same state as the first.

    Being triggerable does not make a job more dangerous than a timed one. Jobs
    are callables the scheduler holds; the scheduler holds no broker and no
    ExecutionEngine, so neither kind can submit an order.
    """

    min_seconds_between: float = 0.0
    _pending: bool = False

    def trigger(self) -> None:
        self._pending = True

    def is_due(self, now: dt.datetime, last_run: dt.datetime | None) -> bool:
        if not self._pending:
            return False
        throttled = (
            last_run is not None
            and (now - last_run).total_seconds() < self.min_seconds_between
        )
        return not throttled

    def consume(self) -> None:
        """Clear the trigger. Called by the scheduler once the job has run."""
        self._pending = False

    def describe(self) -> str:
        return "on event"
