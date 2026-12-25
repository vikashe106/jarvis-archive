"""The scheduler. Runs jobs on a clock, and structurally cannot trade.

Safety invariant 5 is the shape of this module: *the scheduler may never call
order placement*. It is enforced by construction rather than by discipline. The
scheduler holds a `DecisionEngine`, which has no broker and no method that could
acquire one. It has no reference to `ExecutionEngine` and no import of it, and a
test asserts the absence of both. A scheduler that could place an order is a
scheduler that will, at 3am, on a bug.

What it does instead is watch. Reconcile the book against the broker, check
freshness, check circuit breakers, notice when a position has lost its stop,
collect events, and run the decision pipeline in shadow so a record accumulates
of what the system *would* have done. That record is what turns a strategy from
a backtest into something with live evidence behind it.

Three design choices worth stating.

**One failing job never stops the loop.** A dead provider at 09:35 must not mean
no reconciliation at 09:40. Failures are counted, logged and surfaced through
`health()`; a job that fails repeatedly is disabled rather than retried forever.

**Jobs know whether they need the market open.** Polling quotes at 3am wastes
API quota and produces stale-data alarms about a market that is simply closed.
Event collection, by contrast, runs regardless, because news does not keep
market hours.

**The heartbeat is recorded, not assumed.** A scheduler that silently stopped
looks identical to a quiet market. `health()` reports the last successful run of
every job so that difference is visible.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from jarvis.core.clock import ensure_aware, is_regular_hours, utc_now
from jarvis.scheduler.cadence import Cadence, Every, OnEvent

__all__ = [
    "JobResult",
    "JobStatus",
    "ScheduledJob",
    "Scheduler",
    "SchedulerHealth",
]


def _parse_moment(value: object) -> dt.datetime | None:
    """Read a stored timestamp, tolerating anything that is not one."""
    if not isinstance(value, str):
        return None
    try:
        return ensure_aware(dt.datetime.fromisoformat(value))
    except ValueError:
        return None


class JobStatus(StrEnum):
    OK = "OK"
    FAILED = "FAILED"
    SKIPPED_MARKET_CLOSED = "SKIPPED_MARKET_CLOSED"
    DISABLED = "DISABLED"


@dataclass
class JobResult:
    """What one execution of one job did."""

    name: str
    status: JobStatus
    at: dt.datetime
    duration_seconds: float = 0.0
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status is JobStatus.OK


ACCOUNT_MONITORS = ("loss_limits", "reconcile", "position_monitor")


@dataclass(frozen=True)
class MonitorReport:
    """An adverse observation is a completed check. Keep polling for recovery."""

    detail: str
    clear: bool


@dataclass
class ScheduledJob:
    """One thing the scheduler does, and how often.

    `market_hours_only` exists because polling quotes overnight burns quota and
    raises stale-data alarms about a market that is merely closed. News
    collection sets it False: stories do not keep market hours, and the archive
    is the one thing where a missed run is permanently unrecoverable.
    """

    name: str
    interval_seconds: float
    run: Callable[[], str | MonitorReport]
    market_hours_only: bool = True
    max_consecutive_failures: int = 5

    # The second clock. When set it supersedes `interval_seconds`, which stays
    # for the polling jobs where an interval is the honest description. A job
    # squaring the book before the close, one doing overnight research, and one
    # reacting to a filing are three different kinds of "when", and expressing
    # them all as intervals is what produced jobs that fire at 3am and jobs that
    # fire after the bell they were meant to precede.
    cadence: Cadence | None = None

    last_run: dt.datetime | None = None
    last_success: dt.datetime | None = None
    consecutive_failures: int = 0
    total_runs: int = 0
    total_failures: int = 0
    disabled_reason: str = ""
    monitor_clear: bool | None = None

    def __post_init__(self) -> None:
        # A cadence defined relative to the close knows whether it needs the
        # market open; the caller should not have to remember. An after-close
        # job left on the default would be skipped on every tick and never run.
        if self.cadence is not None:
            requirement = self.cadence.market_hours_requirement
            if requirement is not None:
                self.market_hours_only = requirement

    @property
    def is_disabled(self) -> bool:
        return bool(self.disabled_reason)

    @property
    def schedule(self) -> str:
        if self.cadence is not None:
            return self.cadence.describe()
        return Every(self.interval_seconds).describe()

    def is_due(self, now: dt.datetime) -> bool:
        if self.is_disabled:
            return False
        if self.cadence is not None:
            return self.cadence.is_due(now, self.last_run)
        if self.last_run is None:
            return True
        return (now - self.last_run).total_seconds() >= self.interval_seconds

    def trigger(self) -> None:
        """Fire an event-driven job on the next tick.

        Raises for a job that is not event-driven rather than silently doing
        nothing, because a caller that thinks it has triggered something and has
        not is worse off than one that gets an error.
        """
        if not isinstance(self.cadence, OnEvent):
            raise TypeError(
                f"job {self.name!r} is not event-driven (cadence="
                f"{self.schedule!r}); only an OnEvent job can be triggered"
            )
        self.cadence.trigger()

    def execute(self, now: dt.datetime) -> JobResult:
        """Run the job, absorbing any exception it raises.

        Absorbed rather than propagated: a dead provider at 09:35 must not mean
        no reconciliation at 09:40. The failure is counted and surfaced, and a
        job that keeps failing is disabled rather than retried forever, because
        a loop hammering a broken endpoint every five minutes is worse than one
        that stopped and said so.
        """
        self.last_run = now
        self.total_runs += 1
        # Consumed on execution rather than on success: a triggered job that
        # failed has still consumed its event, and re-firing it every tick
        # would hammer a broken path until the failure counter disabled it.
        if isinstance(self.cadence, OnEvent):
            self.cadence.consume()

        if self.market_hours_only and not is_regular_hours(now):
            return JobResult(
                self.name,
                JobStatus.SKIPPED_MARKET_CLOSED,
                now,
                detail="market closed",
            )

        started = utc_now()
        try:
            # Coerced, not assumed. `detail` is typed `str` and every job but
            # one returned one; `earnings_calendar` returned a dict, and the
            # only consumer sliced it -- `detail[:110]` raises KeyError on a
            # dict. That happened inside the result callback, which is also
            # where state is saved, so the job's run was never recorded AND the
            # tick aborted, taking every job registered after it with it.
            # earnings_calendar and apex_snapshot had 0 runs and 0 failures for
            # a fortnight because of this.
            self.monitor_clear = None
            produced = self.run()
            if isinstance(produced, MonitorReport):
                self.monitor_clear = produced.clear is True
                produced = produced.detail
            detail = produced if isinstance(produced, str) else (
                "" if produced is None else str(produced)
            )
        except Exception as exc:
            self.consecutive_failures += 1
            self.total_failures += 1
            failure = type(exc).__name__
            if self.name not in ACCOUNT_MONITORS:
                failure += f": {str(exc)[:200]}"
            if self.consecutive_failures >= self.max_consecutive_failures:
                self.disabled_reason = (
                    f"{self.consecutive_failures} consecutive failures; "
                    f"last was {failure}"
                )
            return JobResult(
                self.name,
                JobStatus.FAILED,
                now,
                duration_seconds=(utc_now() - started).total_seconds(),
                detail=failure,
            )

        self.consecutive_failures = 0
        self.last_success = now
        return JobResult(
            self.name,
            JobStatus.OK,
            now,
            duration_seconds=(utc_now() - started).total_seconds(),
            detail=detail,
        )


@dataclass
class SchedulerHealth:
    """Whether the loop is actually alive and doing its work."""

    started_at: dt.datetime
    now: dt.datetime
    cycles: int
    jobs: list[ScheduledJob] = field(default_factory=list)
    recent: list[JobResult] = field(default_factory=list)

    @property
    def disabled_jobs(self) -> list[str]:
        return [j.name for j in self.jobs if j.is_disabled]

    @property
    def stale_jobs(self) -> list[str]:
        """Jobs overdue by more than three intervals.

        A scheduler that silently stopped looks exactly like a quiet market, so
        staleness is measured rather than assumed.
        """
        out = []
        for job in self.jobs:
            if job.is_disabled:
                continue
            if job.last_success is None:
                if job.consecutive_failures:
                    out.append(f"{job.name} (failed without a successful run)")
                continue
            # Staleness is defined against an interval. A once-a-day or
            # event-driven job has none, and reporting it stale between firings
            # would mean the scheduler is permanently unhealthy overnight --
            # which would teach the operator to ignore the one signal this
            # exists to raise.
            if job.cadence is not None and not isinstance(job.cadence, Every):
                continue
            budget = (
                job.cadence.seconds
                if isinstance(job.cadence, Every)
                else job.interval_seconds
            )
            overdue = (self.now - job.last_success).total_seconds()
            if budget > 0 and overdue > 3 * budget:
                out.append(f"{job.name} ({overdue / 60:.0f}m since last success)")
        return out

    @property
    def is_healthy(self) -> bool:
        return not self.disabled_jobs and not self.stale_jobs and all(
            j.monitor_clear is True and not j.consecutive_failures
            for j in self.jobs if j.name in ACCOUNT_MONITORS
        )

    def render(self) -> str:
        lines = [
            "SCHEDULER",
            "=" * 72,
            f"  started    {self.started_at:%Y-%m-%d %H:%M:%S} UTC",
            f"  cycles     {self.cycles}",
            f"  healthy    {self.is_healthy}",
            "",
            f"  {'job':<24}{'schedule':>22}{'runs':>7}{'fails':>7}  last ok",
        ]
        for job in self.jobs:
            last = f"{job.last_success:%H:%M:%S}" if job.last_success else "never"
            flag = "  DISABLED" if job.is_disabled else ""
            if not flag and job.name in ACCOUNT_MONITORS and (
                job.monitor_clear is not True or job.consecutive_failures
            ):
                flag = "  CHECK REQUIRED"
            lines.append(
                f"  {job.name:<24}{job.schedule:>22}"
                f"{job.total_runs:>7}{job.total_failures:>7}  {last}{flag}"
            )
        for job in self.jobs:
            if job.is_disabled:
                if job.name in ACCOUNT_MONITORS:
                    lines.append(f"    {job.name}: {job.consecutive_failures} failures, review required")
                else:
                    lines.append(f"    {job.name}: {job.disabled_reason}")
        if self.stale_jobs:
            lines.append("\n  STALE:")
            lines.extend(f"    {s}" for s in self.stale_jobs)
        return "\n".join(lines)


class Scheduler:
    """Runs jobs on their intervals. Cannot place orders, by construction.

    There is deliberately no `submit`, no broker, and no `ExecutionEngine`
    anywhere in this class. Anything that wants to trade must be invoked by a
    human through the execution path, which re-derives its own permission from
    the gate ledger.
    """

    def __init__(self, jobs: list[ScheduledJob] | None = None) -> None:
        self.jobs: list[ScheduledJob] = list(jobs or [])
        self.started_at = utc_now()
        self.cycles = 0
        self.history: list[JobResult] = []
        self.max_history = 500

    def add(self, job: ScheduledJob) -> ScheduledJob:
        self.jobs.append(job)
        return job

    # -- persistence -------------------------------------------------------
    #
    # Job state lives in memory, which is right for a long-running process and
    # wrong for the `--once` form this is meant to run in behind Task Scheduler.
    # Without persistence every invocation sees every job as never-run: an
    # after-close job would fire on all of them, so the overnight bar refresh
    # would run every five minutes all night, and the event collector would
    # spend three times its API budget. The state file is what makes "run one
    # pass and exit" behave like a scheduler rather than like a loop with
    # amnesia.

    def save_state(self, path: Path) -> bool:
        """Write per-job timing and failure counts. Never raises.

        A scheduler that refuses to run because it could not write its
        bookkeeping is worse than one that repeats a job.
        """
        payload = {
            "saved_at": utc_now().isoformat(),
            "cycles": self.cycles,
            "jobs": {
                job.name: {
                    "last_run": job.last_run.isoformat() if job.last_run else None,
                    "last_success": (
                        job.last_success.isoformat() if job.last_success else None
                    ),
                    "consecutive_failures": job.consecutive_failures,
                    "total_runs": job.total_runs,
                    "total_failures": job.total_failures,
                    "disabled_reason": job.disabled_reason,
                    **({"monitor_clear": job.monitor_clear}
                       if job.name in ACCOUNT_MONITORS else {}),
                }
                for job in self.jobs
            },
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(path)
            return True
        except (OSError, ValueError):
            # ValueError as well as OSError: a path containing a null byte
            # raises the former, and "never raises" has to mean it. A scheduler
            # that refuses to run because it could not write its bookkeeping is
            # worse than one that repeats a job.
            return False

    def load_state(self, path: Path) -> bool:
        """Restore scheduling metadata. Return false if recovery is unsafe.

        Ordinary jobs are matched by name and new ones start clean.
        Account monitors require a stored disablement field so a truncated
        checkpoint cannot silently re-enable them.

        A disabled job stays disabled across a restart. That is deliberate: a
        job disables itself after repeated failure, the usual cause is something
        nobody has fixed yet, and letting a restart clear it would turn the
        failure counter into a way of hammering a broken endpoint indefinitely.
        Re-enabling remains an operator action.
        """
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False

        saved = payload.get("jobs") if isinstance(payload, dict) else None
        if not isinstance(saved, dict):
            return False
        for job in self.jobs:
            entry = saved.get(job.name)
            if job.name in ACCOUNT_MONITORS and (
                not isinstance(entry, dict) or not isinstance(entry.get("disabled_reason"), str)
            ):
                return False  # a missing row cannot authorize reactivation
        self.cycles = int(payload.get("cycles") or 0)
        for job in self.jobs:
            entry = saved.get(job.name)
            if not isinstance(entry, dict):
                continue
            job.last_run = _parse_moment(entry.get("last_run"))
            job.last_success = _parse_moment(entry.get("last_success"))
            job.consecutive_failures = int(entry.get("consecutive_failures") or 0)
            job.total_runs = int(entry.get("total_runs") or 0)
            job.total_failures = int(entry.get("total_failures") or 0)
            job.disabled_reason = str(entry.get("disabled_reason") or "")
            clear = entry.get("monitor_clear") if job.name in ACCOUNT_MONITORS else None
            job.monitor_clear = clear if isinstance(clear, bool) else None
        return True

    def trigger(self, name: str) -> None:
        """Fire an event-driven job by name on the next tick.

        The event path into the scheduler. It confers no new authority: a
        triggered job is the same callable a timed job would have been, and
        this class still holds no broker and no ExecutionEngine.
        """
        for job in self.jobs:
            if job.name == name:
                job.trigger()
                return
        raise KeyError(f"no job named {name!r}")

    def due(self, now: dt.datetime | None = None) -> list[ScheduledJob]:
        moment = ensure_aware(now) if now else utc_now()
        return [j for j in self.jobs if j.is_due(moment)]

    def tick(
        self,
        now: dt.datetime | None = None,
        on_result: Callable[[JobResult], None] | None = None,
    ) -> list[JobResult]:
        """Run everything currently due. One pass, no sleeping.

        Separated from the sleeping loop so the scheduling logic can be tested
        without waiting in real time, and so a caller can drive it from an
        external timer such as Task Scheduler.

        `on_result` is called after each job finishes, and exists so the caller
        can checkpoint. Without it a pass is all-or-nothing: the results of
        every job that already ran are held in memory until the pass returns,
        so one long or fatal job discards the rest.

        That is not hypothetical. `apex_snapshot` takes about fifteen minutes
        and became due at 17:15 on 2026-09-18. The process was killed before the
        pass returned, so nothing was persisted; the next invocation five
        minutes later reloaded the same stale state, saw the same job still due,
        and died the same way. Scheduler state froze at 16:58 and stayed there
        for six hours while the task kept reporting that it was running. Every
        scan in that window was lost, and nothing reported a failure.
        """
        moment = ensure_aware(now) if now else utc_now()
        self.cycles += 1
        results = []
        for job in self.due(moment):
            outcome = job.execute(moment)
            results.append(outcome)
            if on_result is not None:
                on_result(outcome)
        self.history.extend(results)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]
        return results

    def health(self, now: dt.datetime | None = None) -> SchedulerHealth:
        moment = ensure_aware(now) if now else utc_now()
        return SchedulerHealth(
            started_at=self.started_at,
            now=moment,
            cycles=self.cycles,
            jobs=list(self.jobs),
            recent=self.history[-20:],
        )

    def reset_failures(self, name: str, *, actor: str) -> None:
        """Re-enable a disabled job. Operator only.

        A job disables itself after repeated failure; letting the system
        re-enable it would defeat the purpose, since the usual cause is
        something that has not been fixed yet.
        """
        if actor != "operator":
            raise PermissionError(
                f"only an operator may re-enable a disabled job; actor={actor!r}"
            )
        for job in self.jobs:
            if job.name == name:
                job.disabled_reason = ""
                job.consecutive_failures = 0
                return
        raise KeyError(f"no job named {name!r}")
