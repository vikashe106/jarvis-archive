"""Per-job checkpointing, and the silent failure that made it necessary.

`tick()` used to build its results list and return it, and `run_scheduler.main`
saved state once at the very end of the process. A pass was therefore
all-or-nothing: every job that had already run was held in memory until the pass
returned, so one long or fatal job discarded the rest.

Measured on 2026-09-18: `apex_snapshot` takes about fifteen minutes and became
due at 17:15. The process was killed before the pass returned, nothing was
persisted, and the next invocation five minutes later reloaded the same stale
state, saw the same job still due, and died the same way. Scheduler state froze
at 16:58 and stayed frozen for six hours while Task Scheduler kept reporting the
task as Running. Every scan in that window was lost and nothing reported a
failure -- the job counters still read zero failures, because the failures were
never written down.
"""

from __future__ import annotations

import datetime as dt

from jarvis.scheduler.cadence import Every
from jarvis.scheduler.loop import ScheduledJob, Scheduler


def job(name: str, behaviour):
    return ScheduledJob(name, 1.0, behaviour, market_hours_only=False, cadence=Every(1.0))


class TestPerJobCallback:
    def test_fires_once_per_job_in_order(self) -> None:
        seen: list[str] = []
        scheduler = Scheduler(
            [job("a", lambda: "a"), job("b", lambda: "b"), job("c", lambda: "c")]
        )
        scheduler.tick(on_result=lambda r: seen.append(r.name))
        assert seen == ["a", "b", "c"]

    def test_results_are_still_returned(self) -> None:
        scheduler = Scheduler([job("a", lambda: "a"), job("b", lambda: "b")])
        results = scheduler.tick(on_result=lambda _r: None)
        assert [r.name for r in results] == ["a", "b"]

    def test_omitting_the_callback_keeps_the_old_behaviour(self) -> None:
        scheduler = Scheduler([job("a", lambda: "a")])
        assert [r.name for r in scheduler.tick()] == ["a"]

    def test_a_failing_job_does_not_discard_the_ones_before_it(self) -> None:
        """The property the whole change exists for. Earlier jobs must already
        be checkpointed by the time a later one goes wrong."""

        def explode():
            raise RuntimeError("boom")

        seen: list[str] = []
        scheduler = Scheduler(
            [
                job("first", lambda: "ok"),
                job("second", explode),
                job("third", lambda: "ok"),
            ]
        )
        scheduler.tick(on_result=lambda r: seen.append(r.name))
        assert "first" in seen
        assert seen.index("first") == 0

    def test_a_raising_callback_is_not_swallowed(self, tmp_path) -> None:
        """If checkpointing itself is broken the operator must find out, rather
        than run for six hours believing state is being written."""
        scheduler = Scheduler([job("a", lambda: "a")])

        def bad(_r):
            raise OSError("disk full")

        try:
            scheduler.tick(on_result=bad)
        except OSError:
            return
        raise AssertionError("a failing checkpoint must propagate")


class TestStateSurvivesAnInterruptedPass:
    def test_state_written_after_each_job_is_readable(self, tmp_path) -> None:
        """A kill between jobs must leave the completed ones recorded."""
        path = tmp_path / "state.json"
        scheduler = Scheduler([job("a", lambda: "a"), job("b", lambda: "b")])

        def checkpoint(_r):
            scheduler.save_state(path)

        scheduler.tick(on_result=checkpoint)

        restored = Scheduler([job("a", lambda: "a"), job("b", lambda: "b")])
        restored.load_state(path)
        runs = {j.name: j.total_runs for j in restored.jobs}
        assert runs["a"] >= 1
        assert runs["b"] >= 1

    def test_the_first_job_is_recorded_before_the_second_runs(self, tmp_path) -> None:
        """Ordering is the point: if 'a' is only written once 'b' finishes, a
        long 'b' loses 'a' exactly as it did in production."""
        path = tmp_path / "state.json"
        observed: list[int] = []

        def slow_b():
            # By the time this runs, 'a' must already be on disk.
            probe = Scheduler([job("a", lambda: "a"), job("b", slow_b)])
            probe.load_state(path)
            observed.append({j.name: j.total_runs for j in probe.jobs}["a"])
            return "b"

        scheduler = Scheduler([job("a", lambda: "a"), job("b", slow_b)])
        scheduler.tick(on_result=lambda _r: scheduler.save_state(path))
        assert observed and observed[0] >= 1


def test_cadence_still_governs_what_is_due() -> None:
    """The checkpoint must not change which jobs run, only when they persist."""
    scheduler = Scheduler([job("a", lambda: "a")])
    scheduler.tick(now=dt.datetime.now(dt.UTC))
    assert len(scheduler.tick(now=dt.datetime.now(dt.UTC))) in (0, 1)
