"""The scheduler, and the invariant that it cannot trade.

Safety invariant 5: the scheduler may never call order placement. The tests
that matter here assert absence -- no broker, no ExecutionEngine, no submit --
because a scheduler that *could* place an order is one that eventually will, at
3am, on a bug, with nobody watching.
"""

from __future__ import annotations

import datetime as dt
import inspect

import pytest

from jarvis.scheduler.loop import (
    JobStatus,
    ScheduledJob,
    Scheduler,
)

# A Tuesday, 14:00 UTC = 10:00 ET, regular hours.
OPEN = dt.datetime(2026, 9, 1, 14, 0, tzinfo=dt.UTC)
# The same Tuesday at 03:00 UTC, long before the open.
CLOSED = dt.datetime(2026, 9, 1, 3, 0, tzinfo=dt.UTC)


def job(name: str = "test", interval: float = 300.0, **kw) -> ScheduledJob:
    kw.setdefault("run", lambda: "done")
    return ScheduledJob(name=name, interval_seconds=interval, **kw)


# -- invariant 5: the scheduler cannot trade --------------------------------


def test_the_scheduler_exposes_no_way_to_place_an_order() -> None:
    """Structural, not documentary."""
    scheduler = Scheduler()
    for forbidden in (
        "submit", "place_order", "broker", "client", "submitter",
        "execution_engine", "execute_order",
    ):
        assert not hasattr(scheduler, forbidden), f"Scheduler exposes {forbidden}"


def test_the_scheduler_module_never_imports_the_execution_engine() -> None:
    """An import is the first step toward a call.

    Checked against the parsed module rather than its source text. A substring
    search over the source cannot tell an import from a docstring explaining
    that there is no import, so it fails on prose describing the very invariant
    it exists to protect -- and the cheapest way to make such a test pass is to
    delete the explanation, which makes the codebase worse. This project has
    already had one over-broad safety test of exactly this shape, grepping for
    "force" and firing on the word "enforced".
    """
    import ast

    import jarvis.scheduler.loop as module

    tree = ast.parse(inspect.getsource(module))
    forbidden = {"ExecutionEngine", "execute_order", "place_order"}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported = {alias.name for alias in node.names}
            assert not imported & forbidden, f"imports {imported & forbidden}"
            assert "execution" not in (node.module or ""), (
                f"imports from {node.module}"
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "execution" not in alias.name, f"imports {alias.name}"
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden, f"references {node.id}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden, f"references .{node.attr}"


def test_no_job_can_smuggle_in_an_override_parameter() -> None:
    parameters = set(inspect.signature(ScheduledJob).parameters)
    assert not parameters & {"force", "override", "bypass", "skip_gates"}


# -- one failure never stops the loop ---------------------------------------


def test_a_raising_job_does_not_propagate() -> None:
    """A dead provider at 09:35 must not mean no reconciliation at 09:40."""

    def explode() -> str:
        raise RuntimeError("provider is down")

    scheduler = Scheduler([job("broken", run=explode, market_hours_only=False)])
    results = scheduler.tick(OPEN)
    assert results[0].status is JobStatus.FAILED
    assert "provider is down" in results[0].detail


def test_one_broken_job_does_not_stop_the_others() -> None:
    ran: list[str] = []

    def explode() -> str:
        raise RuntimeError("nope")

    def works() -> str:
        ran.append("yes")
        return "ok"

    scheduler = Scheduler(
        [
            job("broken", run=explode, market_hours_only=False),
            job("healthy", run=works, market_hours_only=False),
        ]
    )
    scheduler.tick(OPEN)
    assert ran == ["yes"]


def test_a_repeatedly_failing_job_disables_itself() -> None:
    """A loop hammering a broken endpoint every five minutes is worse than one
    that stopped and said so."""

    def explode() -> str:
        raise RuntimeError("still down")

    unit = job("broken", interval=0.0, run=explode, market_hours_only=False)
    scheduler = Scheduler([unit])
    for i in range(5):
        scheduler.tick(OPEN + dt.timedelta(seconds=i))
    assert unit.is_disabled
    assert "5 consecutive failures" in unit.disabled_reason


def test_a_disabled_job_stops_being_due() -> None:
    unit = job("broken", interval=0.0, run=lambda: (_ for _ in ()).throw(RuntimeError()))
    unit.market_hours_only = False
    scheduler = Scheduler([unit])
    for i in range(6):
        scheduler.tick(OPEN + dt.timedelta(seconds=i))
    assert scheduler.due(OPEN + dt.timedelta(seconds=100)) == []


def test_a_success_resets_the_failure_streak() -> None:
    state = {"fail": True}

    def flaky() -> str:
        if state["fail"]:
            raise RuntimeError("transient")
        return "recovered"

    unit = job("flaky", interval=0.0, run=flaky, market_hours_only=False)
    scheduler = Scheduler([unit])
    scheduler.tick(OPEN)
    assert unit.consecutive_failures == 1
    state["fail"] = False
    scheduler.tick(OPEN + dt.timedelta(seconds=1))
    assert unit.consecutive_failures == 0


def test_only_an_operator_may_re_enable_a_job() -> None:
    """The usual cause of repeated failure is something not yet fixed."""
    unit = job("broken", interval=0.0, run=lambda: (_ for _ in ()).throw(RuntimeError()))
    unit.market_hours_only = False
    scheduler = Scheduler([unit])
    for i in range(5):
        scheduler.tick(OPEN + dt.timedelta(seconds=i))
    assert unit.is_disabled

    with pytest.raises(PermissionError, match="only an operator"):
        scheduler.reset_failures("broken", actor="system")
    scheduler.reset_failures("broken", actor="operator")
    assert not unit.is_disabled


def test_re_enabling_an_unknown_job_is_refused() -> None:
    with pytest.raises(KeyError):
        Scheduler().reset_failures("ghost", actor="operator")


# -- market hours ------------------------------------------------------------


def test_market_hours_jobs_skip_when_closed() -> None:
    """Polling quotes at 3am burns quota and raises alarms about a market that
    is merely closed."""
    scheduler = Scheduler([job("quotes", market_hours_only=True)])
    result = scheduler.tick(CLOSED)[0]
    assert result.status is JobStatus.SKIPPED_MARKET_CLOSED


def test_always_on_jobs_run_when_closed() -> None:
    """News does not keep market hours, and the event archive is the one place
    where a missed run is permanently unrecoverable."""
    scheduler = Scheduler([job("news", market_hours_only=False)])
    assert scheduler.tick(CLOSED)[0].status is JobStatus.OK


def test_a_skipped_job_is_not_counted_as_a_failure() -> None:
    unit = job("quotes", market_hours_only=True)
    Scheduler([unit]).tick(CLOSED)
    assert unit.total_failures == 0
    assert unit.consecutive_failures == 0


# -- scheduling --------------------------------------------------------------


def test_a_job_runs_immediately_the_first_time() -> None:
    assert Scheduler([job(market_hours_only=False)]).due(OPEN)


def test_a_job_waits_for_its_interval() -> None:
    scheduler = Scheduler([job("x", interval=300.0, market_hours_only=False)])
    scheduler.tick(OPEN)
    assert scheduler.due(OPEN + dt.timedelta(seconds=100)) == []
    assert scheduler.due(OPEN + dt.timedelta(seconds=301))


def test_ticking_runs_only_what_is_due() -> None:
    scheduler = Scheduler(
        [
            job("fast", interval=60.0, market_hours_only=False),
            job("slow", interval=3600.0, market_hours_only=False),
        ]
    )
    scheduler.tick(OPEN)
    later = scheduler.tick(OPEN + dt.timedelta(seconds=120))
    assert [r.name for r in later] == ["fast"]


def test_history_is_bounded() -> None:
    """An unbounded log in a process meant to run for weeks is a leak."""
    scheduler = Scheduler([job("x", interval=0.0, market_hours_only=False)])
    scheduler.max_history = 10
    for i in range(50):
        scheduler.tick(OPEN + dt.timedelta(seconds=i))
    assert len(scheduler.history) <= 10


# -- health ------------------------------------------------------------------


def test_a_silently_stopped_scheduler_is_detectable() -> None:
    """A loop that stopped looks exactly like a quiet market unless measured."""
    unit = job("recon", interval=300.0, market_hours_only=False)
    scheduler = Scheduler([unit])
    scheduler.tick(OPEN)
    health = scheduler.health(OPEN + dt.timedelta(hours=2))
    assert unit.name in " ".join(health.stale_jobs)
    assert not health.is_healthy


def test_a_running_scheduler_reports_healthy() -> None:
    scheduler = Scheduler([job("recon", interval=300.0, market_hours_only=False)])
    scheduler.tick(OPEN)
    assert scheduler.health(OPEN + dt.timedelta(seconds=60)).is_healthy


def test_a_never_run_job_is_not_reported_stale() -> None:
    """It has not failed, it simply has not started."""
    health = Scheduler([job(market_hours_only=False)]).health(OPEN)
    assert health.stale_jobs == []


def test_health_renders_every_job() -> None:
    scheduler = Scheduler(
        [job("alpha", market_hours_only=False), job("beta", market_hours_only=False)]
    )
    scheduler.tick(OPEN)
    text = scheduler.health(OPEN).render()
    assert "alpha" in text and "beta" in text and "cycles" in text


def test_the_execution_engine_check_can_actually_fail() -> None:
    """A safety test that cannot fail is decoration.

    Exercises the same AST rules against sources that should be rejected, so
    the real check above is known to be load-bearing rather than merely green.
    """
    import ast

    forbidden = {"ExecutionEngine", "execute_order", "place_order"}

    def violates(source: str) -> bool:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                if {a.name for a in node.names} & forbidden:
                    return True
                if "execution" in (node.module or ""):
                    return True
            elif isinstance(node, ast.Import):
                if any("execution" in a.name for a in node.names):
                    return True
            elif (isinstance(node, ast.Name) and node.id in forbidden) or (isinstance(node, ast.Attribute) and node.attr in forbidden):
                return True
        return False

    assert violates("from jarvis.execution.engine import ExecutionEngine")
    assert violates("import jarvis.execution.engine")
    assert violates("def f():\n    return ExecutionEngine()")
    assert violates("def f(self):\n    return self.broker.place_order(1)")
    # Prose describing the invariant is not a violation of it.
    assert not violates('"""Holds no ExecutionEngine at all."""\nx = 1')


def test_an_event_triggered_job_gains_no_new_authority() -> None:
    """The second clock adds a way to start a job, not a way to place an order.
    A triggered job is the same callable a timed job would have been."""
    from jarvis.scheduler.cadence import OnEvent

    scheduler = Scheduler([job("evt", cadence=OnEvent(), market_hours_only=False)])
    scheduler.trigger("evt")
    for forbidden in ("submit", "place_order", "broker", "execution_engine"):
        assert not hasattr(scheduler, forbidden)


# -- state survives a restart, which is what makes --once a scheduler -------


def test_job_timing_survives_a_restart(tmp_path) -> None:
    """Without this, every Task Scheduler invocation sees every job as
    never-run: the after-close bar refresh fires every five minutes all night."""
    path = tmp_path / "state.json"
    unit = job("poll", interval=900.0, market_hours_only=False)
    first = Scheduler([unit])
    first.tick(OPEN)
    assert unit.last_run is not None
    first.save_state(path)

    revived = job("poll", interval=900.0, market_hours_only=False)
    second = Scheduler([revived])
    second.load_state(path)
    # Only 60 seconds have passed against a 900-second interval.
    assert not revived.is_due(OPEN + dt.timedelta(seconds=60))
    assert revived.is_due(OPEN + dt.timedelta(seconds=1000))


def test_a_daily_job_does_not_refire_after_a_restart(tmp_path) -> None:
    from jarvis.scheduler.cadence import AfterClose

    path = tmp_path / "state.json"
    evening = dt.datetime(2026, 9, 1, 21, 0, tzinfo=dt.UTC)  # 17:00 ET
    unit = job("overnight", cadence=AfterClose(minutes_after=30))
    first = Scheduler([unit])
    assert first.tick(evening)[0].status is JobStatus.OK
    first.save_state(path)

    revived = job("overnight", cadence=AfterClose(minutes_after=30))
    Scheduler([revived]).load_state(path)
    assert not revived.is_due(evening + dt.timedelta(minutes=5))
    assert not revived.is_due(evening + dt.timedelta(hours=4))


def test_a_disabled_job_stays_disabled_across_a_restart(tmp_path) -> None:
    """A job disables itself after repeated failure and the usual cause is
    something nobody has fixed. Letting a restart clear it would turn the
    failure counter into a way of hammering a broken endpoint forever."""
    path = tmp_path / "state.json"
    unit = job("broken", interval=0.0, run=lambda: (_ for _ in ()).throw(RuntimeError()))
    unit.market_hours_only = False
    first = Scheduler([unit])
    for i in range(5):
        first.tick(OPEN + dt.timedelta(seconds=i))
    assert unit.is_disabled
    first.save_state(path)

    revived = job("broken", interval=0.0, market_hours_only=False)
    Scheduler([revived]).load_state(path)
    assert revived.is_disabled
    assert not revived.is_due(OPEN + dt.timedelta(hours=5))


def test_a_new_job_starts_clean_and_a_removed_one_is_ignored(tmp_path) -> None:
    """Editing the job list must not break the scheduler."""
    path = tmp_path / "state.json"
    Scheduler([job("old", market_hours_only=False)]).save_state(path)

    fresh = job("brand_new", market_hours_only=False)
    scheduler = Scheduler([fresh])
    scheduler.load_state(path)  # contains only "old"
    assert fresh.last_run is None
    assert fresh.is_due(OPEN)


def test_missing_or_corrupt_state_starts_fresh_rather_than_raising(tmp_path) -> None:
    unit = job("poll", market_hours_only=False)
    scheduler = Scheduler([unit])
    scheduler.load_state(tmp_path / "nope.json")
    assert unit.is_due(OPEN)

    broken = tmp_path / "broken.json"
    broken.write_text("{not json at all", encoding="utf-8")
    scheduler.load_state(broken)
    assert unit.is_due(OPEN)


def test_saving_to_an_unwritable_path_does_not_raise(tmp_path) -> None:
    """A scheduler that refuses to run because it could not write bookkeeping
    is worse than one that repeats a job."""
    scheduler = Scheduler([job("poll", market_hours_only=False)])
    scheduler.save_state(tmp_path / "x\x00y" / "state.json")


def test_persisted_state_confers_no_new_authority(tmp_path) -> None:
    """It records timing and failures. There is no field a state file could
    set that would let the scheduler trade."""
    path = tmp_path / "state.json"
    Scheduler([job("poll", market_hours_only=False)]).save_state(path)
    import json as _json

    payload = _json.loads(path.read_text(encoding="utf-8"))
    allowed = {
        "last_run", "last_success", "consecutive_failures",
        "total_runs", "total_failures", "disabled_reason",
    }
    for entry in payload["jobs"].values():
        assert set(entry) <= allowed
