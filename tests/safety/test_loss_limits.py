"""Loss limits.

In tests/safety because these are the hard limits the mandate names, and because
they were entirely unenforced until now: the enum values, the self-expiry rules
and the policy fields all existed, and nothing ever measured a loss.

The properties that matter are what the monitor refuses to do. It never clears a
breaker. It never reports "within limits" when it means "not measured". And it
never re-trips something already active.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.core.enums import CircuitBreakerReason
from jarvis.risk.breakers import RiskState
from jarvis.risk.loss_limits import LossLimitMonitor, LossStatus
from jarvis.risk.policy import LossLimits, RiskPolicy

NOW = dt.datetime(2026, 9, 5, 18, 0, tzinfo=dt.UTC)


def monitor(**kw) -> LossLimitMonitor:
    return LossLimitMonitor(limits=LossLimits(**kw))


def assess(m: LossLimitMonitor, **kw):
    kw.setdefault("equity_now", Decimal("10000"))
    return m.assess(**kw)


# -- the limits actually bite ------------------------------------------------


def test_a_daily_loss_past_the_limit_breaches() -> None:
    """3% is the policy default. Down 4% on the session is a breach."""
    result = assess(
        monitor(),
        equity_now=Decimal("9600"),
        equity_session_start=Decimal("10000"),
    )
    assert result.is_breached
    assert CircuitBreakerReason.DAILY_LOSS_LIMIT in result.breaches


def test_a_daily_loss_inside_the_limit_does_not() -> None:
    result = assess(
        monitor(),
        equity_now=Decimal("9800"),
        equity_session_start=Decimal("10000"),
    )
    assert result.status is LossStatus.WITHIN_LIMITS
    assert not result.breaches


def test_a_gain_never_breaches() -> None:
    result = assess(
        monitor(),
        equity_now=Decimal("11000"),
        equity_session_start=Decimal("10000"),
        equity_week_start=Decimal("10000"),
        equity_peak=Decimal("10000"),
    )
    assert result.status is LossStatus.WITHIN_LIMITS


def test_the_weekly_limit_is_separate_from_the_daily_one() -> None:
    """Down 7% on the week but only 1% today: the weekly limit still bites."""
    result = assess(
        monitor(),
        equity_now=Decimal("9300"),
        equity_session_start=Decimal("9400"),
        equity_week_start=Decimal("10000"),
    )
    assert CircuitBreakerReason.WEEKLY_LOSS_LIMIT in result.breaches
    assert CircuitBreakerReason.DAILY_LOSS_LIMIT not in result.breaches


def test_drawdown_is_measured_from_the_peak_not_the_open() -> None:
    """A position held at a loss counts as much as one sold at a loss, which is
    the behaviour a drawdown limit exists to catch."""
    result = assess(
        monitor(),
        equity_now=Decimal("8000"),
        equity_session_start=Decimal("8050"),
        equity_peak=Decimal("10000"),
    )
    assert CircuitBreakerReason.DRAWDOWN_LIMIT in result.breaches
    assert result.drawdown_pct == pytest.approx(Decimal("-0.2"))


def test_consecutive_losses_reach_a_limit_too() -> None:
    result = assess(
        monitor(),
        equity_session_start=Decimal("10000"),
        consecutive_losses=5,
    )
    assert CircuitBreakerReason.STRATEGY_HEALTH_FAILURE in result.breaches


def test_one_fewer_loss_is_not_a_breach() -> None:
    result = assess(
        monitor(),
        equity_session_start=Decimal("10000"),
        consecutive_losses=4,
    )
    assert not result.breaches


def test_several_limits_can_breach_at_once() -> None:
    result = assess(
        monitor(),
        equity_now=Decimal("8000"),
        equity_session_start=Decimal("10000"),
        equity_week_start=Decimal("10000"),
        equity_peak=Decimal("10000"),
    )
    assert len(result.breaches) == 3


# -- unknown is not the same as safe ----------------------------------------


def test_missing_equity_is_unknown_not_within_limits() -> None:
    """Collapsing these is how a missing data feed becomes a clean bill of
    health."""
    result = monitor().assess(equity_now=None)
    assert result.status is LossStatus.UNKNOWN
    assert not result.is_breached


def test_no_reference_points_at_all_is_unknown() -> None:
    result = assess(monitor())
    assert result.status is LossStatus.UNKNOWN


def test_a_partially_measurable_assessment_still_reports_what_it_checked() -> None:
    """Knowing the daily number and not the weekly one is more useful than
    refusing to answer."""
    result = assess(
        monitor(),
        equity_now=Decimal("9900"),
        equity_session_start=Decimal("10000"),
    )
    assert result.status is LossStatus.WITHIN_LIMITS
    assert result.daily_pct is not None
    assert result.weekly_pct is None
    assert any("week-start" in n for n in result.notes)


def test_a_missing_reference_never_silently_passes() -> None:
    """A limit that could not be evaluated has not been satisfied."""
    result = assess(
        monitor(),
        equity_now=Decimal("5000"),
        equity_session_start=Decimal("5000"),
        equity_peak=None,
    )
    assert result.drawdown_pct is None
    assert CircuitBreakerReason.DRAWDOWN_LIMIT not in result.breaches
    assert any("peak equity" in n for n in result.notes)


def test_a_zero_or_negative_reference_is_treated_as_missing() -> None:
    result = assess(
        monitor(), equity_now=Decimal("100"), equity_session_start=Decimal("0")
    )
    assert result.daily_pct is None


# -- applying the assessment -------------------------------------------------


def test_applying_a_breach_trips_the_breaker() -> None:
    state = RiskState()
    result = assess(
        monitor(),
        equity_now=Decimal("9600"),
        equity_session_start=Decimal("10000"),
    )
    assert LossLimitMonitor.apply(result, state, now=NOW) == 1
    assert state.is_tripped(CircuitBreakerReason.DAILY_LOSS_LIMIT, NOW)
    assert state.new_risk_blocked(NOW)


def test_applying_twice_does_not_accumulate_trips() -> None:
    """A monitor running every five minutes must not stack ninety identical
    trips over a bad afternoon."""
    state = RiskState()
    result = assess(
        monitor(),
        equity_now=Decimal("9600"),
        equity_session_start=Decimal("10000"),
    )
    LossLimitMonitor.apply(result, state, now=NOW)
    assert LossLimitMonitor.apply(result, state, now=NOW) == 0
    assert len(state.trips) == 1


def test_applying_a_clean_assessment_trips_nothing() -> None:
    state = RiskState()
    result = assess(
        monitor(),
        equity_now=Decimal("10000"),
        equity_session_start=Decimal("10000"),
    )
    assert LossLimitMonitor.apply(result, state, now=NOW) == 0
    assert not state.new_risk_blocked(NOW)


def test_the_monitor_never_clears_a_breaker() -> None:
    """Clearing is the operator's act or the calendar's. A monitor that could
    clear what it set would let a portfolio oscillate in and out of trading
    during exactly the conditions that tripped it."""
    state = RiskState()
    state.trip(CircuitBreakerReason.DAILY_LOSS_LIMIT, "earlier breach", now=NOW)

    healthy = assess(
        monitor(),
        equity_now=Decimal("10000"),
        equity_session_start=Decimal("10000"),
    )
    LossLimitMonitor.apply(healthy, state, now=NOW)
    assert state.is_tripped(CircuitBreakerReason.DAILY_LOSS_LIMIT, NOW)


def test_the_monitor_exposes_no_way_to_clear_or_trade() -> None:
    built = monitor()
    for forbidden in ("clear", "reset", "resume", "submit", "broker", "place_order"):
        assert not hasattr(built, forbidden)


def test_asking_a_question_does_not_trip_anything() -> None:
    """Assessment and application are separate calls so a caller cannot trip a
    breaker merely by looking."""
    state = RiskState()
    assess(
        monitor(),
        equity_now=Decimal("1000"),
        equity_session_start=Decimal("10000"),
    )
    assert not state.trips


# -- the policy is the source of the numbers --------------------------------


def test_the_monitor_uses_the_shipped_policy_limits() -> None:
    limits = RiskPolicy.load().loss_limits
    assert limits.max_daily_loss_pct == Decimal("0.03")
    assert limits.max_weekly_loss_pct == Decimal("0.06")
    assert limits.max_drawdown_pct == Decimal("0.15")
    assert limits.max_consecutive_losses == 5

    result = LossLimitMonitor(limits=limits).assess(
        equity_now=Decimal("9690"), equity_session_start=Decimal("10000")
    )
    assert result.is_breached


def test_a_tighter_policy_bites_sooner() -> None:
    tight = monitor(max_daily_loss_pct=Decimal("0.01"))
    result = assess(
        tight, equity_now=Decimal("9850"), equity_session_start=Decimal("10000")
    )
    assert result.is_breached


def test_the_assessment_renders_its_reasoning() -> None:
    result = assess(
        monitor(),
        equity_now=Decimal("9600"),
        equity_session_start=Decimal("10000"),
    )
    text = result.render()
    assert "BREACHED" in text
    assert "daily" in text
    assert "breaches the" in text


# -- the marks a loss is measured against -----------------------------------


def marks(tmp_path):
    from jarvis.risk.loss_limits import EquityMarks

    return EquityMarks.load(tmp_path / "equity_marks.json")


def test_the_session_mark_is_set_once_per_trading_day(tmp_path) -> None:
    """A falling account must not quietly re-baseline itself. If the mark moved
    with equity, the daily loss would always read zero."""
    m = marks(tmp_path)
    morning = dt.datetime(2026, 9, 8, 14, 0, tzinfo=dt.UTC)  # 10:00 ET
    m.observe(Decimal("10000"), morning)
    m.observe(Decimal("9000"), morning + dt.timedelta(hours=3))
    assert m.session_start == Decimal("10000")


def test_a_new_trading_day_rolls_the_session_mark(tmp_path) -> None:
    m = marks(tmp_path)
    m.observe(Decimal("10000"), dt.datetime(2026, 9, 8, 14, 0, tzinfo=dt.UTC))
    m.observe(Decimal("9000"), dt.datetime(2026, 9, 9, 14, 0, tzinfo=dt.UTC))
    assert m.session_start == Decimal("9000")


def test_the_session_rolls_on_eastern_dates_not_utc(tmp_path) -> None:
    """20:00 ET is 00:00 UTC the next day. Keying on UTC would reset the daily
    limit in the middle of the after-hours session."""
    m = marks(tmp_path)
    m.observe(Decimal("10000"), dt.datetime(2026, 9, 8, 18, 0, tzinfo=dt.UTC))
    m.observe(Decimal("9000"), dt.datetime(2026, 9, 9, 1, 0, tzinfo=dt.UTC))
    assert m.session_start == Decimal("10000")


def test_the_peak_only_ever_rises(tmp_path) -> None:
    m = marks(tmp_path)
    now = dt.datetime(2026, 9, 8, 14, 0, tzinfo=dt.UTC)
    for value in ("10000", "12000", "8000", "9000"):
        m.observe(Decimal(value), now)
    assert m.peak == Decimal("12000")


def test_the_week_mark_rolls_on_monday(tmp_path) -> None:
    m = marks(tmp_path)
    friday = dt.datetime(2026, 9, 11, 14, 0, tzinfo=dt.UTC)
    monday = dt.datetime(2026, 9, 14, 14, 0, tzinfo=dt.UTC)
    m.observe(Decimal("10000"), friday)
    assert m.week_start == Decimal("10000")
    m.observe(Decimal("9500"), monday)
    assert m.week_start == Decimal("9500")


def test_marks_survive_a_restart(tmp_path) -> None:
    """A process restarting at lunchtime must not measure the afternoon's loss
    from lunchtime -- which is exactly when a loss limit matters."""
    path = tmp_path / "equity_marks.json"
    from jarvis.risk.loss_limits import EquityMarks

    morning = dt.datetime(2026, 9, 8, 14, 0, tzinfo=dt.UTC)
    first = EquityMarks.load(path)
    first.observe(Decimal("10000"), morning)
    first.save()

    revived = EquityMarks.load(path)
    revived.observe(Decimal("9600"), morning + dt.timedelta(hours=3))
    assert revived.session_start == Decimal("10000")
    assert revived.peak == Decimal("10000")

    result = LossLimitMonitor(limits=LossLimits()).assess(
        equity_now=Decimal("9600"), equity_session_start=revived.session_start
    )
    assert result.is_breached


def test_corrupt_marks_start_fresh_rather_than_raising(tmp_path) -> None:
    path = tmp_path / "equity_marks.json"
    path.write_text("{ not json", encoding="utf-8")
    from jarvis.risk.loss_limits import EquityMarks

    m = EquityMarks.load(path)
    assert m.session_start is None
    assert m.peak is None


def test_saving_to_an_unwritable_path_does_not_raise(tmp_path) -> None:
    """Losing a mark must not stop a monitoring run."""
    from jarvis.risk.loss_limits import EquityMarks

    m = EquityMarks(path=tmp_path / "x\x00y" / "marks.json")
    m.observe(Decimal("100"), dt.datetime(2026, 9, 8, 14, 0, tzinfo=dt.UTC))
    m.save()


# -- the job is actually wired ----------------------------------------------


def test_the_loss_limit_job_is_registered_in_the_scheduler() -> None:
    """The whole finding was that this machinery existed and nothing ran it."""
    import importlib.util as u
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    spec = u.spec_from_file_location("rs", repo / "scripts/run_scheduler.py")
    module = u.module_from_spec(spec)
    saved, sys.argv = sys.argv, ["x"]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = saved

    names = {j.name for j in module.build().jobs}
    assert "loss_limits" in names


def test_the_loss_limit_job_persists_what_it_trips() -> None:
    """A breaker tripped in memory and not written to disk is cleared by the
    next process restart, which is the failure the whole persistence design of
    RiskState exists to prevent."""
    source = (
        __import__("pathlib").Path(__file__).resolve().parents[2]
        / "scripts/run_scheduler.py"
    ).read_text(encoding="utf-8")
    job = source[source.index("def make_loss_limit_job"):source.index("def make_monitor_job")]
    assert "RiskState.load_default()" in job
    assert "state.save(DEFAULT_STATE_PATH)" in job
