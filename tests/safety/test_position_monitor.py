"""The position monitor.

In tests/safety because the properties that matter are invariants about what the
monitor may and may not do: it may never widen a stop, it may never place an
order, a stale quote may neither fabricate nor suppress an exit, and an
unprotected position must be escalated rather than silently liquidated.
"""

from __future__ import annotations

import datetime as dt
import inspect
from decimal import Decimal

import pytest

from jarvis.core.enums import RegimeLabel
from jarvis.core.signals import ExitPlan, ExitReason
from jarvis.execution.monitor import (
    ExitDecision,
    MonitorConfig,
    PositionMonitor,
    PositionView,
    Urgency,
)

NOW = dt.datetime(2026, 9, 2, 15, 0, tzinfo=dt.UTC)


def position(
    *,
    last_price: str | None = "100",
    price_age_seconds: float = 10.0,
    entry: str = "100",
    held_days: int = 3,
    session_open: str | None = None,
    highest: str | None = None,
    is_long: bool = True,
) -> PositionView:
    return PositionView(
        symbol="AAA",
        quantity=Decimal("10"),
        entry_price=Decimal(entry),
        entry_time=NOW - dt.timedelta(days=held_days),
        is_long=is_long,
        last_price=Decimal(last_price) if last_price is not None else None,
        last_price_time=NOW - dt.timedelta(seconds=price_age_seconds),
        session_open=Decimal(session_open) if session_open else None,
        highest_since_entry=Decimal(highest) if highest else None,
    )


def plan(**kw) -> ExitPlan:
    kw.setdefault("is_long", True)
    return ExitPlan(**kw)


MONITOR = PositionMonitor()


# -- it cannot trade ---------------------------------------------------------


def test_the_monitor_exposes_no_way_to_place_an_order() -> None:
    """It produces decisions. Acting on one is the execution engine's job and
    goes through the gate ledger like any other order."""
    for forbidden in (
        "submit", "place_order", "broker", "client", "submitter",
        "execution_engine", "execute_order",
    ):
        assert not hasattr(MONITOR, forbidden)


def test_the_monitor_module_never_references_an_order_path() -> None:
    import ast

    import jarvis.execution.monitor as module

    tree = ast.parse(inspect.getsource(module))
    forbidden = {"ExecutionEngine", "place_order", "execute_order", "submit"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in forbidden
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden


def test_no_evaluate_parameter_can_bypass_a_check() -> None:
    parameters = set(inspect.signature(PositionMonitor.evaluate).parameters)
    assert not parameters & {"force", "override", "bypass", "skip_checks"}


# -- stops may only ratchet --------------------------------------------------


def test_a_trailing_rule_may_tighten_a_stop() -> None:
    decision = MONITOR.evaluate(
        position(last_price="120", highest="120"),
        plan(stop_price=Decimal("95"), trailing_pct=Decimal("0.10")),
        NOW,
    )
    assert decision.suggested_stop == Decimal("108.00")
    assert not decision.should_exit


def test_a_trailing_rule_may_never_loosen_a_stop() -> None:
    """A trailing rule that could widen a stop is how a small loss becomes an
    account-ending one."""
    decision = MONITOR.evaluate(
        position(last_price="102", highest="102"),
        plan(stop_price=Decimal("99"), trailing_pct=Decimal("0.10")),
        NOW,
    )
    # 10% below 102 is 91.8, which is below the existing 99. Refused.
    assert decision.suggested_stop is None


def test_the_underlying_plan_refuses_a_widening_stop_outright() -> None:
    existing = plan(stop_price=Decimal("95"))
    with pytest.raises(ValueError, match="refusing to widen"):
        existing.tighten_to(Decimal("90"))


def test_a_short_position_trails_downward() -> None:
    decision = MONITOR.evaluate(
        position(last_price="80", highest="80", is_long=False),
        plan(stop_price=Decimal("105"), trailing_pct=Decimal("0.10"), is_long=False),
        NOW,
    )
    assert decision.suggested_stop == Decimal("88.00")


# -- a stale quote neither fabricates nor suppresses an exit -----------------


def test_a_stale_quote_does_not_trigger_a_stop() -> None:
    """'The stop was hit' is a claim a forty-minute-old price cannot support --
    the price may have recovered."""
    decision = MONITOR.evaluate(
        position(last_price="90", price_age_seconds=2400),
        plan(stop_price=Decimal("95")),
        NOW,
    )
    assert not decision.should_exit
    assert decision.price_checks_skipped


def test_a_stale_quote_does_not_suppress_a_time_stop() -> None:
    """Blocking a non-price exit on data freshness would mean holding a
    position the system has already decided to close, because it could not get
    a quote. Increasing risk needs healthy systems; reducing it does not."""
    decision = MONITOR.evaluate(
        position(price_age_seconds=99_999, held_days=30),
        plan(stop_price=Decimal("95")),
        NOW,
    )
    assert decision.should_exit
    assert decision.reason is ExitReason.TIME_STOP


def test_a_missing_quote_does_not_suppress_a_paused_strategy_exit() -> None:
    decision = MONITOR.evaluate(
        position(last_price=None),
        plan(stop_price=Decimal("95")),
        NOW,
        strategy_paused=True,
    )
    assert decision.should_exit
    assert decision.reason is ExitReason.STRATEGY_PAUSED


def test_a_missing_quote_does_not_suppress_a_crisis_exit() -> None:
    decision = MONITOR.evaluate(
        position(last_price=None),
        plan(stop_price=Decimal("95")),
        NOW,
        regime=RegimeLabel.CRISIS,
    )
    assert decision.should_exit
    assert decision.reason is ExitReason.REGIME_DETERIORATION


def test_a_skipped_price_check_is_reported_not_hidden() -> None:
    decision = MONITOR.evaluate(
        position(price_age_seconds=99_999),
        plan(stop_price=Decimal("95")),
        NOW,
    )
    assert decision.price_checks_skipped
    assert any("stale" in r for r in decision.rationale)


def test_a_future_dated_quote_is_treated_as_unusable() -> None:
    view = PositionView(
        symbol="AAA",
        quantity=Decimal("10"),
        entry_price=Decimal("100"),
        entry_time=NOW - dt.timedelta(days=2),
        last_price=Decimal("90"),
        last_price_time=NOW + dt.timedelta(hours=1),
    )
    decision = MONITOR.evaluate(view, plan(stop_price=Decimal("95")), NOW)
    assert not decision.should_exit
    assert decision.price_checks_skipped


# -- an unprotected position is escalated, not liquidated -------------------


def test_a_position_with_no_plan_is_escalated_rather_than_closed() -> None:
    """Closing it automatically would mean a bug in plan loading liquidates the
    book."""
    decision = MONITOR.evaluate(position(), None, NOW)
    assert not decision.should_exit
    assert decision.urgency is Urgency.ESCALATE
    assert any("unprotected" in r for r in decision.rationale)


# -- price exits -------------------------------------------------------------


def test_a_breached_stop_exits_immediately() -> None:
    decision = MONITOR.evaluate(
        position(last_price="94"), plan(stop_price=Decimal("95")), NOW
    )
    assert decision.should_exit
    assert decision.reason is ExitReason.STOP_LOSS
    assert decision.urgency is Urgency.IMMEDIATE


def test_a_gap_through_the_stop_is_reported_as_a_gap() -> None:
    """Stops are regular-hours only here, so a position that opened below its
    stop was never protected at that price. Reporting it as an ordinary stop
    hit would overstate how well the risk model works."""
    decision = MONITOR.evaluate(
        position(last_price="80", session_open="82"),
        plan(stop_price=Decimal("95")),
        NOW,
    )
    assert decision.should_exit
    assert decision.gapped_through_stop
    assert any("never protected" in r for r in decision.rationale)


def test_an_intraday_stop_hit_is_not_reported_as_a_gap() -> None:
    decision = MONITOR.evaluate(
        position(last_price="94", session_open="101"),
        plan(stop_price=Decimal("95")),
        NOW,
    )
    assert decision.should_exit
    assert not decision.gapped_through_stop


def test_a_reached_target_exits_but_only_routinely() -> None:
    """A matured profit target can wait for a decent fill. Forcing it into a
    market order pays the spread to solve a problem that is not urgent."""
    decision = MONITOR.evaluate(
        position(last_price="130"), plan(target_price=Decimal("125")), NOW
    )
    assert decision.should_exit
    assert decision.reason is ExitReason.TAKE_PROFIT
    assert decision.urgency is Urgency.ROUTINE


def test_a_short_position_stops_out_on_a_rise() -> None:
    decision = MONITOR.evaluate(
        position(last_price="106", is_long=False),
        plan(stop_price=Decimal("105"), is_long=False),
        NOW,
    )
    assert decision.should_exit
    assert decision.reason is ExitReason.STOP_LOSS


def test_the_stop_wins_over_the_regime_when_both_fire() -> None:
    """Checks run in order of severity, so a position breaching its stop during
    a crisis reads as a stop rather than as a regime event."""
    decision = MONITOR.evaluate(
        position(last_price="90"),
        plan(stop_price=Decimal("95")),
        NOW,
        regime=RegimeLabel.CRISIS,
    )
    assert decision.reason is ExitReason.STOP_LOSS


# -- the time stop -----------------------------------------------------------


def test_a_position_past_the_swing_horizon_is_closed() -> None:
    """A position held 60 days is not the trade that was entered: the catalyst
    has resolved and continuing to hold is a decision nobody made."""
    decision = MONITOR.evaluate(position(held_days=60), plan(), NOW)
    assert decision.should_exit
    assert decision.reason is ExitReason.TIME_STOP


def test_a_position_inside_the_horizon_is_held() -> None:
    decision = MONITOR.evaluate(position(held_days=5), plan(), NOW)
    assert not decision.should_exit


def test_an_explicit_time_stop_is_honoured_before_the_horizon() -> None:
    decision = MONITOR.evaluate(
        position(held_days=2),
        plan(time_stop=NOW - dt.timedelta(hours=1)),
        NOW,
    )
    assert decision.should_exit
    assert decision.reason is ExitReason.TIME_STOP


def test_the_horizon_is_configurable() -> None:
    monitor = PositionMonitor(MonitorConfig(max_holding_days=5))
    assert monitor.evaluate(position(held_days=6), plan(), NOW).should_exit
    assert not monitor.evaluate(position(held_days=2), plan(), NOW).should_exit


# -- other exits -------------------------------------------------------------


def test_an_invalidated_thesis_exits() -> None:
    decision = MONITOR.evaluate(
        position(), plan(), NOW, thesis_invalidated="guidance withdrawn"
    )
    assert decision.should_exit
    assert decision.reason is ExitReason.THESIS_INVALIDATED
    assert "guidance withdrawn" in decision.rationale


def test_a_non_crisis_regime_does_not_force_an_exit() -> None:
    decision = MONITOR.evaluate(position(), plan(), NOW, regime=RegimeLabel.RISK_OFF)
    assert not decision.should_exit


# -- the whole book ----------------------------------------------------------


def test_a_book_is_ordered_most_urgent_first() -> None:
    positions = [
        PositionView(
            symbol="HOLD", quantity=Decimal("1"), entry_price=Decimal("100"),
            entry_time=NOW - dt.timedelta(days=2), last_price=Decimal("101"),
            last_price_time=NOW,
        ),
        PositionView(
            symbol="STOPPED", quantity=Decimal("1"), entry_price=Decimal("100"),
            entry_time=NOW - dt.timedelta(days=2), last_price=Decimal("80"),
            last_price_time=NOW,
        ),
        PositionView(
            symbol="NAKED", quantity=Decimal("1"), entry_price=Decimal("100"),
            entry_time=NOW - dt.timedelta(days=2), last_price=Decimal("100"),
            last_price_time=NOW,
        ),
    ]
    plans = {
        "HOLD": plan(stop_price=Decimal("90")),
        "STOPPED": plan(stop_price=Decimal("95")),
    }
    decisions = MONITOR.evaluate_all(positions, plans, NOW)
    assert [d.symbol for d in decisions] == ["NAKED", "STOPPED", "HOLD"]


def test_a_decision_renders_its_reasoning() -> None:
    decision = MONITOR.evaluate(
        position(last_price="94"), plan(stop_price=Decimal("95")), NOW
    )
    text = decision.render()
    assert "AAA" in text and "stop_loss" in text and "IMMEDIATE" in text


def test_holding_renders_without_claiming_an_exit() -> None:
    assert "hold AAA" in ExitDecision(symbol="AAA", should_exit=False).render()
