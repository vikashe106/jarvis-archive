"""The decision pipeline and the submission gate.

These are safety invariants. Every test here asserts something the system must
never do, and the most important ones assert that *no order was placed* -- which
is why the submitter is a spy rather than a mock that returns a plausible fill.
A test that only checks a return value cannot tell refusing from succeeding
quietly.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.core.enums import DataType, OrderSide, OrderType, StrategyState
from jarvis.core.orders import OrderIntent
from jarvis.core.pipeline import PipelineStage, PipelineViolation
from jarvis.core.signals import TradeProposal
from jarvis.decision.assurance import (
    DecisionAssuranceReviewer,
    Disposition,
)
from jarvis.execution.engine import (
    DecisionEngine,
    ExecutionEngine,
    ExecutionMode,
    PipelineOutcome,
    SubmissionRefused,
)
from jarvis.risk.breakers import RiskState
from jarvis.risk.manager import RiskManager
from tests.conftest import make_provenance


class SubmitterSpy:
    """Records every call. The point is proving it was never called."""

    def __init__(self) -> None:
        self.calls: list[OrderIntent] = []

    async def __call__(self, intent: OrderIntent) -> str:
        self.calls.append(intent)
        return "order-id-1"

    @property
    def never_called(self) -> bool:
        return not self.calls


@pytest.fixture
def risk_manager(policy) -> RiskManager:
    return RiskManager(policy, live_capital_limit=Decimal("5000"))


@pytest.fixture
def engine(risk_manager, policy) -> DecisionEngine:
    return DecisionEngine(risk_manager, reviewer=DecisionAssuranceReviewer(policy))


def run_sync(coro):
    """Drive a coroutine to completion without an event loop.

    The suite hard-blocks outbound sockets, and Windows' ProactorEventLoop
    builds its self-pipe from a socket pair, so `asyncio.run` trips the guard.
    Weakening a safety invariant in order to test the execution path would be
    precisely backwards. Nothing on this path awaits real I/O -- the submitter
    is a local spy -- so stepping the coroutine directly is sufficient, and it
    asserts that fact rather than assuming it.
    """
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError(
        "the coroutine awaited something real; this path must not perform I/O"
    )


@pytest.fixture
def clear_state() -> RiskState:
    return RiskState()


@pytest.fixture
def proposal(entry_signal) -> TradeProposal:
    return TradeProposal(signal=entry_signal)


def run_entry(
    engine, proposal, strategy, portfolio, regime, quote, state, now=None, **kw
):
    """Every fixture is pinned to one instant, so the clock must be too.

    Without passing `now` the engine compares fixtures dated 2026-09-01 against
    the real clock and every test stops at the freshness gate -- which would
    look like the gate working while actually testing nothing else.
    """
    defaults = dict(
        broker_review_ok=True,
        avg_dollar_volume=Decimal("50000000"),
        validation_passed=True,
        deflated_sharpe=0.97,
        pbo=0.1,
        now=now,
    )
    defaults.update(kw)
    return engine.evaluate_entry(
        proposal, strategy, portfolio, regime, quote, state, **defaults
    )


# -- the decision engine cannot trade ---------------------------------------


def test_the_decision_engine_has_no_way_to_submit(engine) -> None:
    """Structural, not documentary. The scheduler holds this object."""
    for name in ("submit", "place_order", "broker", "client", "submitter"):
        assert not hasattr(engine, name), f"DecisionEngine exposes {name}"


def test_the_engine_exposes_no_override_parameter(engine) -> None:
    """Rule 6: no force, override, or bypass anywhere, and none may be added."""
    import inspect

    for method in (engine.evaluate_entry, engine.evaluate_exit):
        parameters = set(inspect.signature(method).parameters)
        assert not parameters & {"force", "override", "bypass", "skip_gates"}


# -- entries: the full conjunction ------------------------------------------


def test_a_clean_entry_clears_every_gate(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """The positive case. Without it the negative tests prove nothing."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    assert outcome.blockers == [], outcome.render()
    assert outcome.cleared_for_submission
    assert outcome.final_quantity > 0


def test_a_shadow_strategy_never_clears(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """Only APPROVED_LIVE strategies may reach submission."""
    shadow = strategy.model_copy(update={"state": StrategyState.SHADOW})
    outcome = run_entry(
        engine, proposal, shadow, portfolio, regime, fresh_quote, clear_state
    )
    assert not outcome.cleared_for_submission
    assert any("APPROVED_LIVE" in b for b in outcome.blockers)


def test_a_tripped_breaker_blocks_a_new_entry(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    clear_state.halt("daily loss limit", by="operator")
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    assert not outcome.cleared_for_submission
    assert any("circuit breaker" in b for b in outcome.blockers)


def test_an_unrun_broker_review_is_a_failure_not_a_pass(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """None means it never ran, which is not the same as passing."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        broker_review_ok=None, now=now,
    )
    assert not outcome.cleared_for_submission
    assert outcome.stopped_at is PipelineStage.BROKER_REVIEW


def test_stale_data_stops_the_pipeline(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """Rule 10: stale decision-critical data is refused, never used."""
    much_later = now + dt.timedelta(hours=6)
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=much_later,
    )
    assert outcome.stopped_at is PipelineStage.DATA_FRESHNESS
    assert not outcome.cleared_for_submission


def test_an_existing_position_stops_a_duplicate_entry(
    engine, entry_signal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    held = entry_signal.model_copy(update={"symbol": "HELD"})
    outcome = run_entry(
        engine, TradeProposal(signal=held), strategy, portfolio, regime,
        fresh_quote, clear_state, now=now,
    )
    assert outcome.stopped_at is PipelineStage.POSITION_DUPLICATE


def test_an_unquotable_spread_is_refused(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """An unknown execution price is not a small problem on an entry.

    Caught by the RiskManager rather than the later spread gate: it runs first
    and already refuses an unquotable quote. The spread gate is the second line
    of defence, which is the right order -- the unconditional veto should be the
    thing that stops this, not a stage that could be reordered.
    """
    no_ask = fresh_quote.model_copy(update={"ask": None})
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, no_ask, clear_state,
        now=now,
    )
    assert not outcome.cleared_for_submission
    assert outcome.stopped_at is PipelineStage.RISK_MANAGER


def test_the_pipeline_stops_at_the_first_refusal(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """The journal must show the most fundamental cause, not a later symptom."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now + dt.timedelta(hours=6),
    )
    assert outcome.ledger.has_run(PipelineStage.DATA_FRESHNESS)
    assert not outcome.ledger.has_run(PipelineStage.RISK_MANAGER)


def test_every_stage_verdict_is_recorded(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    assert not outcome.ledger.missing_pre_submission_stages()
    assert "cleared for submission" in outcome.render()


# -- the reviewer's asymmetric authority ------------------------------------


class BrokenReviewer:
    def review(self, *args, **kwargs):
        raise RuntimeError("reviewer backend is down")


def test_a_broken_reviewer_blocks_new_entries(
    risk_manager, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """Section 36. An approval that was never produced is not an approval."""
    engine = DecisionEngine(risk_manager, reviewer=BrokenReviewer())
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    assert not outcome.cleared_for_submission
    assert outcome.review is not None
    assert outcome.review.disposition is Disposition.BLOCK


def test_a_broken_reviewer_does_not_raise(
    risk_manager, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """One broken reviewer must stop trading, not crash the scheduler."""
    engine = DecisionEngine(risk_manager, reviewer=BrokenReviewer())
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    assert isinstance(outcome, PipelineOutcome)


def test_an_absent_reviewer_blocks_rather_than_defaults_to_yes(
    risk_manager, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    engine = DecisionEngine(risk_manager, reviewer=None)
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    assert not outcome.cleared_for_submission


def test_the_reviewer_can_only_reduce_the_size(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """It may never return more than the RiskManager approved."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    approved = outcome.risk_decision.approved_quantity
    assert outcome.final_quantity <= approved


# -- exits are deliberately easier ------------------------------------------


def test_an_exit_survives_a_broken_reviewer(
    risk_manager, entry_signal, portfolio, fresh_quote
) -> None:
    """A reviewer outage that trapped a position would be a risk we created."""
    engine = DecisionEngine(risk_manager, reviewer=BrokenReviewer())
    exit_signal = entry_signal.model_copy(update={"symbol": "HELD"})
    outcome = engine.evaluate_exit(
        TradeProposal(signal=exit_signal), portfolio, fresh_quote
    )
    assert outcome.blockers == []
    assert outcome.cleared_for_submission


def test_an_exit_survives_a_tripped_breaker(
    engine, entry_signal, portfolio, fresh_quote
) -> None:
    """A halt must stop new risk, never trap existing risk."""
    exit_signal = entry_signal.model_copy(update={"symbol": "HELD"})
    outcome = engine.evaluate_exit(
        TradeProposal(signal=exit_signal), portfolio, fresh_quote
    )
    assert outcome.cleared_for_submission


def test_an_exit_survives_a_stale_quote(
    engine, entry_signal, portfolio, fresh_quote, now
) -> None:
    """Refusing to reduce risk over a few stale seconds is the wrong direction."""
    exit_signal = entry_signal.model_copy(update={"symbol": "HELD"})
    outcome = engine.evaluate_exit(
        TradeProposal(signal=exit_signal),
        portfolio,
        fresh_quote,
        now=now + dt.timedelta(hours=6),
    )
    assert outcome.cleared_for_submission


def test_an_exit_of_nothing_is_refused(
    engine, entry_signal, portfolio, fresh_quote
) -> None:
    """There is no position to sell, so the order would be wrong."""
    outcome = engine.evaluate_exit(
        TradeProposal(signal=entry_signal), portfolio, fresh_quote
    )
    assert not outcome.cleared_for_submission
    assert outcome.stopped_at is PipelineStage.STRATEGY_SIGNAL


# -- submission -------------------------------------------------------------


def intent_for(quantity: Decimal, now: dt.datetime) -> OrderIntent:
    return OrderIntent(
        provenance=make_provenance(DataType.QUOTE, now, symbol="TEST"),
        symbol="TEST",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=quantity,
        limit_price=Decimal("100.05"),
        strategy_id="test_strategy",
        strategy_version="1.0.0",
    )


def test_shadow_mode_never_places_an_order(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """Rule 1 and 2, at the last possible moment before the wire."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    assert outcome.cleared_for_submission  # it would otherwise prove nothing

    spy = SubmitterSpy()
    execution = ExecutionEngine(ExecutionMode.SHADOW)
    with pytest.raises(SubmissionRefused, match="shadow"):
        run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), spy))
    assert spy.never_called


def test_a_blocked_proposal_is_never_submitted(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    shadow = strategy.model_copy(update={"state": StrategyState.SHADOW})
    outcome = run_entry(
        engine, proposal, shadow, portfolio, regime, fresh_quote, clear_state
    )
    spy = SubmitterSpy()
    execution = ExecutionEngine(ExecutionMode.LIVE)
    with pytest.raises(SubmissionRefused, match="blocked"):
        run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), spy))
    assert spy.never_called


def test_an_incomplete_ledger_is_never_submitted(
    proposal, now
) -> None:
    """Permission is re-derived from the ledger, not read from a flag.

    A hand-built outcome with no blockers still cannot submit, because the
    gates it claims to have passed were never recorded.
    """
    from jarvis.core.pipeline import GateLedger

    ledger = GateLedger(proposal_id=proposal.proposal_id)
    outcome = PipelineOutcome(
        proposal=proposal, ledger=ledger, final_quantity=Decimal("10")
    )
    assert not outcome.blockers  # the caller asserts it is fine

    spy = SubmitterSpy()
    execution = ExecutionEngine(ExecutionMode.LIVE)
    with pytest.raises(PipelineViolation):
        run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), spy))
    assert spy.never_called


def test_an_intent_larger_than_the_approval_is_refused(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """The last place a size could be inflated between approval and the wire."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    inflated = outcome.final_quantity + Decimal("1")

    spy = SubmitterSpy()
    execution = ExecutionEngine(ExecutionMode.LIVE)
    with pytest.raises(SubmissionRefused, match="exceeds approved"):
        run_sync(execution.submit(outcome, intent_for(inflated, now), spy))
    assert spy.never_called


def test_a_zero_quantity_is_refused(proposal, now) -> None:
    from jarvis.core.pipeline import GateLedger

    ledger = GateLedger(proposal_id=proposal.proposal_id)
    for stage in ledger.missing_pre_submission_stages():
        ledger.record(stage, True, "test")

    outcome = PipelineOutcome(
        proposal=proposal, ledger=ledger, final_quantity=Decimal("0")
    )
    spy = SubmitterSpy()
    execution = ExecutionEngine(ExecutionMode.LIVE)
    with pytest.raises(SubmissionRefused, match="zero"):
        run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), spy))
    assert spy.never_called


def test_a_fully_cleared_live_proposal_does_submit(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """The gates must be passable, or they are not gates but a wall."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    spy = SubmitterSpy()
    execution = ExecutionEngine(ExecutionMode.LIVE)
    result = run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), spy))

    assert result == "order-id-1"
    assert len(spy.calls) == 1
    assert outcome.ledger.has_run(PipelineStage.ORDER_SUBMISSION)


def test_a_refusal_is_journalled(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """A trade that did not happen is a result, and results get recorded."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    entries: list[tuple[PipelineOutcome, str]] = []
    execution = ExecutionEngine(
        ExecutionMode.SHADOW, journal=lambda o, n: entries.append((o, n))
    )
    with pytest.raises(SubmissionRefused):
        run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), SubmitterSpy()))
    assert entries and "shadow" in entries[0][1]


def test_the_default_execution_mode_is_shadow() -> None:
    """The safe value is the one you get by forgetting to choose."""
    assert ExecutionEngine().mode is ExecutionMode.SHADOW


# -- ambiguous submission ---------------------------------------------------
#
# Raised in review as the highest-severity finding: submit() awaited the
# submitter and only then recorded. A timeout or crash between broker
# acceptance and the write leaves an order in the market with no local trace,
# and the next run submits again and buys the position twice.


def test_the_intent_is_recorded_before_the_order_leaves(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """The ordering that makes an ambiguous failure recoverable."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    recorded: list[bool] = []

    async def submitter_that_checks(intent):
        # By the time the broker call happens, the intent must already be
        # written. Otherwise a crash right here is invisible.
        recorded.append(outcome.ledger.has_run(PipelineStage.ORDER_SUBMISSION))
        return "ok"

    execution = ExecutionEngine(ExecutionMode.LIVE)
    run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), submitter_that_checks))
    assert recorded == [True]


def test_a_failed_submit_raises_outcome_unknown_not_a_retryable_error(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """Resending an accepted order buys the position twice.

    The exception type is the signal: this is not a failure that permits a
    retry, it is one that requires reconciliation.
    """
    from jarvis.execution.engine import SubmissionOutcomeUnknown

    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )

    async def times_out(intent):
        raise TimeoutError("broker did not respond")

    execution = ExecutionEngine(ExecutionMode.LIVE)
    with pytest.raises(SubmissionOutcomeUnknown, match="Reconcile before any retry"):
        run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), times_out))

    assert outcome.submission_state == "UNKNOWN"
    assert outcome.needs_reconciliation


def test_an_ambiguous_outcome_leaves_a_durable_record(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """The whole point: after a crash there must be evidence an order was sent."""
    from jarvis.execution.engine import SubmissionOutcomeUnknown

    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )

    async def dies(intent):
        raise ConnectionResetError("connection dropped mid-flight")

    execution = ExecutionEngine(ExecutionMode.LIVE)
    with pytest.raises(SubmissionOutcomeUnknown):
        run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), dies))

    verdict = outcome.ledger.verdict(PipelineStage.ORDER_SUBMISSION)
    assert verdict is not None
    assert "intent sent" in verdict.reason


def test_a_confirmed_submission_is_marked_confirmed(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    spy = SubmitterSpy()
    execution = ExecutionEngine(ExecutionMode.LIVE)
    run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), spy))
    assert outcome.submission_state == "CONFIRMED"
    assert not outcome.needs_reconciliation


def test_an_unsent_proposal_is_marked_not_sent(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    assert outcome.submission_state == "NOT_SENT"
    assert not outcome.needs_reconciliation


def test_the_client_ref_id_is_stable_for_a_proposal(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """A retry after an ambiguous outcome must be matchable against what the
    broker actually holds, not guessed from symbol and quantity."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    assert outcome.client_ref_id == outcome.client_ref_id
    assert proposal.proposal_id in outcome.client_ref_id
