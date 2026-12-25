"""The decision pipeline and the submission gate.

These are safety invariants. Every test here asserts something the system must
never do, and the most important ones assert that *no order was placed* -- which
is why the submitter is a spy rather than a mock that returns a plausible fill.
A test that only checks a return value cannot tell refusing from succeeding
quietly.
"""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

import pytest

from jarvis.config import Settings
from jarvis.core.enums import (
    DataType,
    OrderSide,
    OrderType,
    SignalDirection,
    StrategyState,
    TradingMode,
)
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
from jarvis.providers.broker.adapter import RobinhoodBroker
from jarvis.risk.breakers import RiskState
from jarvis.risk.manager import RiskManager
from tests.conftest import make_provenance


class SubmitterSpy(RobinhoodBroker):
    """Records every call. The point is proving it was never called."""

    def __init__(self, response=None) -> None:
        self.client = self
        self.response = response
        self.calls: list[OrderIntent] = []

    account_number = "fixture"

    def get_accounts(self):
        return {"accounts": [{"account_number": self.account_number, "agentic_allowed": True}]}

    async def __call__(self, intent: OrderIntent) -> dict:
        self.calls.append(intent)
        if self.response is not None:
            return await self.response(intent)
        return {"client_order_id": intent.client_ref_id, "account_number": self.account_number,
                "accepted": True, "order_id": "fixture"}

    @property
    def never_called(self) -> bool:
        return not self.calls


@pytest.fixture
def risk_manager(policy) -> RiskManager:
    return RiskManager(policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("5000"))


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
def proposal(entry_signal, now) -> TradeProposal:
    return TradeProposal(signal=entry_signal, shadow=False, intent=intent_for(Decimal("1"), now))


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


@pytest.fixture
def live_engine(tmp_path, portfolio, monkeypatch, now):
    monkeypatch.setattr("jarvis.execution.engine.utc_now", lambda: now)
    live = tmp_path / "live"
    live.mkdir()
    path = live / "risk_state.json"
    monkeypatch.setattr("jarvis.risk.breakers.DEFAULT_STATE_PATH", path)
    RiskState().save(path)
    jobs = {name: {"last_success": now.isoformat(), "monitor_clear": True}
            for name in ("loss_limits", "position_monitor", "reconcile")}
    (live / "scheduler_state.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    from jarvis.risk.loss_limits import MONITORED_ACCOUNT, EquityMarks

    (tmp_path / "real").mkdir()
    (tmp_path / "real/flows.jsonl").write_text("", encoding="utf-8")
    marks = EquityMarks(live / "equity_marks.json", account=MONITORED_ACCOUNT)
    marks.observe(Decimal("5000"), now)
    marks.basis_at = now
    assert marks.save()
    monkeypatch.setattr(SubmitterSpy, "account_number", portfolio.account_number)
    settings = Settings.model_construct(
        autonomous_trading_enabled=True, live_capital_limit_usd=Decimal("5000"),
        robinhood_account_number=portfolio.account_number,
    )
    return ExecutionEngine(ExecutionMode.LIVE, settings=settings,
                           entry_store=tmp_path / "entries.sqlite3")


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
    exit_signal = entry_signal.model_copy(update={
        "symbol": "HELD", "direction": SignalDirection.EXIT,
    })
    fresh_quote = fresh_quote.model_copy(update={"symbol": "HELD"})
    outcome = engine.evaluate_exit(
        TradeProposal(signal=exit_signal), portfolio, fresh_quote
    )
    assert outcome.blockers == []
    assert outcome.cleared_for_submission


def test_an_exit_survives_a_tripped_breaker(
    engine, entry_signal, portfolio, fresh_quote
) -> None:
    """A halt must stop new risk, never trap existing risk."""
    from jarvis.core.enums import CircuitBreakerReason

    engine.risk_manager.state.trip(CircuitBreakerReason.DRAWDOWN_LIMIT)
    assert engine.risk_manager.state.new_risk_blocked()
    exit_signal = entry_signal.model_copy(update={
        "symbol": "HELD", "direction": SignalDirection.EXIT,
    })
    fresh_quote = fresh_quote.model_copy(update={"symbol": "HELD"})
    outcome = engine.evaluate_exit(
        TradeProposal(signal=exit_signal), portfolio, fresh_quote
    )
    assert outcome.cleared_for_submission


def test_an_exit_survives_a_stale_quote(
    engine, entry_signal, portfolio, fresh_quote, now
) -> None:
    """Refusing to reduce risk over a few stale seconds is the wrong direction."""
    exit_signal = entry_signal.model_copy(update={
        "symbol": "HELD", "direction": SignalDirection.EXIT,
    })
    fresh_quote = fresh_quote.model_copy(update={"symbol": "HELD"})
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
    live_engine, engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """The gates must be passable, or they are not gates but a wall."""
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    spy = SubmitterSpy()
    execution = live_engine
    result = run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), spy))

    assert result["client_order_id"] == outcome.client_ref_id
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
    live_engine, engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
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
        return await SubmitterSpy()(intent)

    execution = live_engine
    run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), SubmitterSpy(submitter_that_checks)))
    assert recorded == [True]


def test_a_failed_submit_raises_outcome_unknown_not_a_retryable_error(
    live_engine, engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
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

    execution = live_engine
    with pytest.raises(SubmissionOutcomeUnknown, match="Reconcile before any retry"):
        run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), SubmitterSpy(times_out)))

    assert outcome.submission_state == "UNKNOWN"
    assert outcome.needs_reconciliation


def test_an_ambiguous_outcome_leaves_a_durable_record(
    live_engine, engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    """The whole point: after a crash there must be evidence an order was sent."""
    from jarvis.execution.engine import SubmissionOutcomeUnknown

    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )

    async def dies(intent):
        raise ConnectionResetError("connection dropped mid-flight")

    execution = live_engine
    with pytest.raises(SubmissionOutcomeUnknown):
        run_sync(execution.submit(outcome, intent_for(Decimal("1"), now), SubmitterSpy(dies)))

    verdict = outcome.ledger.verdict(PipelineStage.ORDER_SUBMISSION)
    assert verdict is not None
    assert "intent sent" in verdict.reason


def test_a_confirmed_submission_is_marked_confirmed(
    live_engine, engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
) -> None:
    outcome = run_entry(
        engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state,
        now=now,
    )
    spy = SubmitterSpy()
    execution = live_engine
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


@pytest.fixture
def approved_entry(engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now):
    outcome = run_entry(engine, proposal, strategy, portfolio, regime, fresh_quote,
                        clear_state, now=now)
    assert outcome.cleared_for_submission
    return outcome


@pytest.mark.parametrize("change", [
    {"symbol": "OTHER"}, {"side": OrderSide.SELL}, {"strategy_id": "other"},
    {"strategy_version": "other"}, {"strategy_id": None}, {"signal_id": "other"},
    {"client_ref_id": "other"}, {"limit_price": Decimal("100.06")},
    {"quantity": None, "dollar_amount": Decimal("5")},
])
def test_intent_must_match_approval(approved_entry, live_engine, change):
    spy = SubmitterSpy()
    intent = approved_entry.proposal.intent.model_copy(update=change)
    with pytest.raises(SubmissionRefused):
        run_sync(live_engine.submit(approved_entry, intent, spy))
    assert spy.never_called


@pytest.mark.parametrize("mutation", ["size", "path", "review", "signal", "account", "mode",
                                     "store", "journal", "capital", "proposal"])
def test_changes_after_approval_cannot_authorise_an_order(approved_entry, live_engine, mutation):
    outcome = approved_entry
    spy = SubmitterSpy()
    intent = outcome.proposal.intent
    if mutation == "size":
        outcome.final_quantity = Decimal("105")
        intent = intent.model_copy(update={"quantity": outcome.final_quantity})
    elif mutation == "path":
        outcome.is_exit = True
    elif mutation == "review":
        outcome.review.disposition = Disposition.BLOCK
    elif mutation == "signal":
        outcome.proposal.signal = outcome.proposal.signal.model_copy(update={"symbol": "OTHER"})
        intent = intent.model_copy(update={"symbol": "OTHER"})
    elif mutation == "account":
        spy.account_number = "other"
    elif mutation == "mode":
        live_engine.settings = None
    elif mutation == "store":
        live_engine.entries = None
    elif mutation == "journal":
        live_engine.journal = broken_journal
    elif mutation == "capital":
        live_engine.settings = live_engine.settings.model_copy(
            update={"live_capital_limit_usd": Decimal("1")})
    else:
        outcome.proposal.proposal_id = "different"
    with pytest.raises(SubmissionRefused):
        run_sync(live_engine.submit(outcome, intent, spy))
    assert spy.never_called


def broken_journal(*_):
    raise OSError("disk full")


def test_exit_survives_failed_journal_and_cannot_buy(
    engine, entry_signal, portfolio, fresh_quote, live_engine, now,
):
    signal = entry_signal.model_copy(update={"symbol": "HELD", "direction": SignalDirection.EXIT})
    outcome = engine.evaluate_exit(TradeProposal(signal=signal), portfolio,
                                    fresh_quote.model_copy(update={"symbol": "HELD"}),
                                    now=now + dt.timedelta(hours=6))
    live_engine.entries = None
    live_engine.journal = broken_journal
    spy = SubmitterSpy()
    buy = intent_for(Decimal("1"), now).model_copy(update={"symbol": "HELD"})
    with pytest.raises(SubmissionRefused):
        run_sync(live_engine.submit(outcome, buy, spy))
    assert spy.never_called
    run_sync(live_engine.submit(outcome, buy.model_copy(update={"side": OrderSide.SELL}), spy))
    assert len(spy.calls) == 1 and outcome.journal_failed


def test_restart_blocks_new_risk_until_matching_terminal_order(
    live_engine, approved_entry, portfolio, now,
):
    from jarvis.core.enums import OrderState
    from jarvis.core.orders import BrokerOrder
    from jarvis.execution.engine import SubmissionOutcomeUnknown
    from jarvis.execution.entry_store import EntryStore

    account = portfolio.account_number
    path = live_engine.entries.path

    async def timeout(intent):
        assert EntryStore(path).pending(account)[0][0] == intent.client_ref_id
        raise TimeoutError

    with pytest.raises(SubmissionOutcomeUnknown):
        run_sync(live_engine.submit(approved_entry, approved_entry.proposal.intent, SubmitterSpy(timeout)))
    store = EntryStore(path)
    ref, intent = store.pending(account)[0]
    other = intent.model_copy(update={"client_ref_id": "other", "signal_id": "other"})
    order = BrokerOrder(
        provenance=make_provenance(DataType.ORDER, now), order_id="fixture",
        client_ref_id=ref, symbol=intent.symbol, side=intent.side, quantity=intent.quantity,
        order_type=intent.order_type, limit_price=intent.limit_price, state=OrderState.FILLED,
    )
    store.reconcile(account, order.model_copy(update={"symbol": "OTHER"}))
    store.reconcile(account, order.model_copy(update={"state": OrderState.NEW}))
    with pytest.raises(ValueError, match="unresolved"):
        store.reserve(account, other, "other")
    store.reconcile(account, order)
    store.reconcile(account, order)
    assert not store.pending(account)
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        store.reserve(account, intent, ref)
    store.reserve(account, other, "other")


@pytest.mark.parametrize("source", ["expiry", "operator", "manager", "persisted", "delayed"])
def test_new_risk_checked_at_dispatch(
    source, live_engine, approved_entry, clear_state, risk_manager, now, monkeypatch, portfolio,
):
    spy = SubmitterSpy()
    if source == "expiry":
        monkeypatch.setattr("jarvis.execution.engine.utc_now",
                            lambda: now + dt.timedelta(seconds=16))
    elif source == "operator":
        clear_state.halt("late halt")
    elif source == "manager":
        risk_manager.state.halt("late halt")
    elif source == "persisted":
        halted = RiskState()
        halted.halt("operator on another process")
        monkeypatch.setattr(RiskState, "load_default", staticmethod(lambda: halted))
    else:
        reserve = live_engine.entries.reserve

        def delayed(*args):
            reserve(*args)
            clear_state.halt("during durable reservation")

        monkeypatch.setattr(live_engine.entries, "reserve", delayed)
    with pytest.raises(SubmissionRefused, match=r"expired|breaker"):
        run_sync(live_engine.submit(approved_entry, approved_entry.proposal.intent, spy))
    assert spy.never_called
    assert not live_engine.entries.pending(portfolio.account_number)


def test_account_attribute_alone_cannot_identify_a_broker(live_engine, approved_entry, portfolio):
    called = []

    async def sender(intent):
        called.append(intent)

    sender.account_number = portfolio.account_number
    with pytest.raises(SubmissionRefused, match="unverified"):
        run_sync(live_engine.submit(approved_entry, approved_entry.proposal.intent, sender))
    assert called == []


@pytest.mark.parametrize("change", [{"accepted": False}, {"account_number": "other"},
                                    {"order_id": None}, {"error": "rejected"}])
def test_live_order_needs_broker_ack(change, live_engine, approved_entry, portfolio):
    from jarvis.execution.engine import SubmissionOutcomeUnknown

    async def uncertain(intent):
        return {**await SubmitterSpy()(intent), **change}

    with pytest.raises(SubmissionOutcomeUnknown):
        run_sync(live_engine.submit(approved_entry, approved_entry.proposal.intent,
                                    SubmitterSpy(uncertain)))
    assert live_engine.entries.pending(portfolio.account_number)


@pytest.mark.parametrize("role", [False, "true", None])
def test_unverified_role_blocks_new_risk(live_engine, approved_entry, role):
    spy = SubmitterSpy()
    spy.get_accounts = lambda: {
        "accounts": [{"account_number": spy.account_number, "agentic_allowed": role}]
    }
    with pytest.raises(SubmissionRefused, match="verification"):
        run_sync(live_engine.submit(approved_entry, approved_entry.proposal.intent, spy))
    assert spy.never_called


def test_approval_does_not_restart_quote_age(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now,
    live_engine, monkeypatch,
):
    stamp = now - dt.timedelta(seconds=14)
    quote = fresh_quote.model_copy(update={
        "provenance": make_provenance(DataType.QUOTE, stamp, symbol="TEST"),
    })
    outcome = run_entry(engine, proposal, strategy, portfolio, regime, quote, clear_state, now=now)
    assert outcome.cleared_for_submission
    monkeypatch.setattr("jarvis.execution.engine.utc_now", lambda: now + dt.timedelta(seconds=2))
    spy = SubmitterSpy()
    with pytest.raises(SubmissionRefused, match="expired"):
        run_sync(live_engine.submit(outcome, proposal.intent, spy))
    assert spy.never_called


def test_exit_honors_holds_and_risk_veto(
    engine, entry_signal, portfolio, fresh_quote, now, monkeypatch
) -> None:
    signal = entry_signal.model_copy(update={"symbol": "HELD", "direction": SignalDirection.EXIT})
    quote = fresh_quote.model_copy(update={"symbol": "HELD"})
    held = portfolio.position("HELD").model_copy(update={
        "quantity": Decimal(40), "shares_available_for_sells": None,
        "shares_held_for_sells": Decimal(1), "shares_held_for_grants": Decimal(5),
        "shares_held_for_options": Decimal(3), "shares_held_for_transfer": Decimal(30),
    })
    account = portfolio.model_copy(update={"positions": (held,)})
    result = engine.evaluate_exit(TradeProposal(signal=signal), account, quote, now=now)
    assert result.risk_decision.is_approved
    assert result.final_quantity == 1
    assert held.model_copy(update={"shares_available_for_sells": Decimal(40)}).sellable_quantity == 1
    veto = engine.risk_manager._reject(["synthetic veto"], ["exit_path"])
    monkeypatch.setattr(engine.risk_manager, "evaluate_exit", lambda *a, **k: veto)
    result = engine.evaluate_exit(TradeProposal(signal=signal), account, quote, now=now)
    assert result.risk_decision == veto
    assert not result.cleared_for_submission
    assert not result.final_quantity


@pytest.mark.parametrize("mark", [None, Decimal("0"), Decimal("-1")])
def test_missing_position_mark_cannot_free_capital(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now, mark
) -> None:
    held = portfolio.position("HELD").model_copy(update={"last_price": mark})
    account = portfolio.model_copy(update={"positions": (held,)})
    assert not account.deployable_capital(Decimal(5000))
    result = run_entry(engine, proposal, strategy, account, regime, fresh_quote, clear_state, now=now)
    assert not result.cleared_for_submission
    assert "missing position marks" in str(result.blockers)


@pytest.mark.parametrize("interrupt", ["before", "during"])
def test_monitoring_required_until_dispatch(
    live_engine, engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now,
    tmp_path, interrupt,
):
    state = tmp_path / "live/scheduler_state.json"
    result = run_entry(engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now=now)
    spy = SubmitterSpy()
    if interrupt == "before":
        state.write_text("{}", encoding="utf-8")
    else:
        live_engine.journal = lambda *_: state.write_text("{}", encoding="utf-8")
    with pytest.raises(SubmissionRefused, match="account monitoring"):
        run_sync(live_engine.submit(result, intent_for(Decimal("1"), now), spy))
    assert spy.never_called


def test_catalyst_evidence_reaches_review_without_weakening_live_checks(
    engine, proposal, strategy, portfolio, regime, fresh_quote, clear_state, now
):
    from jarvis.apex.catalyst_paper import CatalystPolicy, evidence_for_review, intake
    from jarvis.research.context import Event

    event = Event(proposal.signal.symbol, "filing:8-K:2.02", now.isoformat(), "Earnings",
                  "SEC EDGAR 0000000001-26-000001", "high", "positive", True,
                  "https://www.sec.gov/Archives/edgar/data/1/000000000126000001/", now.isoformat())
    row = dict(vars(event), id=event.id)
    signal = intake([row], {}, start=now, policy=CatalystPolicy(), as_of=now)[0][0]
    events = evidence_for_review(signal, [row], now)
    assert len(events) == 1 and events[0].may_increase_exposure()
    assert not evidence_for_review(signal, [dict(row, source="other")], now)
    assert not evidence_for_review(signal, [row], now - dt.timedelta(seconds=1))
    assert not evidence_for_review(dict(signal, symbol="OTHER"), [row], now)
    assert not evidence_for_review(signal, [], now)
    assert not evidence_for_review(signal, [row, row], now)
    proposal.signal = proposal.signal.model_copy(update={"catalyst_event_ids": (event.id,)})

    def check(items):
        fresh = TradeProposal(signal=proposal.signal, shadow=False, intent=intent_for(Decimal("1"), now))
        result = run_entry(engine, fresh, strategy, portfolio, regime, fresh_quote, clear_state,
                           now=now, events=items)
        assert result.review is not None
        return [f for f in result.review.critical_findings if f.category == "evidence"]

    assert check(events)  # a live-mode fixture must not accept this paper handoff
    engine.risk_manager.trading_mode = TradingMode.SHADOW
    assert not check(events)
    assert check([])
    assert check([events[0].model_copy(update={"tickers": ("OTHER",)})])
    assert check([events[0].model_copy(update={"ingested_at": now + dt.timedelta(seconds=1)})])
    row["confirmed"] = False
    unconfirmed = intake([row], {}, start=now, policy=CatalystPolicy(), as_of=now)[0][0]
    items = evidence_for_review(unconfirmed, [row], now)
    assert len(items) == 1 and check(items)
