"""The exit path, end to end.

Exits are the risk-*reducing* direction, and until now they were the half of the
system that could not reach the gates at all. These check the asymmetry that
makes that safe: an exit clears with a broken reviewer, a tripped breaker and a
stale quote, and an escalation still never becomes an order.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from jarvis.core.enums import (
    DataType,
    MarketSession,
    OrderType,
    Provider,
    SignalDirection,
)
from jarvis.core.market import Quote
from jarvis.core.pipeline import PipelineStage
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.provenance import Provenance
from jarvis.core.signals import ExitPlan, ExitReason
from jarvis.execution.engine import DecisionEngine
from jarvis.execution.exit_proposals import exit_order_type, proposal_from_decision
from jarvis.execution.monitor import ExitDecision, PositionView, Urgency
from jarvis.risk.manager import RiskManager
from jarvis.risk.policy import RiskPolicy

NOW = dt.datetime(2026, 9, 5, 14, 30, tzinfo=dt.UTC)


def provenance(data_type: DataType, symbol: str | None = None, at=NOW) -> Provenance:
    return Provenance(
        provider=Provider.ROBINHOOD,
        data_type=data_type,
        symbol=symbol,
        event_time=at,
        retrieval_time=at,
        market_session=MarketSession.REGULAR,
    )


def position(symbol: str = "AAA", quantity: str = "10") -> PositionView:
    return PositionView(
        symbol=symbol,
        quantity=Decimal(quantity),
        entry_price=Decimal("100"),
        entry_time=NOW - dt.timedelta(days=4),
        last_price=Decimal("94"),
        last_price_time=NOW,
    )


def decision(
    *,
    should_exit: bool = True,
    urgency: Urgency = Urgency.IMMEDIATE,
    reason: ExitReason | None = ExitReason.STOP_LOSS,
    gapped: bool = False,
) -> ExitDecision:
    return ExitDecision(
        symbol="AAA",
        should_exit=should_exit,
        reason=reason,
        urgency=urgency,
        rationale=("price 94 through stop 95",),
        gapped_through_stop=gapped,
    )


def portfolio(symbol: str = "AAA", quantity: str = "10") -> PortfolioState:
    return PortfolioState(
        provenance=provenance(DataType.PORTFOLIO),
        account_number="000000002",
        total_value=Decimal("10000"),
        equity_value=Decimal("940"),
        cash=Decimal("9060"),
        buying_power=Decimal("9060"),
        reconciled=True,
        positions=(
            Position(
                provenance=provenance(DataType.POSITION, symbol),
                symbol=symbol,
                quantity=Decimal(quantity),
                average_buy_price=Decimal("100"),
                shares_available_for_sells=Decimal(quantity),
            ),
        ),
    )


def quote(symbol: str = "AAA", at=NOW) -> Quote:
    return Quote(
        provenance=provenance(DataType.QUOTE, symbol, at),
        symbol=symbol,
        bid=Decimal("93.98"),
        ask=Decimal("94.02"),
        last_trade_price=Decimal("94.00"),
        last_trade_time=at,
        previous_close=Decimal("100"),
    )


def engine() -> DecisionEngine:
    return DecisionEngine(RiskManager(RiskPolicy.load()))


# -- a decision becomes a proposal ------------------------------------------


def test_an_exit_decision_becomes_an_exit_proposal() -> None:
    proposal = proposal_from_decision(decision(), position(), strategy_id="s")
    assert proposal is not None
    assert proposal.signal.direction is SignalDirection.EXIT
    assert proposal.symbol == "AAA"
    assert proposal.shadow


def test_a_hold_produces_nothing() -> None:
    assert proposal_from_decision(
        decision(should_exit=False, urgency=Urgency.NONE, reason=None),
        position(),
        strategy_id="s",
    ) is None


def test_an_escalation_never_becomes_an_order() -> None:
    """A position with no plan on record is unprotected and a human needs to
    see it. Closing it because the system has no record of why it was opened
    would let a fault in plan loading liquidate a book."""
    assert proposal_from_decision(
        decision(urgency=Urgency.ESCALATE, reason=None),
        position(),
        strategy_id="s",
    ) is None


def test_an_exit_states_no_expected_edge() -> None:
    """Both are entry concepts. 'Is this better than cash' is the question an
    exit answers, not one it has to justify."""
    proposal = proposal_from_decision(decision(), position(), strategy_id="s")
    assert proposal.signal.expected_edge_bps is None
    assert proposal.signal.expected_downside_bps is None


def test_the_reason_and_rationale_survive_onto_the_signal() -> None:
    proposal = proposal_from_decision(decision(), position(), strategy_id="s")
    assert "stop_loss" in proposal.signal.rationale
    assert "through stop" in proposal.signal.rationale


def test_a_gap_is_carried_through_to_the_proposal() -> None:
    proposal = proposal_from_decision(
        decision(gapped=True), position(), strategy_id="s"
    )
    assert proposal.notes["gapped_through_stop"] is True


# -- urgency sets the order type and nothing else ---------------------------


def test_an_immediate_exit_takes_the_available_price() -> None:
    assert exit_order_type(Urgency.IMMEDIATE) is OrderType.MARKET


def test_a_routine_exit_can_wait_for_a_decent_fill() -> None:
    """Forcing a matured target to market pays the spread to solve a problem
    that is not urgent."""
    assert exit_order_type(Urgency.ROUTINE) is OrderType.LIMIT


def test_urgency_never_decides_whether_to_exit() -> None:
    for urgency in (Urgency.IMMEDIATE, Urgency.ROUTINE):
        proposal = proposal_from_decision(
            decision(urgency=urgency), position(), strategy_id="s"
        )
        assert proposal is not None
        assert proposal.notes["urgency"] == urgency.value


# -- the proposal walks the exit gates --------------------------------------


def test_an_exit_proposal_reaches_the_end_of_the_exit_path() -> None:
    """The first time the exit half of the pipeline has been run end to end."""
    proposal = proposal_from_decision(decision(), position(), strategy_id="s")
    outcome = engine().evaluate_exit(proposal, portfolio(), quote(), now=NOW)
    stages = {r.stage for r in outcome.ledger.results}
    assert PipelineStage.STRATEGY_SIGNAL in stages
    assert PipelineStage.RISK_MANAGER in stages
    assert outcome.is_exit
    assert outcome.final_quantity == Decimal("10")


def test_a_stale_quote_does_not_block_an_exit() -> None:
    """Refusing to reduce risk because a quote is old is the wrong failure
    direction."""
    proposal = proposal_from_decision(decision(), position(), strategy_id="s")
    old = quote(at=NOW - dt.timedelta(hours=6))
    outcome = engine().evaluate_exit(proposal, portfolio(), old, now=NOW)
    freshness = [
        r for r in outcome.ledger.results if r.stage is PipelineStage.DATA_FRESHNESS
    ]
    assert freshness and freshness[0].passed
    assert "does not block an exit" in freshness[0].reason


def test_a_tripped_breaker_does_not_block_an_exit() -> None:
    """A safety mechanism that traps a position has created risk rather than
    removing it."""
    from jarvis.risk.breakers import RiskState

    state = RiskState()
    state.halt("test halt", by="operator")
    blocked = DecisionEngine(RiskManager(RiskPolicy.load(), state))

    proposal = proposal_from_decision(decision(), position(), strategy_id="s")
    outcome = blocked.evaluate_exit(proposal, portfolio(), quote(), now=NOW)
    assert outcome.final_quantity == Decimal("10")
    assert not any("breaker" in b.lower() for b in outcome.blockers)


def test_exiting_a_position_that_is_not_held_is_refused() -> None:
    """The one thing that would make the exit itself wrong."""
    proposal = proposal_from_decision(
        decision(), position("ZZZ"), strategy_id="s"
    )
    outcome = engine().evaluate_exit(proposal, portfolio("AAA"), quote("ZZZ"), now=NOW)
    signal_stage = [
        r for r in outcome.ledger.results if r.stage is PipelineStage.STRATEGY_SIGNAL
    ]
    assert signal_stage and not signal_stage[0].passed
    assert "no position" in signal_stage[0].reason


def test_an_exit_sizes_off_sellable_quantity_not_total() -> None:
    """Sizing an exit off `quantity` instead of what is actually sellable
    produces a rejected order."""
    held = PortfolioState(
        provenance=provenance(DataType.PORTFOLIO),
        account_number="000000002",
        total_value=Decimal("10000"),
        equity_value=Decimal("940"),
        cash=Decimal("9060"),
        buying_power=Decimal("9060"),
        reconciled=True,
        positions=(
            Position(
                provenance=provenance(DataType.POSITION, "AAA"),
                symbol="AAA",
                quantity=Decimal("10"),
                average_buy_price=Decimal("100"),
                shares_available_for_sells=Decimal("4"),
                shares_held_for_sells=Decimal("6"),
            ),
        ),
    )
    proposal = proposal_from_decision(decision(), position(), strategy_id="s")
    outcome = engine().evaluate_exit(proposal, held, quote(), now=NOW)
    assert outcome.final_quantity == Decimal("4")


def test_the_exit_path_still_cannot_submit() -> None:
    """DecisionEngine walks gates. It has no broker and no way to acquire one,
    on the exit path as much as the entry path."""
    built = engine()
    for forbidden in ("submit", "broker", "submitter", "place_order", "client"):
        assert not hasattr(built, forbidden)


def test_an_exit_proposal_is_journalled_like_any_other_decision(tmp_path) -> None:
    from jarvis.execution.journal import ShadowJournal

    proposal = proposal_from_decision(decision(), position(), strategy_id="s")
    outcome = engine().evaluate_exit(proposal, portfolio(), quote(), now=NOW)

    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome, note="monitor exit")
    row = journal.read_all()[0]
    assert row["is_exit"] is True
    assert row["direction"] == "exit"
    assert row["symbol"] == "AAA"


def test_a_plan_is_carried_onto_the_proposal_when_one_exists() -> None:
    plan = ExitPlan(stop_price=Decimal("95"), is_long=True)
    proposal = proposal_from_decision(
        decision(), position(), strategy_id="s", plan=plan
    )
    assert proposal.exit_plan is plan
    assert proposal.signal.exit_plan is plan
