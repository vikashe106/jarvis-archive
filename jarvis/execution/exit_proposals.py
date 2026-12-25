"""Turning an exit decision into a gated proposal.

`PositionMonitor` decides that a position should be closed. `DecisionEngine`
knows how to walk an exit through the pipeline. Nothing joined them, so the
risk-*reducing* half of the system was the half that could not reach the gates
at all -- which is the wrong way round for the two directions to differ.

This is that join, and it is deliberately thin. It carries a decision the
monitor already made; it does not re-decide anything, and it cannot turn a hold
into an exit.

**An exit proposal is not the mirror image of an entry.** An entry has to
justify itself against holding cash: it needs an expected edge, a stop, a size
and a reason to prefer it to every other candidate. An exit needs a position and
a price. That asymmetry is the whole design of `evaluate_exit`, which clears
with a broken reviewer, a tripped breaker, a paused strategy and a stale quote,
because every one of those is a reason to be *more* willing to close a position
rather than less. A safety mechanism that traps a holding has created risk
instead of removing it.

**Urgency becomes order type, and nothing else.** An IMMEDIATE decision is a
breached stop -- a loss growing in real time -- and takes whatever fill is
available. A ROUTINE decision is a matured target or a time stop, which can wait
for a decent price; forcing it to market pays the spread to solve a problem that
is not urgent. Neither changes whether the exit happens.

**An escalation is not an exit.** A position with no plan on record comes back
ESCALATE, and this refuses to convert it. Closing a holding because the system
has no record of why it was opened would let a fault in plan loading liquidate a
book, and the monitor's own docstring says so.
"""

from __future__ import annotations

import datetime as dt

from jarvis.core.clock import utc_now
from jarvis.core.enums import OrderType, SignalDirection
from jarvis.core.signals import ExitPlan, TradeProposal, TradeSignal
from jarvis.execution.monitor import ExitDecision, PositionView, Urgency

__all__ = ["exit_order_type", "proposal_from_decision"]


def exit_order_type(urgency: Urgency) -> OrderType:
    """How hard to chase the exit.

    A breached stop is a live loss and takes the available price. A matured
    target can wait, and paying the spread to hurry it costs more than the delay
    does. This is the only thing urgency changes -- it never decides *whether*
    to exit.
    """
    return OrderType.MARKET if urgency is Urgency.IMMEDIATE else OrderType.LIMIT


def proposal_from_decision(
    decision: ExitDecision,
    position: PositionView,
    *,
    strategy_id: str,
    strategy_version: str = "0.1.0",
    plan: ExitPlan | None = None,
    now: dt.datetime | None = None,
) -> TradeProposal | None:
    """A gated-ready exit proposal, or None when there is nothing to propose.

    Returns None for a decision to hold and for an ESCALATE, which are different
    things and both correctly produce no order. An escalation means the position
    is unprotected and a human needs to see it; converting it to an exit would
    mean a fault in plan loading liquidates the book.
    """
    if not decision.should_exit:
        return None
    if decision.urgency is Urgency.ESCALATE:
        return None

    moment = now or utc_now()
    signal = TradeSignal(
        strategy_id=strategy_id,
        strategy_version=strategy_version,
        symbol=position.symbol,
        direction=SignalDirection.EXIT,
        signal_time=moment,
        reference_price=position.last_price,
        # An exit states no expected edge and no downside. Both are entry
        # concepts: the question "is this better than cash" is what an exit is
        # answering, not what it has to justify.
        expected_edge_bps=None,
        expected_downside_bps=None,
        exit_plan=plan,
        rationale=(
            f"{decision.reason.value if decision.reason else 'exit'}: "
            + "; ".join(decision.rationale)[:240]
        ),
    )
    return TradeProposal(
        signal=signal,
        exit_plan=plan,
        shadow=True,
        notes={
            "urgency": decision.urgency.value,
            "order_type": exit_order_type(decision.urgency).value,
            "gapped_through_stop": decision.gapped_through_stop,
            "price_checks_skipped": decision.price_checks_skipped,
        },
    )
