"""What the kill switch actually does when it trips.

`jarvis.cmd stop-trading` sets the halt flag and prints "New entries are
blocked". The flag is real and the risk gate honours it. The sentence is still
not quite true: `cancel_open_entry_orders: true` has been in risk_policy.yaml
since the first commit with nothing reading it, so a resting limit buy JARVIS
placed ten minutes earlier stays live and can fill after the operator has hit
the switch. The operator believes new exposure has stopped. It has not.

This module decides what to cancel. It does not cancel anything -- it returns a
plan, the way `DecisionEngine` returns a decision and `ExecutionEngine` acts on
it. Nothing here touches a broker.

Four rules, in priority order. The first two are not overridable by policy:

1. **An order JARVIS did not place is never cancelled.** The account holds real
   money and pre-existing agentic stop orders. Identity comes from
   `client_ref_id`, the idempotency key set at submission; an order whose ref is
   not in JARVIS's journal is somebody else's and is left exactly as it is.
2. **A protective order is never cancelled to reduce exposure.** Removing a stop
   during a shock is the opposite of risk management. `cancel_protective_orders`
   exists and defaults to false; if an operator sets it true the plan honours
   it, because the policy file is operator authority, but says loudly what it
   is doing.
3. **Exits are retained.** In a long-only account an entry is a buy, so a
   resting sell is either a protective stop or a working exit. Cancelling
   either would trap a position, and a safety system that traps a position has
   created risk rather than removed it.
4. **Liquidation is refused, not silently skipped.** `liquidate_positions`
   defaults to false and there is no tested liquidation path behind it. If it
   is set true the plan carries an explicit unsupported-directive warning rather
   than quietly doing nothing -- silently ignoring a policy that says "true" is
   the same defect this module exists to fix.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from jarvis.core.enums import OrderSide, OrderType
from jarvis.core.orders import BrokerOrder
from jarvis.risk.policy import KillSwitchPolicy

PROTECTIVE_TYPES = frozenset({OrderType.STOP_MARKET, OrderType.STOP_LIMIT})


@dataclass(frozen=True)
class CancelInstruction:
    order_id: str
    symbol: str
    reason: str


@dataclass(frozen=True)
class RetainedOrder:
    order_id: str
    symbol: str
    reason: str


@dataclass(frozen=True)
class KillSwitchPlan:
    """What should happen, for an executor to carry out and a human to read."""

    cancel: tuple[CancelInstruction, ...] = ()
    retain: tuple[RetainedOrder, ...] = ()
    unsupported: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    continue_monitoring: bool = True
    _notes: tuple[str, ...] = field(default=(), repr=False)

    @property
    def is_empty(self) -> bool:
        return not self.cancel

    def summary(self) -> str:
        lines = [
            f"cancel {len(self.cancel)} order(s), retain {len(self.retain)}",
        ]
        lines += [f"  CANCEL {c.symbol} {c.order_id}: {c.reason}" for c in self.cancel]
        lines += [f"  KEEP   {r.symbol} {r.order_id}: {r.reason}" for r in self.retain]
        lines += [f"  WARN   {w}" for w in self.warnings]
        lines += [f"  UNSUPPORTED {u}" for u in self.unsupported]
        return "\n".join(lines)


def is_protective(order: BrokerOrder) -> bool:
    """A resting stop that protects an existing long position.

    Type is what makes an order protective, not side alone: a stop-market sell
    is protection, while a plain limit sell is a working exit. Both are
    retained, but for different reasons, and the audit trail should say which.
    """
    return order.order_type in PROTECTIVE_TYPES and order.side is OrderSide.SELL


def is_entry(order: BrokerOrder) -> bool:
    """A resting order that would open or increase exposure.

    Long-only, so this is exactly the buys. Short selling is unavailable to
    agentic accounts, and if that ever changes this function is where the
    assumption is written down.
    """
    return order.side is OrderSide.BUY


def plan_kill_switch(
    policy: KillSwitchPolicy,
    orders: Iterable[BrokerOrder],
    *,
    known_refs: Sequence[str] | set[str] | None = None,
) -> KillSwitchPlan:
    """Decide what to cancel when trading is halted.

    `known_refs` is the set of `client_ref_id` values JARVIS has recorded
    placing. Passing None means JARVIS has no record of placing anything, and
    the plan then cancels nothing -- deliberately. An empty journal is not
    evidence that every open order is fair game; it is evidence that the system
    does not know what it placed, and the safe reading of that is to touch
    nothing and say so.
    """
    refs = set(known_refs) if known_refs is not None else None

    cancel: list[CancelInstruction] = []
    retain: list[RetainedOrder] = []
    warnings: list[str] = []
    unsupported: list[str] = []

    if refs is None:
        warnings.append(
            "no record of orders JARVIS placed; cancelling nothing rather than "
            "acting on orders whose origin is unknown"
        )

    for order in orders:
        if order.state.is_terminal:
            continue

        ours = refs is not None and order.client_ref_id in refs and bool(order.client_ref_id)

        if not ours:
            retain.append(
                RetainedOrder(
                    order.order_id,
                    order.symbol,
                    "not placed by JARVIS; never clobber an order this system "
                    "did not create",
                )
            )
            continue

        if is_protective(order):
            if policy.cancel_protective_orders:
                cancel.append(
                    CancelInstruction(
                        order.order_id,
                        order.symbol,
                        "protective stop, cancelled because "
                        "cancel_protective_orders is set",
                    )
                )
                warnings.append(
                    f"{order.symbol}: cancelling a protective stop on a kill "
                    "switch removes downside protection during exactly the "
                    "event that tripped it"
                )
            else:
                retain.append(
                    RetainedOrder(
                        order.order_id,
                        order.symbol,
                        "protective stop; removing protection during a shock is "
                        "the opposite of risk management",
                    )
                )
            continue

        if not is_entry(order):
            retain.append(
                RetainedOrder(
                    order.order_id,
                    order.symbol,
                    "working exit; cancelling it would trap the position",
                )
            )
            continue

        if policy.cancel_open_entry_orders:
            cancel.append(
                CancelInstruction(
                    order.order_id,
                    order.symbol,
                    "resting entry order; trading is halted, so it must not be "
                    "allowed to open new exposure after the switch",
                )
            )
        else:
            retain.append(
                RetainedOrder(
                    order.order_id,
                    order.symbol,
                    "resting entry, retained because cancel_open_entry_orders "
                    "is disabled",
                )
            )

    if policy.liquidate_positions:
        unsupported.append(
            "liquidate_positions is set, but there is no tested liquidation "
            "path and this module will not improvise one. Positions are "
            "untouched. Liquidating a book into a shock is a strategy, not a "
            "safety measure, and it needs its own policy and its own tests."
        )

    if not policy.continue_monitoring:
        warnings.append(
            "continue_monitoring is disabled; positions will be held unwatched "
            "after the halt, including through their stops"
        )

    return KillSwitchPlan(
        cancel=tuple(cancel),
        retain=tuple(retain),
        unsupported=tuple(unsupported),
        warnings=tuple(warnings),
        continue_monitoring=policy.continue_monitoring,
    )
