"""What the kill switch does when it trips.

`stop-trading` printed "New entries are blocked" while
`cancel_open_entry_orders: true` was read by nothing, so a resting limit buy
placed ten minutes before the halt stayed live and could fill after it. The
flag was real; the sentence was not.

These are safety tests. If one fails, the change is wrong, not the test.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from jarvis.core.enums import (
    DataType,
    OrderSide,
    OrderState,
    OrderType,
    Provider,
)
from jarvis.core.orders import BrokerOrder
from jarvis.core.provenance import Provenance
from jarvis.risk.kill_switch import plan_kill_switch
from jarvis.risk.policy import KillSwitchPolicy, RiskPolicy

NOW = dt.datetime(2026, 9, 5, 15, 0, tzinfo=dt.UTC)
OURS = "jarvis-ref-1"


def prov(symbol: str) -> Provenance:
    return Provenance(
        provider=Provider.ROBINHOOD,
        data_type=DataType.ORDER,
        symbol=symbol,
        event_time=NOW,
    )


def order(
    order_id: str,
    symbol: str = "AAPL",
    *,
    side: OrderSide = OrderSide.BUY,
    order_type: OrderType = OrderType.LIMIT,
    state: OrderState = OrderState.CONFIRMED,
    ref: str | None = OURS,
) -> BrokerOrder:
    return BrokerOrder(
        order_id=order_id,
        symbol=symbol,
        side=side,
        order_type=order_type,
        state=state,
        quantity=Decimal("10"),
        limit_price=Decimal("100") if order_type is OrderType.LIMIT else None,
        stop_price=Decimal("90") if order_type in
        (OrderType.STOP_MARKET, OrderType.STOP_LIMIT) else None,
        client_ref_id=ref,
        provenance=prov(symbol),
    )


def policy(**kw) -> KillSwitchPolicy:
    return KillSwitchPolicy(**kw)


REFS = {OURS}


# -- the hole this closes ----------------------------------------------------


def test_a_resting_entry_order_is_cancelled() -> None:
    """The whole point. Halting entries while leaving a live buy on the book
    means the operator's kill switch did not stop new exposure."""
    plan = plan_kill_switch(policy(), [order("o1")], known_refs=REFS)
    assert [c.order_id for c in plan.cancel] == ["o1"]
    assert "new exposure after the switch" in plan.cancel[0].reason


def test_the_shipped_policy_cancels_entries() -> None:
    assert RiskPolicy.load().kill_switch.cancel_open_entry_orders is True


def test_disabling_the_flag_retains_the_entry() -> None:
    """An operator who turns it off means it, and the plan must not invent a
    floor -- but it says why the order is still there."""
    plan = plan_kill_switch(
        policy(cancel_open_entry_orders=False), [order("o1")], known_refs=REFS
    )
    assert not plan.cancel
    assert "cancel_open_entry_orders is disabled" in plan.retain[0].reason


# -- rule 1: never touch what JARVIS did not place ---------------------------


def test_an_order_jarvis_did_not_place_is_never_cancelled() -> None:
    """Real money and pre-existing agentic stops are in this account."""
    foreign = order("o2", ref="somebody-elses-ref")
    plan = plan_kill_switch(policy(), [foreign], known_refs=REFS)
    assert not plan.cancel
    assert "not placed by JARVIS" in plan.retain[0].reason


def test_an_order_with_no_ref_at_all_is_never_cancelled() -> None:
    plan = plan_kill_switch(policy(), [order("o3", ref=None)], known_refs=REFS)
    assert not plan.cancel


def test_an_absent_journal_cancels_nothing_and_says_so() -> None:
    """An empty record is not evidence that every open order is fair game. It
    is evidence the system does not know what it placed."""
    plan = plan_kill_switch(policy(), [order("o1")], known_refs=None)
    assert not plan.cancel
    assert any("origin is unknown" in w for w in plan.warnings)


def test_an_empty_journal_is_distinct_from_an_absent_one() -> None:
    """`set()` means "we placed nothing", which is a real answer. `None` means
    "we do not know", which is not."""
    plan = plan_kill_switch(policy(), [order("o1")], known_refs=set())
    assert not plan.cancel
    assert not plan.warnings


# -- rule 2: protection stays --------------------------------------------------


def test_a_protective_stop_is_retained() -> None:
    stop = order("o4", side=OrderSide.SELL, order_type=OrderType.STOP_MARKET)
    plan = plan_kill_switch(policy(), [stop], known_refs=REFS)
    assert not plan.cancel
    assert "opposite of risk management" in plan.retain[0].reason


def test_the_shipped_policy_never_cancels_protection() -> None:
    assert RiskPolicy.load().kill_switch.cancel_protective_orders is False


def test_an_operator_may_still_override_but_is_warned() -> None:
    """The policy file is operator authority. Refusing to honour it would be a
    different bug -- but the plan says plainly what it is doing."""
    stop = order("o4", side=OrderSide.SELL, order_type=OrderType.STOP_LIMIT)
    plan = plan_kill_switch(
        policy(cancel_protective_orders=True), [stop], known_refs=REFS
    )
    assert [c.order_id for c in plan.cancel] == ["o4"]
    assert any("removes downside protection" in w for w in plan.warnings)


# -- rule 3: exits stay --------------------------------------------------------


def test_a_working_exit_is_retained() -> None:
    """A safety system that traps a position has created risk, not removed it."""
    exit_order = order("o5", side=OrderSide.SELL, order_type=OrderType.LIMIT)
    plan = plan_kill_switch(policy(), [exit_order], known_refs=REFS)
    assert not plan.cancel
    assert "trap the position" in plan.retain[0].reason


def test_exits_are_retained_even_when_protection_may_be_cancelled() -> None:
    """The override is about stops, not about every sell."""
    exit_order = order("o5", side=OrderSide.SELL, order_type=OrderType.LIMIT)
    plan = plan_kill_switch(
        policy(cancel_protective_orders=True), [exit_order], known_refs=REFS
    )
    assert not plan.cancel


# -- rule 4: liquidation is refused loudly, not skipped quietly ---------------


def test_liquidation_is_refused_rather_than_silently_ignored() -> None:
    """Silently doing nothing when the policy says true is the same defect this
    module exists to fix."""
    plan = plan_kill_switch(
        policy(liquidate_positions=True), [order("o1")], known_refs=REFS
    )
    assert plan.unsupported
    assert "no tested liquidation path" in plan.unsupported[0]


def test_the_shipped_policy_does_not_liquidate() -> None:
    assert RiskPolicy.load().kill_switch.liquidate_positions is False


def test_nothing_here_produces_a_sell_order() -> None:
    """This module plans cancellations. If it ever gained the ability to emit
    an order it would be placing trades from a risk control, which is exactly
    the authority the architecture withholds."""
    import inspect

    from jarvis.risk import kill_switch

    source = inspect.getsource(kill_switch)
    for forbidden in ("OrderIntent", "place_", "submit", "market_sell"):
        assert forbidden not in source


# -- monitoring ---------------------------------------------------------------


def test_disabling_monitoring_is_surfaced() -> None:
    plan = plan_kill_switch(
        policy(continue_monitoring=False), [], known_refs=REFS
    )
    assert plan.continue_monitoring is False
    assert any("unwatched" in w for w in plan.warnings)


def test_the_shipped_policy_keeps_monitoring() -> None:
    assert RiskPolicy.load().kill_switch.continue_monitoring is True


# -- housekeeping --------------------------------------------------------------


def test_terminal_orders_are_ignored() -> None:
    """A filled or cancelled order is not cancellable, and asking the broker to
    cancel one is a guaranteed error in the audit trail."""
    done = [
        order("f1", state=OrderState.FILLED),
        order("f2", state=OrderState.CANCELLED),
        order("f3", state=OrderState.REJECTED),
    ]
    plan = plan_kill_switch(policy(), done, known_refs=REFS)
    assert not plan.cancel and not plan.retain


def test_a_mixed_book_is_split_correctly() -> None:
    book = [
        order("entry", "AAPL"),
        order("stop", "MSFT", side=OrderSide.SELL, order_type=OrderType.STOP_MARKET),
        order("exit", "NVDA", side=OrderSide.SELL, order_type=OrderType.LIMIT),
        order("theirs", "TSLA", ref="operator-ref"),
        order("done", "AMD", state=OrderState.FILLED),
    ]
    plan = plan_kill_switch(policy(), book, known_refs=REFS)
    assert [c.order_id for c in plan.cancel] == ["entry"]
    assert {r.order_id for r in plan.retain} == {"stop", "exit", "theirs"}


def test_the_summary_names_every_order_it_touched() -> None:
    """The audit trail's purpose is to say what happened and why."""
    book = [order("entry"), order("theirs", ref="operator-ref")]
    text = plan_kill_switch(policy(), book, known_refs=REFS).summary()
    assert "entry" in text and "theirs" in text
    assert "CANCEL" in text and "KEEP" in text
