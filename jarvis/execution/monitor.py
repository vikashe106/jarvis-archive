"""Position monitor: deciding, each cycle, whether a holding should be closed.

`ExitPlan` already describes the way out of a position and refuses to widen a
stop. This is what looks at the plan and the market every cycle and says whether
the moment has arrived.

It produces decisions and never orders. It holds no broker, has no submitter,
and nothing here can place a trade -- the scheduler runs it, and the scheduler
is structurally unable to trade. That separation is what lets the monitor be run
continuously and aggressively without any of the caution that surrounds entry.

Five things are deliberate.

**A stale quote may not fabricate an exit, and may not suppress one.** This is
the subtlety that makes the module worth writing carefully. If the last price is
forty minutes old, "the stop was hit" is a claim the data cannot support -- the
price may have recovered -- so price-triggered exits require a fresh quote.
But a time stop, a paused strategy, a crisis regime and a missing exit plan owe
nothing to the current price, and blocking *those* on data freshness would mean
the system holds a position it has already decided to close because it could not
get a quote. Increasing risk requires healthy systems; reducing it does not.

**A gap through the stop is reported as a gap.** Stops are regular-hours only at
this broker, so a position that opens below its stop was never protected at the
stop price. Treating that as an ordinary stop hit would quietly overstate how
well the risk model works, and the difference between the stop and the actual
price is the part of swing risk that can only be sized for, never managed after
the fact.

**A position with no exit plan is escalated, not exited.** An unprotected
holding is a real problem and the operator needs to know. But closing it
automatically would mean a bug in plan loading liquidates a book, so the monitor
raises it at the highest urgency and leaves the decision to a human.

**The time stop is a first-class exit for a swing system.** The horizon is 2 to
20 days. A position held for 60 days is not the trade that was entered -- the
catalyst has passed, the setup has resolved one way or another, and continuing
to hold is a new decision that nobody made.

**Nothing here loosens anything.** Suggested stops go through
`ExitPlan.tighten_to`, which refuses to widen. The monitor can decide to get out
sooner; it has no way to decide to get out later.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from jarvis.core.clock import ensure_aware
from jarvis.core.enums import RegimeLabel
from jarvis.core.signals import ExitPlan, ExitReason

__all__ = [
    "ExitDecision",
    "MonitorConfig",
    "PositionMonitor",
    "PositionView",
    "Urgency",
]

ZERO = Decimal("0")


class Urgency(StrEnum):
    """How soon an exit should be acted on.

    `IMMEDIATE` and `ROUTINE` differ in what they cost to get wrong. A stop that
    has been breached is a live loss growing in real time. A time stop that
    matured this morning can wait for a decent fill, and forcing it into a
    market order at the worst moment of the day pays the spread to solve a
    problem that is not urgent.
    """

    NONE = "NONE"
    ROUTINE = "ROUTINE"
    IMMEDIATE = "IMMEDIATE"
    ESCALATE = "ESCALATE"


@dataclass(frozen=True)
class PositionView:
    """What the monitor needs to know about one holding.

    A deliberately small view rather than the full `Position`, so the monitor
    can be exercised from tests and research without constructing a broker
    portfolio, and so it is obvious that nothing here can reach an order path.
    """

    symbol: str
    quantity: Decimal
    entry_price: Decimal
    entry_time: dt.datetime
    is_long: bool = True

    last_price: Decimal | None = None
    last_price_time: dt.datetime | None = None
    session_open: Decimal | None = None
    highest_since_entry: Decimal | None = None

    @property
    def unrealised_pct(self) -> Decimal | None:
        if self.last_price is None or self.entry_price == ZERO:
            return None
        move = (self.last_price - self.entry_price) / self.entry_price
        return move if self.is_long else -move


@dataclass(frozen=True)
class ExitDecision:
    """Whether to close a position, why, and how quickly."""

    symbol: str
    should_exit: bool
    reason: ExitReason | None = None
    urgency: Urgency = Urgency.NONE
    rationale: tuple[str, ...] = field(default_factory=tuple)
    suggested_stop: Decimal | None = None
    gapped_through_stop: bool = False
    price_checks_skipped: bool = False

    def render(self) -> str:
        head = (
            f"EXIT {self.symbol}: {self.reason.value if self.reason else '-'} "
            f"[{self.urgency.value}]"
            if self.should_exit
            else f"hold {self.symbol}"
        )
        return "\n".join([head, *(f"  - {r}" for r in self.rationale)])


@dataclass(frozen=True)
class MonitorConfig:
    """Thresholds for the monitor."""

    # A quote older than this cannot support a claim about whether a stop was
    # hit. Generous relative to a 15-minute cycle, because the cost of skipping
    # a price check is a delayed exit while the cost of acting on a stale price
    # is an exit that should not have happened.
    max_quote_age_seconds: float = 300.0

    # The swing horizon's outer edge. A position held past it is no longer the
    # trade that was entered.
    max_holding_days: int = 20

    # Regimes in which every position is reviewed for reduction regardless of
    # its own plan. CRISIS only: correlations converge to one, so the
    # diversification that justified the position sizes has stopped existing.
    forced_review_regimes: frozenset[RegimeLabel] = frozenset({RegimeLabel.CRISIS})


class PositionMonitor:
    """Evaluates open positions against their exit plans.

    Holds no broker and no submitter. The scheduler owns one of these and the
    scheduler cannot trade; acting on a decision is the execution engine's job
    and goes through the gate ledger like any other order.
    """

    def __init__(self, config: MonitorConfig | None = None) -> None:
        self.config = config or MonitorConfig()

    # -- freshness ---------------------------------------------------------

    def _quote_is_fresh(self, position: PositionView, now: dt.datetime) -> bool:
        if position.last_price is None or position.last_price_time is None:
            return False
        age = (now - ensure_aware(position.last_price_time)).total_seconds()
        return 0 <= age <= self.config.max_quote_age_seconds

    # -- evaluation --------------------------------------------------------

    def evaluate(
        self,
        position: PositionView,
        plan: ExitPlan | None,
        now: dt.datetime,
        *,
        regime: RegimeLabel | None = None,
        strategy_paused: bool = False,
        thesis_invalidated: str = "",
    ) -> ExitDecision:
        """Decide whether one position should be closed.

        The order of the checks is the order of their severity, and the first
        one that fires wins, so a position breaching its stop during a crisis is
        reported as a stop rather than as a regime event.
        """
        now = ensure_aware(now)
        rationale: list[str] = []
        fresh = self._quote_is_fresh(position, now)

        if plan is None:
            # Not exited automatically: a bug in plan loading would otherwise
            # liquidate the book. Escalated, because an unprotected holding is
            # a real problem and a human needs to see it.
            return ExitDecision(
                symbol=position.symbol,
                should_exit=False,
                urgency=Urgency.ESCALATE,
                rationale=(
                    "position has no exit plan and is unprotected; not closing "
                    "automatically, because a fault in plan loading would then "
                    "liquidate the book",
                ),
                price_checks_skipped=not fresh,
            )

        # -- price-triggered exits, which need a price we can believe --------

        if fresh:
            price = position.last_price
            assert price is not None  # implied by _quote_is_fresh

            if plan.stop_price is not None:
                breached = (
                    price <= plan.stop_price
                    if plan.is_long
                    else price >= plan.stop_price
                )
                if breached:
                    gapped = self._gapped_through(position, plan)
                    detail = f"price {price} through stop {plan.stop_price}"
                    if gapped:
                        detail += (
                            f"; opened at {position.session_open} beyond the stop, "
                            "so the position was never protected at that price -- "
                            "stops here are regular-hours only and the gap is "
                            "unhedgeable"
                        )
                    return ExitDecision(
                        symbol=position.symbol,
                        should_exit=True,
                        reason=ExitReason.STOP_LOSS,
                        urgency=Urgency.IMMEDIATE,
                        rationale=(detail,),
                        gapped_through_stop=gapped,
                    )

            if plan.target_price is not None:
                reached = (
                    price >= plan.target_price
                    if plan.is_long
                    else price <= plan.target_price
                )
                if reached:
                    return ExitDecision(
                        symbol=position.symbol,
                        should_exit=True,
                        reason=ExitReason.TAKE_PROFIT,
                        urgency=Urgency.ROUTINE,
                        rationale=(f"price {price} reached target {plan.target_price}",),
                    )
        else:
            rationale.append(
                "quote is stale or missing, so price-triggered checks were "
                "skipped; exits that do not depend on the current price were "
                "still evaluated"
            )

        # -- exits that owe nothing to the current price ---------------------

        if strategy_paused:
            return ExitDecision(
                symbol=position.symbol,
                should_exit=True,
                reason=ExitReason.STRATEGY_PAUSED,
                urgency=Urgency.ROUTINE,
                rationale=(*rationale, "the strategy holding this position is paused"),
                price_checks_skipped=not fresh,
            )

        if thesis_invalidated:
            return ExitDecision(
                symbol=position.symbol,
                should_exit=True,
                reason=ExitReason.THESIS_INVALIDATED,
                urgency=Urgency.ROUTINE,
                rationale=(*rationale, thesis_invalidated),
                price_checks_skipped=not fresh,
            )

        if regime is not None and regime in self.config.forced_review_regimes:
            return ExitDecision(
                symbol=position.symbol,
                should_exit=True,
                reason=ExitReason.REGIME_DETERIORATION,
                urgency=Urgency.IMMEDIATE,
                rationale=(
                    *rationale,
                    f"regime is {regime.value}; correlations converge in a crisis, "
                    "so the diversification that justified this size has stopped "
                    "existing",
                ),
                price_checks_skipped=not fresh,
            )

        held_days = self._holding_days(position, now)
        if plan.time_stop is not None and now >= ensure_aware(plan.time_stop):
            return ExitDecision(
                symbol=position.symbol,
                should_exit=True,
                reason=ExitReason.TIME_STOP,
                urgency=Urgency.ROUTINE,
                rationale=(*rationale, f"time stop {plan.time_stop} has passed"),
                price_checks_skipped=not fresh,
            )

        if held_days >= self.config.max_holding_days:
            return ExitDecision(
                symbol=position.symbol,
                should_exit=True,
                reason=ExitReason.TIME_STOP,
                urgency=Urgency.ROUTINE,
                rationale=(
                    *rationale,
                    f"held {held_days} days, past the {self.config.max_holding_days}"
                    "-day swing horizon; the catalyst has resolved and continuing "
                    "to hold is a decision nobody made",
                ),
                price_checks_skipped=not fresh,
            )

        # -- hold, but tighten if the trailing rule allows --------------------

        suggested = self._trailing_stop(position, plan) if fresh else None
        if suggested is not None:
            rationale.append(f"trailing stop ratchets to {suggested}")

        return ExitDecision(
            symbol=position.symbol,
            should_exit=False,
            urgency=Urgency.NONE,
            rationale=tuple(rationale),
            suggested_stop=suggested,
            price_checks_skipped=not fresh,
        )

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _gapped_through(position: PositionView, plan: ExitPlan) -> bool:
        """Whether the session opened already beyond the stop.

        Distinguished from an ordinary stop hit because the position was never
        protected at the stop price. Reporting the two alike would overstate how
        well the risk model works.
        """
        if position.session_open is None or plan.stop_price is None:
            return False
        return (
            position.session_open <= plan.stop_price
            if plan.is_long
            else position.session_open >= plan.stop_price
        )

    @staticmethod
    def _holding_days(position: PositionView, now: dt.datetime) -> int:
        return max((now - ensure_aware(position.entry_time)).days, 0)

    @staticmethod
    def _trailing_stop(position: PositionView, plan: ExitPlan) -> Decimal | None:
        """A ratcheted stop, or None when the rule would not move it.

        Runs through `ExitPlan.tighten_to`, which refuses to widen. A trailing
        rule that could loosen a stop is how a small loss becomes an
        account-ending one, so the refusal lives in the type rather than in
        this function's discipline.
        """
        if plan.trailing_pct is None or plan.trailing_pct <= ZERO:
            return None
        reference = position.highest_since_entry or position.last_price
        if reference is None:
            return None

        candidate = (
            reference * (Decimal("1") - plan.trailing_pct)
            if plan.is_long
            else reference * (Decimal("1") + plan.trailing_pct)
        )
        try:
            plan.tighten_to(candidate)
        except ValueError:
            # The rule would have widened the stop. Keeping the existing one is
            # the whole point.
            return None
        if plan.stop_price is not None and candidate == plan.stop_price:
            return None
        return candidate

    def evaluate_all(
        self,
        positions: list[PositionView],
        plans: dict[str, ExitPlan],
        now: dt.datetime,
        **kwargs: object,
    ) -> list[ExitDecision]:
        """Evaluate a whole book, most urgent first."""
        decisions = [
            self.evaluate(p, plans.get(p.symbol), now, **kwargs)  # type: ignore[arg-type]
            for p in positions
        ]
        order = {
            Urgency.ESCALATE: 0,
            Urgency.IMMEDIATE: 1,
            Urgency.ROUTINE: 2,
            Urgency.NONE: 3,
        }
        return sorted(decisions, key=lambda d: order[d.urgency])
