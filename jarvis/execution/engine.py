"""The decision pipeline, and the only code permitted to submit an order.

Everything upstream of here produces opinions. This module turns an opinion into
an order, or more often refuses to, and it is deliberately split in two.

`DecisionEngine` walks a proposal through every pre-submission gate and records
each verdict in the `GateLedger`. **It cannot submit.** It has no broker, no
reference to one, and no method that could acquire one.

`ExecutionEngine` is the only thing that submits, and it will not do so until
`GateLedger.assert_ready_for_submission()` passes. It re-derives its own
permission from the ledger rather than trusting a flag the caller passed in,
because a caller that can assert its own authorisation is not gated.

The separation exists because the scheduler must never be able to place an
order. A scheduler holding a `DecisionEngine` holds something structurally
incapable of trading.

Three asymmetries are deliberate.

**Refusal is cheap, execution is expensive.** Every gate can stop the proposal;
none can advance it past a stop. There is no `force`, `override`, or `bypass`
parameter here and none may be added.

**Entries need everything; exits need almost nothing.** A new position requires
the full conjunction from section 35 -- approved strategy, valid signal, risk
approval, assurance, freshness, broker review, clear breakers. Reducing risk
requires only that the deterministic logic still works. A reviewer outage that
trapped an existing position would be a risk created by the safety system.

**Shadow is the default and is enforced structurally.** `submit` refuses in
shadow mode before it looks at anything else, so a misconfigured live flag is
the only way to trade, and it takes three independent authorisations to set.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

from jarvis.config import Settings
from jarvis.core.clock import current_session, utc_now
from jarvis.core.enums import (
    MarketSession,
    OrderSide,
    OrderType,
    StrategyState,
    TradingMode,
)
from jarvis.core.events import MarketEvent
from jarvis.core.market import PriceBook, Quote, Tradability
from jarvis.core.orders import OrderIntent
from jarvis.core.pipeline import GateLedger, PipelineStage
from jarvis.core.portfolio import PortfolioState
from jarvis.core.provenance import StaleDataError
from jarvis.core.regime import RegimeState
from jarvis.core.signals import RiskDecision, TradeProposal
from jarvis.core.strategy import StrategyDefinition
from jarvis.decision.assurance import (
    DecisionAssuranceReviewer,
    DecisionReview,
    Disposition,
    may_execute,
    unavailable_review,
)
from jarvis.decision.confidence import ConfidenceEngine, ConfidenceEstimate
from jarvis.execution.entry_store import EntryStore
from jarvis.portfolio.protection import response_rows, select_account
from jarvis.providers.broker.adapter import RobinhoodBroker
from jarvis.providers.broker.earnings import EarningsCalendar
from jarvis.risk.breakers import RiskState
from jarvis.risk.manager import RiskManager

__all__ = [
    "DecisionEngine",
    "ExecutionEngine",
    "ExecutionMode",
    "PipelineOutcome",
    "SubmissionRefused",
]


class ExecutionMode(StrEnum):
    SHADOW = "shadow"
    LIVE = "live"
    #: Orders go to a verified PAPER account (Webull or Alpaca, the closed
    #: list in jarvis/providers/broker/paper_venues.py) and nowhere else. See
    #: `ExecutionEngine.submit` for the two things this mode relaxes and the
    #: one thing it adds.
    PAPER = "paper"


#: Blockers PAPER mode may waive, by prefix. Only the ones that say "this
#: strategy has not earned real capital" -- which is precisely what a paper
#: record exists to find out. Risk, freshness, broker review and circuit
#: breakers are never waived: a paper book that ignores them measures a system
#: that will never run.
PAPER_WAIVABLE_BLOCKERS: tuple[str, ...] = (
    "strategy is ",  # "... not APPROVED_LIVE", from the pipeline and may_execute
)

#: Decision-assurance findings PAPER may look past, as (category, message
#: prefix). Exactly two, both meaning "this strategy has not yet earned a
#: record" -- which a paper book exists to produce. Operator decision,
#: 2026-09-23. Matched by message, not category: "validation FAILED", "fails
#: deflated Sharpe" and "likely overfit" are statistical too, and are NOT
#: waived. A BLOCK carrying any other critical finding still refuses.
PAPER_WAIVABLE_FINDINGS: tuple[tuple[str, str], ...] = (
    ("statistical", "strategy has no validation record"),
    ("risk", "strategy not approved for live"),
)

_ASSURANCE_BLOCKERS: tuple[str, ...] = (
    "assurance reduced the size to zero",
    "decision assurance returned ",
)


def paper_waives_review(review: DecisionReview | None) -> bool:
    """True when the reviewer's only objection is the missing validation record."""
    if review is None or review.disposition.permits_execution:
        return False
    if review.disposition is not Disposition.BLOCK:
        return False  # RECOMPUTE / HUMAN_REVIEW are never waived
    critical = review.critical_findings
    return bool(critical) and all(
        any(f.category == cat and f.message.startswith(msg) for cat, msg in PAPER_WAIVABLE_FINDINGS)
        for f in critical
    )


def paper_quantity(outcome: PipelineOutcome) -> Decimal:
    """The size PAPER may send: the pipeline's, or -- when the review is waived
    -- the RiskManager's approved size, which the reviewer had zeroed. Never
    more than the RiskManager approved."""
    if paper_waives_review(outcome.review) and outcome.risk_decision is not None:
        if outcome.risk_decision.is_approved:
            return outcome.risk_decision.approved_quantity or Decimal("0")
        return Decimal("0")
    return outcome.final_quantity or Decimal("0")


class SubmissionRefused(RuntimeError):
    """An attempt to submit that the gates did not permit."""


class SubmissionOutcomeUnknown(RuntimeError):
    """The order left this process and its fate is unknown.

    Raised when the submitter fails after the intent was recorded. The order may
    or may not have reached the broker, so this is NOT a failure that permits a
    retry: retrying an accepted order buys the position twice. Recovery is
    reconciliation against the broker, by a human or by the reconciler, never an
    automatic resend.
    """


def _require_account_monitoring() -> None:
    from jarvis.readiness import account_monitor_warnings
    from jarvis.risk.breakers import DEFAULT_STATE_PATH

    if account_monitor_warnings(DEFAULT_STATE_PATH.parent.parent, utc_now()):
        raise SubmissionRefused("account monitoring unavailable or stale")


@dataclass(frozen=True, slots=True)
class _EntryWindow:
    """The earliest data deadline wins. Breakers remain live until dispatch."""

    evaluated: dt.datetime
    expires: dt.datetime
    state: RiskState
    manager: RiskManager

    def check(self, session: MarketSession) -> None:
        persisted = RiskState.load_default()
        now = utc_now()
        if not self.evaluated <= now <= self.expires:
            raise SubmissionRefused("entry approval expired or clock moved backwards")
        if any(state.new_risk_blocked(now)
               for state in (self.state, self.manager.state, persisted)):
            raise SubmissionRefused("circuit breaker active at submission")
        if current_session(now) is not session or self.manager._session_blackout(now):
            raise SubmissionRefused("entry session no longer available")


@dataclass(frozen=True, slots=True)
class _Approval:
    """Snapshot of the gate decision, independent of the mutable reporting objects."""

    decision: tuple
    account: str = field(repr=False)
    sessions: tuple[MarketSession, ...] = ()
    live_capital: Decimal | None = None
    max_notional: Decimal | None = None
    window: _EntryWindow | None = field(default=None, repr=False)


@dataclass
class PipelineOutcome:
    """What happened to one proposal, and exactly why."""

    proposal: TradeProposal
    ledger: GateLedger
    blockers: list[str] = field(default_factory=list)
    review: DecisionReview | None = None
    confidence: ConfidenceEstimate | None = None
    risk_decision: RiskDecision | None = None
    final_quantity: Decimal | None = None
    stopped_at: PipelineStage | None = None
    is_exit: bool = False

    # Set when an order leaves the process. "UNKNOWN" means it was sent and the
    # result never came back, which requires reconciliation rather than a retry.
    submission_state: str = "NOT_SENT"
    submitted_intent: OrderIntent | None = None

    _approval: _Approval | None = field(default=None, init=False, repr=False)
    journal_failed: bool = False

    def _decision(self) -> tuple:
        review = self.review
        return (
            self.proposal.proposal_id, self.proposal.signal.model_dump_json(),
            self.proposal.intent, self.proposal.shadow, self.is_exit, self.ledger.model_dump_json(),
            self.final_quantity, self.risk_decision, self.proposal.risk_decision,
            tuple(self.blockers),
            None if review is None else (
                review.proposal_id, review.primary_strategy, review.strategy_version,
                review.disposition, review.reviewer_available,
                tuple((f.category, f.message, f.severity) for f in review.findings),
            ),
        )

    @property
    def client_ref_id(self) -> str:
        """Stable idempotency key for this proposal.

        Derived from the proposal id so a retry after an ambiguous outcome can
        be matched against what the broker actually holds, rather than guessed
        at from symbol and quantity.
        """
        return f"jarvis-{self.proposal.proposal_id}"

    @property
    def needs_reconciliation(self) -> bool:
        return self.submission_state == "UNKNOWN"

    @property
    def cleared_for_submission(self) -> bool:
        """Every pre-submission gate passed and nothing blocked."""
        return not self.blockers and not self.ledger.missing_pre_submission_stages()

    def render(self) -> str:
        lines = [
            f"proposal {self.proposal.proposal_id[:8]}  {self.proposal.symbol}  "
            f"{'EXIT' if self.is_exit else 'ENTRY'}",
        ]
        for result in self.ledger.results:
            mark = "pass" if result.passed else "STOP"
            reason = f"  {result.reason}" if result.reason else ""
            lines.append(f"  [{mark}] {result.stage}{reason}")
        if self.review is not None:
            lines.append(f"  assurance: {self.review.disposition}")
        if self.confidence is not None:
            lines.append(f"  confidence: {self.confidence.grade}")
        if self.final_quantity is not None:
            lines.append(f"  quantity: {self.final_quantity}")
        for blocker in self.blockers:
            lines.append(f"  blocked: {blocker}")
        if not self.blockers:
            lines.append("  cleared for submission")
        return "\n".join(lines)


class DecisionEngine:
    """Walks a proposal through the pre-submission gates.

    Structurally incapable of placing an order: there is no broker here and no
    way to reach one. The scheduler holds this, never `ExecutionEngine`.
    """

    def __init__(
        self,
        risk_manager: RiskManager,
        reviewer: DecisionAssuranceReviewer | None = None,
        confidence_engine: ConfidenceEngine | None = None,
    ) -> None:
        self.risk_manager = risk_manager
        self.reviewer = reviewer
        self.confidence_engine = confidence_engine or ConfidenceEngine()

    def evaluate_entry(
        self,
        proposal: TradeProposal,
        strategy: StrategyDefinition,
        portfolio: PortfolioState,
        regime: RegimeState,
        quote: Quote,
        risk_state: RiskState,
        *,
        tradability: Tradability | None = None,
        book: PriceBook | None = None,
        avg_dollar_volume: Decimal | None = None,
        day_trades_used: int = 0,
        broker_review_ok: bool | None = None,
        broker_review_warnings: tuple[str, ...] = (),
        validation_passed: bool | None = None,
        deflated_sharpe: float | None = None,
        pbo: float | None = None,
        approved_model_versions: set[str] | None = None,
        confidence: ConfidenceEstimate | None = None,
        earnings_calendar: EarningsCalendar | None = None,
        events: list[MarketEvent] | None = None,
        unverified_high_severity: bool = False,
        clock_drift_seconds: float | None = None,
        now: dt.datetime | None = None,
    ) -> PipelineOutcome:
        """Run every gate an entry must pass. Stops at the first refusal.

        Stopping early is deliberate: the journal should record the most
        fundamental reason a trade did not happen, and continuing past a
        rejection would both waste broker calls and bury the real cause under
        incidental later failures.
        """
        now = now or utc_now()
        ledger = proposal.ledger or GateLedger(proposal_id=proposal.proposal_id)
        proposal.ledger = ledger
        outcome = PipelineOutcome(proposal=proposal, ledger=ledger, is_exit=False)
        signal = proposal.signal

        # 1. STRATEGY_SIGNAL -- is this strategy even allowed to propose?
        if strategy.state is not StrategyState.APPROVED_LIVE:
            # Shadow strategies still run the pipeline; they simply cannot reach
            # submission. Recording the stage as passed here and blocking at the
            # end keeps the shadow journal comparable with the live one.
            outcome.blockers.append(
                f"strategy is {strategy.state}, not APPROVED_LIVE"
            )
        if not self._record(
            outcome,
            PipelineStage.STRATEGY_SIGNAL,
            passed=(signal.is_entry and signal.strategy_id == strategy.strategy_id
                    and signal.strategy_version == strategy.version
                    and bool(signal.signal_id and signal.symbol and signal.strategy_id
                             and signal.strategy_version and proposal.proposal_id)
                    and proposal.proposal_id == ledger.proposal_id),
            reason=f"{signal.strategy_id}@{signal.strategy_version}",
        ):
            return outcome

        # 2. DATA_FRESHNESS -- stale inputs are refused, never used.
        fresh, freshness_reason = self._check_freshness(portfolio, regime, quote, now)
        if not self._record(
            outcome, PipelineStage.DATA_FRESHNESS, passed=fresh, reason=freshness_reason
        ):
            return outcome

        # 3. MARKET_REGIME
        if not self._record(
            outcome,
            PipelineStage.MARKET_REGIME,
            passed=regime.permits_new_risk,
            reason=f"{regime.label}",
        ):
            return outcome

        # 4. PORTFOLIO_STATE
        deployable = portfolio.deployable_capital(self.risk_manager.live_capital_limit)
        if not self._record(
            outcome,
            PipelineStage.PORTFOLIO_STATE,
            passed=deployable > 0,
            reason=("missing position marks: " + ", ".join(portfolio.unpriced_positions)
                    if portfolio.unpriced_positions else f"deployable {deployable}"),
        ):
            return outcome

        # 5. POSITION_DUPLICATE -- adding to a position needs its own rule.
        already_held = portfolio.has_position(signal.symbol)
        if not self._record(
            outcome,
            PipelineStage.POSITION_DUPLICATE,
            passed=not already_held,
            reason="already held" if already_held else "no existing position",
        ):
            return outcome

        if any(source is not None and source.symbol != signal.symbol
               for source in (quote, book, tradability)):
            self._record(outcome, PipelineStage.RISK_MANAGER, passed=False,
                         reason="market data does not match the signal symbol")
            return outcome

        # 6. RISK_MANAGER -- unconditional veto.
        #
        # The calendar is resolved to a timestamp here so the symbol lookup
        # lives in one place and the risk gate keeps taking a plain instant.
        # `None` means the calendar has no report on record, which the gate
        # treats as unknown rather than as clear.
        next_earnings_at = (
            earnings_calendar.next_for(signal.symbol, now=now)
            if earnings_calendar is not None
            else None
        )
        risk_decision = self.risk_manager.evaluate_entry(
            signal,
            strategy,
            portfolio,
            regime,
            quote,
            tradability,
            book,
            avg_dollar_volume=avg_dollar_volume,
            day_trades_used=day_trades_used,
            next_earnings_at=next_earnings_at,
            unverified_high_severity=unverified_high_severity,
            clock_drift_seconds=clock_drift_seconds,
            now=now,
        )
        proposal.risk_decision = risk_decision
        outcome.risk_decision = risk_decision
        if not self._record(
            outcome,
            PipelineStage.RISK_MANAGER,
            passed=risk_decision.is_approved,
            reason="; ".join(risk_decision.reasons) or str(risk_decision.verdict),
        ):
            return outcome

        # 7. POSITION_SIZING -- the RiskManager's number, never a larger one.
        quantity = risk_decision.approved_quantity or Decimal("0")
        outcome.final_quantity = quantity
        if not self._record(
            outcome,
            PipelineStage.POSITION_SIZING,
            passed=quantity > 0,
            reason=f"quantity {quantity}",
        ):
            return outcome

        # 8. LIQUIDITY_SPREAD
        spread_ok, spread_reason = self._check_spread(quote, book)
        if not self._record(
            outcome, PipelineStage.LIQUIDITY_SPREAD, passed=spread_ok, reason=spread_reason
        ):
            return outcome

        # 9. BROKER_REVIEW -- the broker's own pre-trade check.
        # None means it was never run, which is a failure and not a pass.
        if not self._record(
            outcome,
            PipelineStage.BROKER_REVIEW,
            passed=bool(broker_review_ok),
            reason=(
                "broker review not run" if broker_review_ok is None else "reviewed"
            ),
        ):
            return outcome

        # 10. REVIEW_WARNINGS
        if not self._record(
            outcome,
            PipelineStage.REVIEW_WARNINGS,
            passed=True,
            reason="; ".join(broker_review_warnings) or "none",
            warnings=list(broker_review_warnings),
        ):
            return outcome

        # 11. FINAL_QUOTE -- the price is re-read immediately before submission.
        price = quote.effective_price
        if not self._record(
            outcome,
            PipelineStage.FINAL_QUOTE,
            passed=price is not None and price > 0,
            reason=f"price {price}",
        ):
            return outcome

        # Decision assurance runs across the whole assembled proposal rather
        # than as a numbered stage, because it reviews the other stages' inputs.
        outcome.confidence = confidence
        outcome.review = self._run_review(
            proposal,
            strategy,
            portfolio,
            regime,
            quote,
            confidence=confidence,
            # The catalyst runner uses the shadow risk manager. Paper evidence
            # must never open a new authorization path for live decisions.
            events=events if self.risk_manager.trading_mode is TradingMode.SHADOW else None,
            validation_passed=validation_passed,
            deflated_sharpe=deflated_sharpe,
            pbo=pbo,
            approved_model_versions=approved_model_versions,
            now=now,
        )

        # The reviewer may reduce size. It can never increase it: `apply_to`
        # is bounded by its input, and a test asserts that for every
        # disposition.
        adjusted = outcome.review.apply_to(quantity)
        if adjusted < quantity:
            outcome.final_quantity = adjusted
        if adjusted <= 0:
            outcome.blockers.append("assurance reduced the size to zero")

        permitted, blockers = may_execute(
            outcome.review,
            risk_approved=risk_decision.is_approved,
            freshness_ok=fresh,
            broker_review_ok=bool(broker_review_ok),
            circuit_breaker_clear=not risk_state.new_risk_blocked(now),
            strategy_state=strategy.state,
        )
        if not permitted:
            outcome.blockers.extend(blockers)

        review = outcome.review
        if (review.proposal_id != proposal.proposal_id
                or review.primary_strategy != signal.strategy_id
                or review.strategy_version != signal.strategy_version
                or not review.reviewer_available or proposal.signal is not signal):
            outcome.blockers.append("assurance missing or mismatched")
            return outcome

        allowed = self.risk_manager.policy.sessions.allow_entries
        live = self.risk_manager.trading_mode is TradingMode.LIVE and strategy.may_send_orders
        limits = self.risk_manager.policy.freshness
        deadlines = [now + dt.timedelta(seconds=limits.max_quote_age_seconds)]
        for source, seconds in (
            (quote, limits.max_quote_age_seconds),
            (portfolio, limits.max_portfolio_age_seconds),
            (regime, limits.max_regime_age_seconds),
            (book, limits.max_quote_age_seconds),
            (tradability, None),
        ):
            if source is None:
                continue
            stamp = source.provenance.effective_time
            if stamp > now:
                outcome.blockers.append("decision data is future dated")
                return outcome
            if seconds is not None:
                deadlines.append(stamp + dt.timedelta(seconds=seconds))
            freshness = source.provenance.policy()
            if freshness is not None and freshness.decision_critical:
                deadlines.append(stamp + freshness.max_age)
        outcome._approval = _Approval(
            outcome._decision(), portfolio.account_number,
            tuple(session for session in allowed if session.value in strategy.permitted_sessions),
            self.risk_manager.live_capital_limit if live else None,
            risk_decision.approved_notional,
            _EntryWindow(now, min(deadlines), risk_state, self.risk_manager),
        )
        return outcome

    def evaluate_exit(
        self,
        proposal: TradeProposal,
        portfolio: PortfolioState,
        quote: Quote,
        *,
        now: dt.datetime | None = None,
    ) -> PipelineOutcome:
        """The reduced path for closing or trimming a position.

        Deliberately shorter. Section 36: an unavailable reviewer must not
        prevent risk-reducing action, and neither must a tripped breaker, a
        paused strategy, or an unfavourable regime. Every one of those is a
        reason to be *more* willing to exit, not less.

        The gates that remain are the ones whose failure would make the exit
        itself wrong: the position must exist, and there must be a price.
        """
        now = now or utc_now()
        ledger = proposal.ledger or GateLedger(proposal_id=proposal.proposal_id)
        proposal.ledger = ledger
        outcome = PipelineOutcome(proposal=proposal, ledger=ledger, is_exit=True)

        position = portfolio.position(proposal.symbol)
        if not self._record(
            outcome,
            PipelineStage.STRATEGY_SIGNAL,
            passed=(position is not None and position.side == "long"
                    and proposal.signal.is_exit and quote.symbol == proposal.symbol
                    and proposal.proposal_id == ledger.proposal_id),
            reason="exit signal and position check" if position else "no position to exit",
        ):
            return outcome

        assert position is not None
        sellable = min(position.quantity, position.sellable_quantity)
        price = quote.effective_price

        # Freshness is recorded but never blocks an exit: refusing to reduce
        # risk because a quote is a few seconds old is the wrong failure
        # direction.
        self._record(
            outcome,
            PipelineStage.DATA_FRESHNESS,
            passed=True,
            reason=(
                "quote fresh" if quote.is_fresh(now) else "quote STALE"
            )
            + " (freshness does not block an exit)",
        )

        if not self._record(
            outcome,
            PipelineStage.MARKET_REGIME,
            passed=True,
            reason="regime does not gate exits",
        ):
            return outcome
        if not self._record(
            outcome,
            PipelineStage.PORTFOLIO_STATE,
            passed=sellable > 0,
            reason=f"sellable {sellable}",
        ):
            return outcome
        if not self._record(
            outcome,
            PipelineStage.POSITION_DUPLICATE,
            passed=True,
            reason="exit of an existing position",
        ):
            return outcome
        decision = self.risk_manager.evaluate_exit(proposal.signal, portfolio, now=now)
        proposal.risk_decision = outcome.risk_decision = decision
        if not self._record(
            outcome,
            PipelineStage.RISK_MANAGER,
            passed=decision.is_approved,
            reason="; ".join(decision.reasons) or str(decision.verdict),
        ):
            return outcome
        sellable = min(sellable, decision.approved_quantity or Decimal("0"))
        outcome.final_quantity = sellable
        if not self._record(
            outcome,
            PipelineStage.POSITION_SIZING,
            passed=sellable > 0,
            reason=f"quantity {sellable}",
        ):
            return outcome
        if not self._record(
            outcome,
            PipelineStage.LIQUIDITY_SPREAD,
            passed=True,
            reason="a wide spread is not a reason to stay in a losing position",
        ):
            return outcome
        if not self._record(
            outcome, PipelineStage.BROKER_REVIEW, passed=True, reason="exit"
        ):
            return outcome
        if not self._record(
            outcome, PipelineStage.REVIEW_WARNINGS, passed=True, reason="none"
        ):
            return outcome
        self._record(
            outcome,
            PipelineStage.FINAL_QUOTE,
            passed=price is not None and price > 0,
            reason=f"price {price}",
        )
        if outcome.cleared_for_submission:
            outcome._approval = _Approval(
                outcome._decision(), portfolio.account_number,
            )
        return outcome

    # -- internals ---------------------------------------------------------

    def _record(
        self,
        outcome: PipelineOutcome,
        stage: PipelineStage,
        *,
        passed: bool,
        reason: str = "",
        **detail: Any,
    ) -> bool:
        outcome.ledger.record(stage, passed, reason, **detail)
        if not passed:
            outcome.stopped_at = stage
            outcome.blockers.append(f"{stage}: {reason}" if reason else str(stage))
        return passed

    def _check_freshness(
        self,
        portfolio: PortfolioState,
        regime: RegimeState,
        quote: Quote,
        now: dt.datetime,
    ) -> tuple[bool, str]:
        """Stale decision-critical data is refused rather than used."""
        for name, obj in (
            ("portfolio", portfolio),
            ("regime", regime),
            ("quote", quote),
        ):
            try:
                obj.require_fresh(now)
            except StaleDataError as exc:
                return False, f"{name} is stale: {exc}"
        return True, "all inputs fresh"

    def _check_spread(
        self, quote: Quote, book: PriceBook | None
    ) -> tuple[bool, str]:
        """A spread wide enough to eat the edge is a reason not to trade.

        An unquotable spread is a refusal rather than a pass: a missing bid or
        ask means the price this trade would get is unknown, and an unknown
        execution price is not a small problem on an entry.
        """
        limit = self.risk_manager.policy.liquidity.max_spread_bps
        spread_bps = quote.spread_bps
        if spread_bps is None:
            return False, "spread unquotable (missing bid or ask)"
        if spread_bps > limit:
            return False, f"spread {spread_bps}bps exceeds {limit}bps"
        depth_note = ""
        if book is not None:
            depth = book.depth_within("ask", self.risk_manager.policy.liquidity.depth_band_pct)
            depth_note = f", depth {depth}"
        return True, f"spread {spread_bps}bps{depth_note}"

    def _run_review(
        self,
        proposal: TradeProposal,
        strategy: StrategyDefinition,
        portfolio: PortfolioState,
        regime: RegimeState,
        quote: Quote,
        **kwargs: Any,
    ) -> DecisionReview:
        """Run the reviewer, treating any failure of it as a BLOCK.

        A reviewer that raised produced no approval, and an approval that was
        never produced is not an approval. The exception is deliberately
        swallowed into a BLOCK rather than propagated, so one broken reviewer
        stops trading rather than crashing the scheduler.
        """
        if self.reviewer is None:
            return unavailable_review(proposal, "no reviewer configured")
        try:
            return self.reviewer.review(
                proposal, strategy, portfolio, regime, quote, **kwargs
            )
        except Exception as exc:
            return unavailable_review(proposal, f"{type(exc).__name__}: {exc}")


class ExecutionEngine:
    """The only code that may place an order.

    It takes a submitter callable rather than constructing a broker client, so
    what actually reaches the market is injected and therefore testable, and so
    that a test can prove no order was placed rather than hoping.
    """

    def __init__(
        self,
        mode: ExecutionMode = ExecutionMode.SHADOW,
        *,
        settings: Settings | None = None,
        entry_store: Path | None = None,
        journal: Callable[[PipelineOutcome, str], None] | None = None,
    ) -> None:
        self.mode = mode
        self.journal = journal
        self.settings = settings
        self.entries = EntryStore(entry_store) if entry_store is not None else None

    async def submit(
        self,
        outcome: PipelineOutcome,
        intent: OrderIntent,
        submitter: Callable[[OrderIntent], Awaitable[Any]],
    ) -> Any:
        """Place the order, or refuse and say why.

        Permission is re-derived from the ledger here rather than read from a
        flag on the outcome. A caller able to assert its own authorisation is
        not gated by anything.
        """
        blockers = list(outcome.blockers)
        if self.mode is ExecutionMode.PAPER:
            # The one thing PAPER adds: the submitter must be a bound method of
            # a broker that verified, at construction, that it can reach only a
            # paper account. Checked by type, not by duck-typing, so no other
            # broker can satisfy it by growing an attribute. The closed list of
            # classes lives in jarvis/providers/broker/paper_venues.py.
            from jarvis.providers.broker.paper_venues import paper_venue_types

            venue = getattr(submitter, "__self__", None)
            if not (isinstance(venue, paper_venue_types()) and venue.is_paper_venue is True):
                self._journal(outcome, "paper mode: submitter is not a paper venue")
                raise SubmissionRefused(
                    "paper mode may only submit to a verified WebullPaperBroker "
                    "or AlpacaPaperBroker"
                )
            waivable = PAPER_WAIVABLE_BLOCKERS
            if paper_waives_review(outcome.review):
                waivable = waivable + _ASSURANCE_BLOCKERS
            blockers = [b for b in blockers if not b.startswith(waivable)]
        elif self.mode is not ExecutionMode.LIVE:
            self._journal(outcome, "shadow mode: not submitted")
            raise SubmissionRefused(
                "execution mode is shadow; no order may be placed"
            )
        if blockers:
            self._journal(outcome, "blocked")
            raise SubmissionRefused(
                "proposal is blocked: " + "; ".join(blockers)
            )

        # Raises PipelineViolation naming the missing stages.
        outcome.ledger.assert_ready_for_submission()

        approved = (
            paper_quantity(outcome)
            if self.mode is ExecutionMode.PAPER
            else outcome.final_quantity
        )
        if approved is None or approved <= 0:
            self._journal(outcome, "zero quantity")
            raise SubmissionRefused("approved quantity is zero")
        if (intent.quantity is None or intent.dollar_amount is not None
                or not intent.quantity.is_finite() or intent.quantity <= 0):
            raise SubmissionRefused("a positive share quantity is required")
        if intent.quantity > approved:
            # The last place a size could be inflated between approval and the
            # wire, so it is checked here rather than trusted upstream.
            self._journal(outcome, "quantity exceeds approval")
            raise SubmissionRefused(
                f"intent quantity {intent.quantity} exceeds approved "
                f"{approved}"
            )

        approval = outcome._approval
        if (approval is None or approval.decision != outcome._decision()
                or outcome.proposal.ledger is not outcome.ledger
                or outcome.submission_state != "NOT_SENT"):
            raise SubmissionRefused("missing or changed decision approval")
        signal = outcome.proposal.signal
        expected_side = OrderSide.SELL if outcome.is_exit else OrderSide.BUY
        if (intent.symbol != signal.symbol or intent.side is not expected_side
                or intent.strategy_id != signal.strategy_id
                or intent.strategy_version != signal.strategy_version
                or intent.signal_id not in (None, signal.signal_id)
                or (not outcome.is_exit and intent.session not in approval.sessions)
                or ("client_ref_id" in intent.model_fields_set
                    and intent.client_ref_id != outcome.client_ref_id)
                or (outcome.proposal.intent is not None and
                    outcome.proposal.intent.model_dump(exclude={"created_at", "client_ref_id"})
                    != intent.model_dump(exclude={"created_at", "client_ref_id"}))
                or (outcome.proposal.intent is not None
                    and "client_ref_id" in outcome.proposal.intent.model_fields_set
                    and outcome.proposal.intent.client_ref_id != outcome.client_ref_id)):
            raise SubmissionRefused("intent differs from approved proposal")
        intent = intent.model_copy(update={
            "client_ref_id": outcome.client_ref_id, "signal_id": signal.signal_id,
        })
        wire_ref = intent.client_ref_id
        if self.mode is ExecutionMode.LIVE:
            settings = self.settings
            venue = getattr(submitter, "__self__", submitter)
            if (settings is None or not settings.is_live_trading
                    or settings.robinhood_account_number != approval.account
                    or not isinstance(venue, RobinhoodBroker)
                    or venue.account_number != approval.account):
                raise SubmissionRefused("unverified live account or authorisation")
            if not outcome.is_exit and (
                outcome.proposal.shadow or outcome.proposal.intent is None
                or not approval.live_capital or approval.live_capital <= 0
                or approval.live_capital > settings.effective_capital_limit
            ):
                raise SubmissionRefused("risk manager lacks matching live authorisation")
        else:
            if venue.account_id != approval.account or submitter != venue.send:
                raise SubmissionRefused("paper account or submitter mismatch")
            wire_ref = venue.order_payload(intent)["client_order_id"]

        if not outcome.is_exit:
            if (intent.order_type is not OrderType.LIMIT or not intent.limit_price
                    or intent.limit_price <= 0 or not approval.max_notional
                    or intent.quantity * intent.limit_price > approval.max_notional):
                raise SubmissionRefused("entry requires a limit within approved notional")
            if self.entries is None:
                raise SubmissionRefused("durable entry store required")
            window = approval.window
            if window is None:
                raise SubmissionRefused("missing entry approval window")
            window.check(intent.session)
            if self.mode is ExecutionMode.LIVE:
                _require_account_monitoring()
                try:
                    accounts = response_rows(venue.client.get_accounts(), "accounts")
                    if select_account(accounts, "0002", agentic=True) != approval.account:
                        raise SubmissionRefused("incorrect execution account")
                except Exception:
                    raise SubmissionRefused("live account verification failed") from None
            self._journal(outcome, "reserving entry intent")
            if outcome.journal_failed:
                raise SubmissionRefused("entry journal unavailable")
            if approval.decision != outcome._decision():
                raise SubmissionRefused("decision changed during journalling")
            window.check(intent.session)
            try:
                self.entries.reserve(approval.account, intent, wire_ref)
            except Exception:
                raise SubmissionRefused(
                    "entry reservation failed, duplicate or unresolved order"
                ) from None

            # Verification, logging or a contended SQLite write may use up
            # the last seconds of the quote budget. No awaits after this check.
            try:
                window.check(intent.session)
                if self.mode is ExecutionMode.LIVE:
                    _require_account_monitoring()
                    if (venue.account_number != approval.account
                            or self.settings is not settings or not settings.is_live_trading
                            or settings.robinhood_account_number != approval.account
                            or window.manager.trading_mode is not TradingMode.LIVE
                            or window.manager.live_capital_limit != approval.live_capital
                            or settings.effective_capital_limit < approval.live_capital):
                        raise SubmissionRefused("live authorisation changed")
                elif self.mode is not ExecutionMode.PAPER or venue.account_id != approval.account:
                    raise SubmissionRefused("paper authorisation changed")
            except Exception:
                self.entries.not_sent(approval.account, intent)
                raise

        outcome.submitted_intent = intent
        outcome.ledger.record(
            PipelineStage.ORDER_SUBMISSION,
            True,
            f"intent sent: {intent.side} {intent.quantity} {intent.symbol}",
            client_ref_id=outcome.client_ref_id,
        )
        if outcome.is_exit:
            self._journal(outcome, "intent recorded, sending")
        outcome.submission_state = "UNKNOWN"
        try:
            result = await submitter(intent)
            # The paper adapter copies the request id into its outer
            # envelope even when a 200 response has an empty/error body.
            ack = result.get("response") if self.mode is ExecutionMode.PAPER else result
            if (not isinstance(ack, dict) or ack.get("client_order_id") != wire_ref
                    or not ack.get("order_id") or ack.get("accepted") is not True
                    or ack.get("error") or ack.get("errors")
                    or (self.mode is ExecutionMode.LIVE
                        and ack.get("account_number") != approval.account)):
                raise ValueError("missing matching acknowledgement")
            if not outcome.is_exit:
                self.entries.acknowledge(approval.account, intent)
        except Exception as exc:
            outcome.submission_state = "UNKNOWN"
            self._journal(outcome, f"OUTCOME UNKNOWN: {type(exc).__name__}")
            raise SubmissionOutcomeUnknown(
                f"{intent.side} {intent.quantity} {intent.symbol} "
                f"(ref {outcome.client_ref_id}) left this process and failed "
                f"with {type(exc).__name__}. The order may or may not "
                "have reached the broker. Reconcile before any retry -- "
                "resending an accepted order buys the position twice."
            ) from None

        outcome.submission_state = "CONFIRMED"
        self._journal(outcome, "submitted")
        return result

    def _journal(self, outcome: PipelineOutcome, note: str) -> None:
        if self.journal is not None:
            try:
                self.journal(outcome, note)
            except Exception:
                # Observability must never trap existing risk or hide an unknown send.
                outcome.journal_failed = True
