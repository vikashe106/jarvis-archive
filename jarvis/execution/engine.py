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
from typing import Any

from jarvis.core.clock import utc_now
from jarvis.core.enums import StrategyState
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
    #: Orders go to a verified Webull PAPER account and nowhere else. See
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
            passed=signal.direction is not None,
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
            reason=f"deployable {deployable}",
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
            passed=position is not None,
            reason="exit signal" if position else "no position to exit",
        ):
            return outcome

        assert position is not None
        sellable = position.sellable_quantity
        price = quote.effective_price
        outcome.final_quantity = sellable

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
        if not self._record(
            outcome,
            PipelineStage.RISK_MANAGER,
            passed=True,
            reason="risk reduction is always permitted",
        ):
            return outcome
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
        journal: Callable[[PipelineOutcome, str], None] | None = None,
    ) -> None:
        self.mode = mode
        self.journal = journal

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
            # broker can satisfy it by growing an attribute.
            from jarvis.providers.broker.webull_paper import WebullPaperBroker

            venue = getattr(submitter, "__self__", None)
            if not (isinstance(venue, WebullPaperBroker) and venue.is_paper_venue is True):
                self._journal(outcome, "paper mode: submitter is not a paper venue")
                raise SubmissionRefused(
                    "paper mode may only submit to a verified WebullPaperBroker"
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
        if intent.quantity > approved:
            # The last place a size could be inflated between approval and the
            # wire, so it is checked here rather than trusted upstream.
            self._journal(outcome, "quantity exceeds approval")
            raise SubmissionRefused(
                f"intent quantity {intent.quantity} exceeds approved "
                f"{approved}"
            )

        # Record the INTENT before the order leaves the process. Recording
        # after the await -- which this did until it was challenged in review --
        # means a timeout or a crash between broker acceptance and the write
        # leaves an order in the market with no local trace. The next run then
        # sees no record, submits again, and buys the position twice.
        #
        # Written first, the worst case is a recorded intent whose outcome is
        # unknown, which is recoverable by reconciliation. That is a strictly
        # better failure.
        outcome.submitted_intent = intent
        outcome.ledger.record(
            PipelineStage.ORDER_SUBMISSION,
            True,
            f"intent sent: {intent.side} {intent.quantity} {intent.symbol}",
            client_ref_id=outcome.client_ref_id,
        )
        self._journal(outcome, "intent recorded, sending")

        try:
            result = await submitter(intent)
        except Exception as exc:
            outcome.submission_state = "UNKNOWN"
            self._journal(outcome, f"OUTCOME UNKNOWN: {type(exc).__name__}")
            raise SubmissionOutcomeUnknown(
                f"{intent.side} {intent.quantity} {intent.symbol} "
                f"(ref {outcome.client_ref_id}) left this process and failed "
                f"with {type(exc).__name__}: {exc}. The order may or may not "
                "have reached the broker. Reconcile before any retry -- "
                "resending an accepted order buys the position twice."
            ) from exc

        outcome.submission_state = "CONFIRMED"
        self._journal(outcome, "submitted")
        return result

    def _journal(self, outcome: PipelineOutcome, note: str) -> None:
        if self.journal is not None:
            self.journal(outcome, note)
