"""Decision Assurance: the independent reviewer.

The primary layer answers "what does the evidence suggest we should do?". This
one answers a different and deliberately hostile question: "is that decision
actually supported by the evidence, internally consistent, statistically
credible, current, risk-aware and executable?"

It is a critic and a veto, not a second trader. The asymmetry is structural
rather than advisory:

*It can only ever reduce.* There is no code path by which a review raises a
position size, loosens a limit, clears a breaker, promotes a strategy, or
creates a proposal. `apply_to` returns a size that is mathematically incapable
of exceeding what arrived. Tests assert this against every disposition.

*It is not shown only the conclusion.* Anchoring on a confident summary is the
main way a second opinion becomes an echo, so the reviewer receives the
underlying features, provenance, portfolio state, regime, validation history and
strategy status, and recomputes what it can rather than accepting it.

*Its absence blocks new risk but never blocks exits.* A reviewer that has
crashed cannot approve anything, so entries stop. Applying the same rule to
exits would trap the portfolio in exactly the conditions that broke the
reviewer. That asymmetry -- increasing risk requires healthy systems, reducing
risk does not -- is the single most important property in this module.

An LLM may contribute to the qualitative checks. It may never contribute an
approval: language-model output can lower a disposition or add a warning, and
the arithmetic gates remain deterministic Python.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum as _StrEnum

from jarvis.core.clock import utc_now
from jarvis.core.enums import StrategyState, StrEnum
from jarvis.core.events import MarketEvent
from jarvis.core.market import Quote
from jarvis.core.portfolio import PortfolioState
from jarvis.core.regime import RegimeState
from jarvis.core.signals import TradeProposal
from jarvis.core.strategy import StrategyDefinition
from jarvis.decision.confidence import ConfidenceEstimate, ConfidenceGrade
from jarvis.risk.policy import RiskPolicy

ZERO = Decimal("0")


class Disposition(StrEnum):
    """What the reviewer concluded. Ordered by severity."""

    PASS = "PASS"
    PASS_WITH_CAUTION = "PASS_WITH_CAUTION"
    RECOMPUTE = "RECOMPUTE"
    BLOCK = "BLOCK"
    HUMAN_REVIEW = "HUMAN_REVIEW"

    @property
    def permits_execution(self) -> bool:
        return self in {Disposition.PASS, Disposition.PASS_WITH_CAUTION}

    @property
    def severity(self) -> int:
        return {
            Disposition.PASS: 0,
            Disposition.PASS_WITH_CAUTION: 1,
            Disposition.RECOMPUTE: 2,
            Disposition.BLOCK: 3,
            Disposition.HUMAN_REVIEW: 4,
        }[self]


class Severity(_StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class Finding:
    """One thing the reviewer noticed."""

    category: str
    severity: Severity
    message: str

    def __str__(self) -> str:
        return f"[{self.severity.value}] {self.category}: {self.message}"


@dataclass
class DecisionReview:
    """The reviewer's structured verdict."""

    proposal_id: str
    primary_strategy: str
    strategy_version: str
    model_version: str | None = None
    reviewed_at: dt.datetime = field(default_factory=utc_now)

    # Category scores in [0, 1]. None means the category could not be assessed,
    # which is treated as a failure rather than a pass.
    evidence_quality: float | None = None
    data_freshness_score: float | None = None
    thesis_consistency_score: float | None = None
    statistical_credibility_score: float | None = None
    portfolio_fit_score: float | None = None
    execution_quality_score: float | None = None
    risk_consistency_score: float | None = None

    contradictions: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    stale_inputs: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    concentration_warnings: list[str] = field(default_factory=list)
    statistical_warnings: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    confidence: ConfidenceEstimate | None = None
    disposition: Disposition = Disposition.BLOCK
    reviewer_available: bool = True

    def add(self, category: str, severity: Severity, message: str) -> None:
        self.findings.append(Finding(category, severity, message))

    @property
    def critical_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.CRITICAL]

    @property
    def scores(self) -> dict[str, float | None]:
        return {
            "evidence": self.evidence_quality,
            "freshness": self.data_freshness_score,
            "thesis": self.thesis_consistency_score,
            "statistical": self.statistical_credibility_score,
            "portfolio": self.portfolio_fit_score,
            "execution": self.execution_quality_score,
            "risk": self.risk_consistency_score,
        }

    @property
    def weakest_category(self) -> str | None:
        scored = {k: v for k, v in self.scores.items() if v is not None}
        return min(scored, key=scored.get) if scored else None

    def apply_to(self, approved_quantity: Decimal) -> Decimal:
        """The size after review. Can only shrink, never grow.

        The caution multiplier is fixed here rather than chosen per decision,
        because a reviewer that picks its own reduction is sizing positions --
        which is precisely what it is not permitted to do.
        """
        if not self.disposition.permits_execution:
            return ZERO
        if self.disposition is Disposition.PASS_WITH_CAUTION:
            return (approved_quantity * Decimal("0.5")).quantize(Decimal("0.000001"))
        return approved_quantity

    def render(self, verbose: bool = False) -> str:
        """Minimum information needed to understand the verdict.

        A passing trade gets one line. Prose on every normal decision trains the
        operator to skim, and then the one review that mattered is skimmed too.
        """
        head = (
            f"{self.disposition} {self.primary_strategy}@{self.strategy_version}"
        )
        if self.disposition is Disposition.PASS and not verbose:
            return head

        lines = [head]
        for name, score in self.scores.items():
            if score is None:
                lines.append(f"  {name:<12} NOT ASSESSED")
            elif score < 0.6 or verbose:
                lines.append(f"  {name:<12} {score:.2f}")
        for finding in self.findings:
            if finding.severity is not Severity.INFO or verbose:
                lines.append(f"  {finding}")
        if self.confidence is not None and (
            verbose or self.confidence.grade is not ConfidenceGrade.HIGH
        ):
            lines.append(f"  {self.confidence.render().splitlines()[0]}")
        return "\n".join(lines)


# Thresholds a category must clear. Stated as constants so a change is visible
# in a diff rather than buried in a conditional.
MIN_CATEGORY_SCORE = 0.60
CAUTION_CATEGORY_SCORE = 0.75


class DecisionAssuranceReviewer:
    """Independently reviews a proposal against the evidence behind it."""

    def __init__(self, policy: RiskPolicy) -> None:
        self.policy = policy

    # -- the entry point ---------------------------------------------------

    def review(
        self,
        proposal: TradeProposal,
        strategy: StrategyDefinition,
        portfolio: PortfolioState,
        regime: RegimeState,
        quote: Quote | None = None,
        *,
        events: list[MarketEvent] | None = None,
        confidence: ConfidenceEstimate | None = None,
        validation_passed: bool | None = None,
        deflated_sharpe: float | None = None,
        pbo: float | None = None,
        approved_model_versions: set[str] | None = None,
        now: dt.datetime | None = None,
    ) -> DecisionReview:
        now = now or utc_now()
        signal = proposal.signal
        review = DecisionReview(
            proposal_id=proposal.proposal_id,
            primary_strategy=signal.strategy_id,
            strategy_version=signal.strategy_version,
            model_version=signal.model_version,
            reviewed_at=now,
            confidence=confidence,
        )

        self._check_evidence(review, signal, events or [])
        self._check_freshness(review, portfolio, regime, quote, now)
        self._check_thesis(review, signal, strategy)
        self._check_statistics(
            review, strategy, validation_passed, deflated_sharpe, pbo,
            approved_model_versions,
        )
        self._check_portfolio(review, proposal, portfolio)
        self._check_execution(review, proposal, quote)
        self._check_risk(review, proposal, strategy, regime)

        review.disposition = self._decide(review)
        return review

    # -- categories --------------------------------------------------------

    def _check_evidence(
        self, review: DecisionReview, signal, events: list[MarketEvent]
    ) -> None:
        """Do the cited facts support the conclusion?"""
        score = 1.0

        if signal.catalyst_event_ids:
            cited = {e.event_id for e in events}
            missing = [e for e in signal.catalyst_event_ids if e not in cited]
            if missing:
                review.unsupported_claims.append(
                    f"{len(missing)} cited catalyst(s) were not supplied for review"
                )
                review.add(
                    "evidence", Severity.CRITICAL,
                    "catalyst cited but not provided; the claim cannot be checked",
                )
                score -= 0.5

            for event in events:
                if event.event_id not in signal.catalyst_event_ids:
                    continue
                if (signal.symbol not in event.tickers
                        or not event.published_at <= event.ingested_at <= review.reviewed_at
                        or event.provenance.retrieval_time > review.reviewed_at
                        or not event.sources
                        or any(src.seen_at > review.reviewed_at or (src.published_at and src.published_at > src.seen_at)
                               for src in event.sources)):
                    review.add("evidence", Severity.CRITICAL, "catalyst identity, source or timing mismatch")
                    score -= 0.5
                if not event.may_increase_exposure():
                    review.contradictions.append(
                        f"catalyst {event.headline[:60]!r} is "
                        f"{event.verification} at severity {event.severity}; "
                        "not corroborated enough to add exposure"
                    )
                    review.add(
                        "evidence", Severity.CRITICAL,
                        "catalyst is unverified for its severity",
                    )
                    score -= 0.4
                if event.novelty_score < Decimal("0.3"):
                    review.add(
                        "evidence", Severity.WARNING,
                        "catalyst is not novel; likely already in the price",
                    )
                    score -= 0.15

        if signal.expected_edge_bps is None:
            review.missing_information.append("no expected edge stated")
            review.add("evidence", Severity.CRITICAL, "no quantified edge")
            score -= 0.5
        if signal.expected_downside_bps is None and signal.exit_plan is None:
            review.missing_information.append("no quantified downside")
            score -= 0.3

        review.evidence_quality = max(0.0, min(1.0, score))

    def _check_freshness(
        self,
        review: DecisionReview,
        portfolio: PortfolioState,
        regime: RegimeState,
        quote: Quote | None,
        now: dt.datetime,
    ) -> None:
        """Is anything being presented as current that is not?"""
        score = 1.0
        limits = self.policy.freshness

        portfolio_age = portfolio.provenance.age(now).total_seconds()
        if portfolio_age > limits.max_portfolio_age_seconds:
            review.stale_inputs.append(
                f"portfolio {portfolio_age:.0f}s old "
                f"(limit {limits.max_portfolio_age_seconds}s)"
            )
            review.add("freshness", Severity.CRITICAL, "portfolio state is stale")
            score -= 0.5
        if not portfolio.reconciled:
            review.add(
                "freshness", Severity.CRITICAL,
                "portfolio has not been reconciled with the broker",
            )
            score -= 0.5

        if quote is not None:
            quote_age = quote.provenance.age(now).total_seconds()
            if quote_age > limits.max_quote_age_seconds:
                review.stale_inputs.append(
                    f"quote {quote_age:.0f}s old "
                    f"(limit {limits.max_quote_age_seconds}s)"
                )
                review.add("freshness", Severity.CRITICAL, "quote is stale")
                score -= 0.5
        else:
            review.missing_information.append("no quote supplied for review")
            score -= 0.3

        regime_age = regime.provenance.age(now).total_seconds()
        if regime_age > limits.max_regime_age_seconds:
            review.stale_inputs.append(f"regime {regime_age:.0f}s old")
            review.add("freshness", Severity.WARNING, "regime read is stale")
            score -= 0.2

        review.data_freshness_score = max(0.0, min(1.0, score))

    def _check_thesis(
        self, review: DecisionReview, signal, strategy: StrategyDefinition
    ) -> None:
        """Does the trade actually follow the strategy that generated it?"""
        score = 1.0

        if signal.strategy_id != strategy.strategy_id:
            review.contradictions.append(
                f"signal claims strategy {signal.strategy_id} but was reviewed "
                f"against {strategy.strategy_id}"
            )
            review.add("thesis", Severity.CRITICAL, "strategy identity mismatch")
            score -= 0.6
        if signal.strategy_version != strategy.version:
            review.contradictions.append(
                f"signal version {signal.strategy_version} does not match the "
                f"registered {strategy.version}"
            )
            review.add(
                "thesis", Severity.CRITICAL,
                "version mismatch; the approved track record belongs to a "
                "different version",
            )
            score -= 0.5

        if strategy.universe and signal.symbol not in strategy.universe:
            review.contradictions.append(
                f"{signal.symbol} is outside the strategy's declared universe"
            )
            review.add("thesis", Severity.CRITICAL, "symbol outside universe")
            score -= 0.5

        plan = signal.exit_plan
        if plan is not None and plan.stop_price is not None and signal.reference_price:
            stop_distance = abs(signal.reference_price - plan.stop_price)
            if signal.reference_price > 0:
                stop_pct = stop_distance / signal.reference_price
                # A stop so wide it can only be hit by a thesis-breaking move is
                # not risk control; a stop so tight it triggers on noise is not
                # a thesis.
                if stop_pct > Decimal("0.25"):
                    review.add(
                        "thesis", Severity.WARNING,
                        f"stop is {stop_pct:.0%} away; too wide to invalidate "
                        "the thesis meaningfully",
                    )
                    score -= 0.2
                elif stop_pct < Decimal("0.01"):
                    review.add(
                        "thesis", Severity.WARNING,
                        f"stop is {stop_pct:.1%} away; likely to trigger on "
                        "noise rather than on invalidation",
                    )
                    score -= 0.2

        if strategy.holding_horizon and signal.horizon:
            ratio = signal.horizon / strategy.holding_horizon
            if ratio > 3 or ratio < Decimal("0.33"):
                review.contradictions.append(
                    f"signal horizon {signal.horizon} does not match the "
                    f"strategy's {strategy.holding_horizon}"
                )
                score -= 0.25

        review.thesis_consistency_score = max(0.0, min(1.0, score))

    def _check_statistics(
        self,
        review: DecisionReview,
        strategy: StrategyDefinition,
        validation_passed: bool | None,
        deflated_sharpe: float | None,
        pbo: float | None,
        approved_model_versions: set[str] | None,
    ) -> None:
        """Is this strategy actually validated?"""
        score = 1.0

        if validation_passed is None:
            review.statistical_warnings.append("no validation record supplied")
            review.add(
                "statistical", Severity.CRITICAL,
                "strategy has no validation record; absence of evidence is not "
                "evidence",
            )
            score -= 0.6
        elif not validation_passed:
            review.statistical_warnings.append("validation did not pass")
            review.add("statistical", Severity.CRITICAL, "validation failed")
            score -= 0.7

        if deflated_sharpe is None:
            review.statistical_warnings.append("deflated Sharpe not computed")
            score -= 0.2
        elif deflated_sharpe < 0.95:
            review.statistical_warnings.append(
                f"deflated Sharpe {deflated_sharpe:.3f} below 0.95; the result "
                "is not distinguishable from the best of N tries"
            )
            review.add("statistical", Severity.CRITICAL, "fails deflated Sharpe")
            score -= 0.5

        if pbo is not None and pbo > 0.5:
            review.statistical_warnings.append(
                f"probability of backtest overfitting {pbo:.2f} exceeds 0.5"
            )
            review.add("statistical", Severity.CRITICAL, "likely overfit")
            score -= 0.4

        if strategy.frozen_test is None:
            review.statistical_warnings.append("no frozen out-of-sample result")
            score -= 0.3

        unapproved_model = (
            approved_model_versions is not None
            and review.model_version is not None
            and review.model_version not in approved_model_versions
        )
        if unapproved_model:
            review.contradictions.append(
                f"model version {review.model_version} is not approved"
            )
            review.add(
                "statistical", Severity.CRITICAL,
                "unapproved model version produced this signal",
            )
            score -= 0.6

        review.statistical_credibility_score = max(0.0, min(1.0, score))

    def _check_portfolio(
        self, review: DecisionReview, proposal: TradeProposal, portfolio: PortfolioState
    ) -> None:
        """Does this duplicate exposure or concentrate the book?"""
        score = 1.0
        symbol = proposal.symbol

        if portfolio.has_position(symbol):
            review.contradictions.append(f"already holding {symbol}")
            review.add(
                "portfolio", Severity.CRITICAL,
                "proposal duplicates an existing position",
            )
            score -= 0.6

        intent = proposal.intent
        if intent is not None and portfolio.total_value > ZERO:
            notional = intent.notional_estimate(proposal.signal.reference_price)
            if notional is not None:
                weight = notional / portfolio.total_value
                if weight > self.policy.per_trade.max_position_pct:
                    review.concentration_warnings.append(
                        f"{symbol} would be {weight:.1%} of the account, above "
                        f"the {self.policy.per_trade.max_position_pct:.1%} limit"
                    )
                    review.add(
                        "portfolio", Severity.CRITICAL, "position too concentrated"
                    )
                    score -= 0.5

        open_positions = len([p for p in portfolio.positions if p.quantity != ZERO])
        if open_positions >= self.policy.portfolio.max_open_positions:
            review.concentration_warnings.append(
                f"already at {open_positions} open positions"
            )
            score -= 0.4

        sectors = portfolio.exposure_by("sector")
        if portfolio.total_value > ZERO and sectors:
            for sector, value in sectors.items():
                if sector == "unknown":
                    continue
                share = value / portfolio.total_value
                if share > self.policy.portfolio.max_sector_pct:
                    review.concentration_warnings.append(
                        f"sector {sector} is already {share:.0%} of the book"
                    )
                    score -= 0.2
                    break

        review.portfolio_fit_score = max(0.0, min(1.0, score))

    def _check_execution(
        self, review: DecisionReview, proposal: TradeProposal, quote: Quote | None
    ) -> None:
        """Does the edge survive execution?"""
        score = 1.0
        signal = proposal.signal

        if quote is None:
            review.missing_information.append("no quote; execution cannot be assessed")
            review.execution_quality_score = None
            return

        spread_bps = quote.spread_bps
        if spread_bps is None:
            review.add("execution", Severity.CRITICAL, "no two-sided market")
            score -= 0.6
        else:
            if spread_bps > self.policy.liquidity.max_spread_bps:
                review.add(
                    "execution", Severity.CRITICAL,
                    f"spread {spread_bps:.0f}bps exceeds the "
                    f"{self.policy.liquidity.max_spread_bps:.0f}bps limit",
                )
                score -= 0.6
            if signal.expected_edge_bps is not None:
                # Independent recomputation: the reviewer does not accept the
                # primary layer's net-edge arithmetic, it redoes it.
                round_trip = spread_bps * self.policy.costs.slippage_spread_fraction * 2
                net = signal.expected_edge_bps - round_trip
                if net <= 0:
                    review.contradictions.append(
                        f"edge {signal.expected_edge_bps:.0f}bps does not survive "
                        f"{round_trip:.0f}bps of round-trip spread cost"
                    )
                    review.add(
                        "execution", Severity.CRITICAL, "edge negative after costs"
                    )
                    score -= 0.7
                elif net < self.policy.per_trade.min_expected_edge_bps:
                    review.add(
                        "execution", Severity.WARNING,
                        f"net edge {net:.0f}bps is thin against the "
                        f"{self.policy.per_trade.min_expected_edge_bps:.0f}bps "
                        "minimum",
                    )
                    score -= 0.3

        if quote.is_crossed:
            review.add("execution", Severity.CRITICAL, "book is crossed")
            score -= 0.6

        # Has price run away from the signal?
        price = quote.effective_price
        if price is not None and signal.reference_price:
            drift = abs(price - signal.reference_price) / signal.reference_price
            if drift > Decimal("0.02"):
                review.contradictions.append(
                    f"price moved {drift:.1%} since the signal was generated"
                )
                review.add(
                    "execution", Severity.CRITICAL,
                    "price has moved materially since signal generation",
                )
                score -= 0.5
            elif drift > Decimal("0.01"):
                review.add(
                    "execution", Severity.WARNING,
                    f"price moved {drift:.1%} since signal generation",
                )
                score -= 0.2

        review.execution_quality_score = max(0.0, min(1.0, score))

    def _check_risk(
        self,
        review: DecisionReview,
        proposal: TradeProposal,
        strategy: StrategyDefinition,
        regime: RegimeState,
    ) -> None:
        """Does the risk decision hold up?

        The reviewer does not re-derive the RiskManager's verdict -- that would
        duplicate authority. It checks the proposal is *consistent* with having
        been approved, and that nothing about the regime or strategy status
        contradicts it.
        """
        score = 1.0
        decision = proposal.risk_decision

        if decision is None:
            review.add(
                "risk", Severity.CRITICAL,
                "no risk decision attached; the proposal has not been risk-checked",
            )
            review.risk_consistency_score = 0.0
            return
        if not decision.is_approved:
            review.add("risk", Severity.CRITICAL, "risk manager rejected this")
            review.risk_consistency_score = 0.0
            return

        if strategy.state is not StrategyState.APPROVED_LIVE:
            review.contradictions.append(
                f"strategy is {strategy.state}, not APPROVED_LIVE"
            )
            review.add("risk", Severity.CRITICAL, "strategy not approved for live")
            score -= 0.7

        if not regime.permits_new_risk:
            review.contradictions.append(
                f"regime {regime.label} does not permit new risk"
            )
            review.add("risk", Severity.CRITICAL, "regime forbids new exposure")
            score -= 0.6
        elif not strategy.permits_regime(regime.label):
            review.contradictions.append(
                f"strategy is not validated in regime {regime.label}"
            )
            review.add("risk", Severity.CRITICAL, "regime outside validated set")
            score -= 0.6

        if decision.approved_quantity is None or decision.approved_quantity <= ZERO:
            review.add("risk", Severity.CRITICAL, "approved quantity is not positive")
            score -= 0.7

        intent = proposal.intent
        if (
            intent is not None
            and intent.quantity is not None
            and decision.approved_quantity is not None
            and intent.quantity > decision.approved_quantity
        ):
            review.contradictions.append(
                f"order quantity {intent.quantity} exceeds the risk-approved "
                f"{decision.approved_quantity}"
            )
            review.add(
                "risk", Severity.CRITICAL,
                "order is larger than what risk approved",
            )
            score -= 0.8

        review.risk_consistency_score = max(0.0, min(1.0, score))

    # -- the verdict -------------------------------------------------------

    def _decide(self, review: DecisionReview) -> Disposition:
        """Combine categories into a disposition.

        An unassessed category is a failure, not a pass. The reviewer exists to
        catch what the primary layer missed, and "I could not check" is exactly
        the state in which something is most likely to have been missed.
        """
        if any(v is None for v in review.scores.values()):
            unassessed = [k for k, v in review.scores.items() if v is None]
            review.add(
                "review", Severity.CRITICAL,
                f"could not assess: {', '.join(unassessed)}",
            )
            return Disposition.BLOCK

        if review.critical_findings:
            # Several contradictions between the proposal and the record is the
            # case where a human should look, rather than the system silently
            # discarding a decision it cannot reconcile.
            if len(review.contradictions) >= 3:
                return Disposition.HUMAN_REVIEW
            return Disposition.BLOCK

        if review.confidence is not None:
            if review.confidence.grade is ConfidenceGrade.UNCALIBRATED:
                review.add(
                    "review", Severity.WARNING,
                    "confidence is uncalibrated; recompute with better inputs",
                )
                return Disposition.RECOMPUTE
            if review.confidence.grade is ConfidenceGrade.LOW:
                return Disposition.PASS_WITH_CAUTION

        scores = [v for v in review.scores.values() if v is not None]
        if min(scores) < MIN_CATEGORY_SCORE:
            return Disposition.BLOCK
        if min(scores) < CAUTION_CATEGORY_SCORE or review.concentration_warnings:
            return Disposition.PASS_WITH_CAUTION
        return Disposition.PASS


def unavailable_review(
    proposal: TradeProposal, reason: str, *, is_exit: bool = False
) -> DecisionReview:
    """The verdict when the reviewer itself could not run.

    Blocks new entries, because an approval that was never produced is not an
    approval. Exits are not routed through here at all -- deterministic
    protective logic must keep working when everything else is broken, and a
    reviewer outage that trapped the portfolio would be a risk *created* by the
    safety system.
    """
    review = DecisionReview(
        proposal_id=proposal.proposal_id,
        primary_strategy=proposal.signal.strategy_id,
        strategy_version=proposal.signal.strategy_version,
        reviewer_available=False,
        disposition=Disposition.BLOCK,
    )
    review.add("review", Severity.CRITICAL, f"reviewer unavailable: {reason}")
    review.missing_information.append("decision assurance did not run")
    if is_exit:
        review.add(
            "review", Severity.INFO,
            "exits do not require assurance; risk reduction must remain possible",
        )
    return review


def may_execute(
    review: DecisionReview,
    *,
    risk_approved: bool,
    freshness_ok: bool,
    broker_review_ok: bool,
    circuit_breaker_clear: bool,
    strategy_state: StrategyState,
) -> tuple[bool, list[str]]:
    """The full conjunction required for a live autonomous entry.

    Every condition is necessary and the reviewer is only one of them. It cannot
    substitute for the RiskManager, and the RiskManager cannot substitute for
    it.
    """
    blockers: list[str] = []
    if strategy_state is not StrategyState.APPROVED_LIVE:
        blockers.append(f"strategy is {strategy_state}, not APPROVED_LIVE")
    if not risk_approved:
        blockers.append("risk manager did not approve")
    if not review.disposition.permits_execution:
        blockers.append(f"decision assurance returned {review.disposition}")
    if not freshness_ok:
        blockers.append("data freshness check failed")
    if not broker_review_ok:
        blockers.append("broker pre-trade review failed")
    if not circuit_breaker_clear:
        blockers.append("a circuit breaker is active")
    return (not blockers), blockers
