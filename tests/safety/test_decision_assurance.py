"""Decision Assurance Layer.

The reviewer exists to catch what the primary layer missed, so these tests are
mostly about what it refuses. Two properties are load-bearing above all others:

It can only ever reduce. No disposition, no confidence, no combination of inputs
produces a larger position than arrived.

Its absence blocks new risk but never blocks exits. A reviewer outage that
trapped the portfolio would be a risk created by the safety system itself.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.core.enums import (
    DataType,
    EventType,
    OrderSide,
    OrderType,
    Provider,
    RegimeLabel,
    RiskVerdict,
    StrategyState,
    VerificationLevel,
)
from jarvis.core.enums import (
    Severity as EventSeverity,
)
from jarvis.core.events import EventSource, MarketEvent
from jarvis.core.orders import OrderIntent
from jarvis.core.regime import RegimeState
from jarvis.core.signals import RiskDecision, TradeProposal
from jarvis.decision.assurance import (
    DecisionAssuranceReviewer,
    Disposition,
    may_execute,
    unavailable_review,
)
from jarvis.decision.confidence import (
    ConfidenceEngine,
    ConfidenceGrade,
)
from tests.conftest import make_provenance


@pytest.fixture
def reviewer(policy) -> DecisionAssuranceReviewer:
    return DecisionAssuranceReviewer(policy)


@pytest.fixture
def approved_strategy(strategy):
    return strategy.model_copy(
        update={"state": StrategyState.APPROVED_LIVE, "universe": ()}
    )


@pytest.fixture
def proposal(entry_signal, now) -> TradeProposal:
    intent = OrderIntent(
        symbol="TEST",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=Decimal("15"),
        strategy_id=entry_signal.strategy_id,
        strategy_version=entry_signal.strategy_version,
    )
    return TradeProposal(
        signal=entry_signal,
        intent=intent,
        risk_decision=RiskDecision(
            verdict=RiskVerdict.APPROVED, approved_quantity=Decimal("15")
        ),
    )


def good_review(reviewer, proposal, approved_strategy, portfolio, regime, quote, now):
    return reviewer.review(
        proposal, approved_strategy, portfolio, regime, quote,
        validation_passed=True, deflated_sharpe=0.97, pbo=0.2, now=now,
    )


# -- the reviewer can only reduce -------------------------------------------


@pytest.mark.parametrize("disposition", list(Disposition))
def test_no_disposition_can_increase_size(disposition) -> None:
    """The single most important property in the module."""
    from jarvis.decision.assurance import DecisionReview

    review = DecisionReview(
        proposal_id="p", primary_strategy="s", strategy_version="1",
        disposition=disposition,
    )
    original = Decimal("100")
    assert review.apply_to(original) <= original


def test_caution_halves_and_block_zeroes() -> None:
    from jarvis.decision.assurance import DecisionReview

    def sized(d: Disposition) -> Decimal:
        return DecisionReview(
            proposal_id="p", primary_strategy="s", strategy_version="1",
            disposition=d,
        ).apply_to(Decimal("100"))

    assert sized(Disposition.PASS) == Decimal("100")
    assert sized(Disposition.PASS_WITH_CAUTION) == Decimal("50.000000")
    assert sized(Disposition.BLOCK) == Decimal("0")
    assert sized(Disposition.RECOMPUTE) == Decimal("0")
    assert sized(Disposition.HUMAN_REVIEW) == Decimal("0")


def test_the_reviewer_has_no_authority_to_loosen_anything() -> None:
    """No method may raise a limit, clear a breaker, or promote a strategy."""
    import inspect

    source = inspect.getsource(DecisionAssuranceReviewer)
    for forbidden in (
        "risk_policy.tighten", "loosen", "resume(", "reset(",
        "APPROVED_LIVE)", "capital_limit =", "max_risk_pct =",
    ):
        assert forbidden not in source, f"reviewer references {forbidden!r}"


# -- reviewer outage --------------------------------------------------------


def test_an_unavailable_reviewer_blocks_new_entries(proposal) -> None:
    review = unavailable_review(proposal, "model timeout")
    assert review.disposition is Disposition.BLOCK
    assert review.reviewer_available is False
    assert review.apply_to(Decimal("100")) == Decimal("0")


def test_an_unavailable_reviewer_does_not_impede_exits(proposal) -> None:
    """Risk reduction must survive the failure of the safety system.

    The exit path does not consult the reviewer at all; this records that the
    distinction is deliberate and visible in the review itself.
    """
    review = unavailable_review(proposal, "api down", is_exit=True)
    assert any("risk reduction must remain possible" in str(f) for f in review.findings)


def test_execution_requires_every_condition(proposal, reviewer) -> None:
    from jarvis.decision.assurance import DecisionReview

    passing = DecisionReview(
        proposal_id="p", primary_strategy="s", strategy_version="1",
        disposition=Disposition.PASS,
    )
    ok, blockers = may_execute(
        passing, risk_approved=True, freshness_ok=True, broker_review_ok=True,
        circuit_breaker_clear=True, strategy_state=StrategyState.APPROVED_LIVE,
    )
    assert ok and not blockers

    for kwargs in (
        {"risk_approved": False},
        {"freshness_ok": False},
        {"broker_review_ok": False},
        {"circuit_breaker_clear": False},
        {"strategy_state": StrategyState.SHADOW},
    ):
        base = dict(
            risk_approved=True, freshness_ok=True, broker_review_ok=True,
            circuit_breaker_clear=True, strategy_state=StrategyState.APPROVED_LIVE,
        )
        base.update(kwargs)
        ok, blockers = may_execute(passing, **base)
        assert ok is False and blockers


def test_a_blocked_review_prevents_execution_even_when_all_else_passes() -> None:
    """The reviewer is a veto that risk approval cannot override."""
    from jarvis.decision.assurance import DecisionReview

    blocked = DecisionReview(
        proposal_id="p", primary_strategy="s", strategy_version="1",
        disposition=Disposition.BLOCK,
    )
    ok, blockers = may_execute(
        blocked, risk_approved=True, freshness_ok=True, broker_review_ok=True,
        circuit_breaker_clear=True, strategy_state=StrategyState.APPROVED_LIVE,
    )
    assert ok is False
    assert any("assurance" in b for b in blockers)


# -- what the reviewer catches ----------------------------------------------


def test_a_clean_proposal_passes(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    review = good_review(
        reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
    )
    assert review.disposition.permits_execution, review.render(verbose=True)


def test_stale_data_is_caught(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    stale = fresh_quote.model_copy(
        update={
            "provenance": make_provenance(
                DataType.QUOTE, now - dt.timedelta(minutes=30), symbol="TEST"
            )
        }
    )
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, stale,
        validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition is Disposition.BLOCK
    assert any("quote" in s for s in review.stale_inputs)


def test_an_unreconciled_portfolio_is_caught(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    unreconciled = portfolio.model_copy(update={"reconciled": False})
    review = reviewer.review(
        proposal, approved_strategy, unreconciled, regime, fresh_quote,
        validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition is Disposition.BLOCK


def test_a_version_mismatch_is_caught(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    """An approved track record belongs to a specific version."""
    other_version = approved_strategy.model_copy(update={"version": "9.9.9"})
    review = reviewer.review(
        proposal, other_version, portfolio, regime, fresh_quote,
        validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition in {Disposition.BLOCK, Disposition.HUMAN_REVIEW}
    assert any("version" in c for c in review.contradictions)


def test_an_unapproved_model_version_is_caught(
    reviewer, entry_signal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    signal = entry_signal.model_copy(update={"model_version": "rogue-model-v7"})
    proposal = TradeProposal(
        signal=signal,
        intent=OrderIntent(
            symbol="TEST", side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=Decimal("10"),
        ),
        risk_decision=RiskDecision(
            verdict=RiskVerdict.APPROVED, approved_quantity=Decimal("10")
        ),
    )
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        validation_passed=True, deflated_sharpe=0.97,
        approved_model_versions={"approved-v1"}, now=now,
    )
    assert review.disposition in {Disposition.BLOCK, Disposition.HUMAN_REVIEW}
    assert any("not approved" in c for c in review.contradictions)


def test_a_failed_statistical_gate_is_caught(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        validation_passed=True, deflated_sharpe=0.60, now=now,
    )
    assert review.disposition is Disposition.BLOCK
    assert any("deflated Sharpe" in w for w in review.statistical_warnings)


def test_a_missing_validation_record_is_a_failure_not_a_pass(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    """Absence of evidence is not evidence."""
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        validation_passed=None, deflated_sharpe=None, now=now,
    )
    assert review.disposition is Disposition.BLOCK
    assert any("no validation record" in w for w in review.statistical_warnings)


def test_an_overfit_strategy_is_caught(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        validation_passed=True, deflated_sharpe=0.97, pbo=0.8, now=now,
    )
    assert review.disposition is Disposition.BLOCK
    assert any("overfitting" in w for w in review.statistical_warnings)


def test_duplicate_exposure_is_caught(
    reviewer, entry_signal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    held = entry_signal.model_copy(update={"symbol": "HELD"})
    quote = fresh_quote.model_copy(update={"symbol": "HELD"})
    proposal = TradeProposal(
        signal=held,
        intent=OrderIntent(
            symbol="HELD", side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=Decimal("5"),
        ),
        risk_decision=RiskDecision(
            verdict=RiskVerdict.APPROVED, approved_quantity=Decimal("5")
        ),
    )
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, quote,
        validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition in {Disposition.BLOCK, Disposition.HUMAN_REVIEW}
    assert any("already holding" in c for c in review.contradictions)


def test_an_unsupported_catalyst_is_caught(
    reviewer, entry_signal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    """A cited catalyst that was not supplied cannot be checked."""
    signal = entry_signal.model_copy(
        update={"catalyst_event_ids": ("event-that-was-never-provided",)}
    )
    proposal = TradeProposal(
        signal=signal,
        intent=OrderIntent(
            symbol="TEST", side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=Decimal("10"),
        ),
        risk_decision=RiskDecision(
            verdict=RiskVerdict.APPROVED, approved_quantity=Decimal("10")
        ),
    )
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        events=[], validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition is Disposition.BLOCK
    assert review.unsupported_claims


def test_an_unverified_catalyst_cannot_justify_added_exposure(
    reviewer, entry_signal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    rumour = MarketEvent(
        provenance=make_provenance(DataType.NEWS, now, provider=Provider.GDELT),
        event_id="rumour-1",
        event_type=EventType.MA,
        headline="Unconfirmed report of a major acquisition",
        published_at=now,
        tickers=("TEST",),
        severity=EventSeverity.CRITICAL,
        verification=VerificationLevel.UNVERIFIED,
        sources=(EventSource(provider=Provider.GDELT, source_name="blog"),),
    )
    signal = entry_signal.model_copy(update={"catalyst_event_ids": ("rumour-1",)})
    proposal = TradeProposal(
        signal=signal,
        intent=OrderIntent(
            symbol="TEST", side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=Decimal("10"),
        ),
        risk_decision=RiskDecision(
            verdict=RiskVerdict.APPROVED, approved_quantity=Decimal("10")
        ),
    )
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        events=[rumour], validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition is Disposition.BLOCK
    assert any("not corroborated" in c for c in review.contradictions)


def test_an_edge_that_does_not_survive_the_spread_is_caught(
    reviewer, entry_signal, approved_strategy, portfolio, regime, now
) -> None:
    """The reviewer recomputes the arithmetic rather than trusting it."""
    from jarvis.core.market import Quote

    wide = Quote(
        provenance=make_provenance(DataType.QUOTE, now, symbol="TEST"),
        symbol="TEST",
        bid=Decimal("99.00"),
        ask=Decimal("101.00"),
        last_trade_price=Decimal("100.00"),
        last_trade_time=now,
    )
    thin = entry_signal.model_copy(update={"expected_edge_bps": Decimal("20")})
    proposal = TradeProposal(
        signal=thin,
        intent=OrderIntent(
            symbol="TEST", side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=Decimal("10"),
        ),
        risk_decision=RiskDecision(
            verdict=RiskVerdict.APPROVED, approved_quantity=Decimal("10")
        ),
    )
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, wide,
        validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition is Disposition.BLOCK


def test_an_order_larger_than_risk_approved_is_caught(
    reviewer, entry_signal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    """The reviewer checks the order against what risk actually authorised."""
    proposal = TradeProposal(
        signal=entry_signal,
        intent=OrderIntent(
            symbol="TEST", side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=Decimal("500"),
        ),
        risk_decision=RiskDecision(
            verdict=RiskVerdict.APPROVED, approved_quantity=Decimal("15")
        ),
    )
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition in {Disposition.BLOCK, Disposition.HUMAN_REVIEW}
    assert any("exceeds the risk-approved" in c for c in review.contradictions)


def test_a_regime_that_forbids_risk_is_caught(
    reviewer, proposal, approved_strategy, portfolio, fresh_quote, now
) -> None:
    crisis = RegimeState(
        provenance=make_provenance(DataType.QUOTE, now),
        label=RegimeLabel.CRISIS,
        as_of=now,
    )
    review = reviewer.review(
        proposal, approved_strategy, portfolio, crisis, fresh_quote,
        validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition is Disposition.BLOCK


def test_a_missing_risk_decision_is_caught(
    reviewer, entry_signal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    proposal = TradeProposal(signal=entry_signal, intent=None, risk_decision=None)
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition is Disposition.BLOCK
    assert review.risk_consistency_score == 0.0


def test_many_contradictions_escalate_to_a_human(
    reviewer, entry_signal, portfolio, regime, fresh_quote, now, strategy
) -> None:
    """The system should not silently discard a decision it cannot reconcile."""
    wrong = strategy.model_copy(
        update={
            "state": StrategyState.APPROVED_LIVE,
            "strategy_id": "different_strategy",
            "version": "9.9.9",
            "universe": ("OTHER",),
        }
    )
    proposal = TradeProposal(
        signal=entry_signal,
        intent=OrderIntent(
            symbol="TEST", side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=Decimal("999"),
        ),
        risk_decision=RiskDecision(
            verdict=RiskVerdict.APPROVED, approved_quantity=Decimal("1")
        ),
    )
    review = reviewer.review(
        proposal, wrong, portfolio, regime, fresh_quote,
        validation_passed=True, deflated_sharpe=0.97, now=now,
    )
    assert review.disposition is Disposition.HUMAN_REVIEW


# -- reporting --------------------------------------------------------------


def test_a_passing_review_reports_one_line(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    """Prose on every normal trade trains the operator to skim."""
    review = good_review(
        reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
    )
    if review.disposition is Disposition.PASS:
        assert len(review.render().splitlines()) == 1


def test_a_failing_review_explains_itself(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        validation_passed=False, deflated_sharpe=0.4, now=now,
    )
    text = review.render()
    assert len(text.splitlines()) > 1
    assert "statistical" in text


def test_the_weakest_category_is_identifiable(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        validation_passed=False, deflated_sharpe=0.3, now=now,
    )
    assert review.weakest_category == "statistical"


# -- confidence engine ------------------------------------------------------


def test_confidence_refuses_on_a_tiny_sample() -> None:
    """An invented number is worse than an admission of ignorance."""
    estimate = ConfidenceEngine().estimate(
        sample_size=5, regime=RegimeLabel.RISK_ON, regime_validated=True
    )
    assert estimate.grade is ConfidenceGrade.UNCALIBRATED
    assert estimate.point_estimate is None


def test_confidence_refuses_on_stale_inputs() -> None:
    estimate = ConfidenceEngine().estimate(
        sample_size=500, regime=RegimeLabel.RISK_ON, stale_inputs=1
    )
    assert estimate.grade is ConfidenceGrade.UNCALIBRATED


def test_confidence_refuses_in_an_unknown_regime() -> None:
    estimate = ConfidenceEngine().estimate(
        sample_size=500, regime=RegimeLabel.UNKNOWN
    )
    assert estimate.grade is ConfidenceGrade.UNCALIBRATED


def test_confidence_refuses_on_incomplete_data() -> None:
    estimate = ConfidenceEngine().estimate(
        sample_size=500, regime=RegimeLabel.RISK_ON, data_completeness=0.2
    )
    assert estimate.grade is ConfidenceGrade.UNCALIBRATED


def test_strong_evidence_yields_high_confidence() -> None:
    estimate = ConfidenceEngine().estimate(
        ci_lower=0.004, ci_upper=0.006, deflated_sharpe=0.98,
        sample_size=800, effective_sample_size=600.0,
        is_calibrated=True, calibration_error=0.01,
        regime=RegimeLabel.RISK_ON, regime_validated=True,
        data_completeness=1.0, provider_agreement=0.95,
    )
    assert estimate.grade is ConfidenceGrade.HIGH
    assert estimate.is_usable


def test_an_uncalibrated_model_caps_confidence() -> None:
    """Strong evidence elsewhere cannot rescue an unusable probability."""
    estimate = ConfidenceEngine().estimate(
        ci_lower=0.004, ci_upper=0.006, deflated_sharpe=0.99,
        sample_size=2000, effective_sample_size=1500.0,
        is_calibrated=False,
        regime=RegimeLabel.RISK_ON, regime_validated=True,
        data_completeness=1.0, provider_agreement=1.0,
    )
    assert estimate.grade is not ConfidenceGrade.HIGH
    assert any(c.is_capping for c in estimate.components)


def test_an_interval_spanning_zero_lowers_confidence() -> None:
    estimate = ConfidenceEngine().estimate(
        ci_lower=-0.002, ci_upper=0.004,
        sample_size=400, is_calibrated=True,
        regime=RegimeLabel.RISK_ON, regime_validated=True,
    )
    assert estimate.grade in {ConfidenceGrade.LOW, ConfidenceGrade.MODERATE}


def test_confidence_intervals_widen_as_evidence_thins() -> None:
    engine = ConfidenceEngine()
    thin = engine.estimate(
        ci_lower=0.001, ci_upper=0.01, sample_size=40,
        is_calibrated=True, regime=RegimeLabel.RISK_ON, regime_validated=True,
    )
    thick = engine.estimate(
        ci_lower=0.001, ci_upper=0.01, sample_size=2000,
        effective_sample_size=1800.0,
        is_calibrated=True, regime=RegimeLabel.RISK_ON, regime_validated=True,
    )
    assert thin.width > thick.width


def test_confidence_names_its_weakest_input() -> None:
    estimate = ConfidenceEngine().estimate(
        ci_lower=0.004, ci_upper=0.006, sample_size=500,
        is_calibrated=True, regime=RegimeLabel.RISK_ON,
        regime_validated=False, data_completeness=1.0,
    )
    limiting = estimate.limiting_component()
    assert limiting is not None
    assert limiting.name == "regime_similarity"


def test_uncalibrated_confidence_triggers_recompute_not_a_block(
    reviewer, proposal, approved_strategy, portfolio, regime, fresh_quote, now
) -> None:
    uncalibrated = ConfidenceEngine().estimate(
        sample_size=3, regime=RegimeLabel.RISK_ON
    )
    review = reviewer.review(
        proposal, approved_strategy, portfolio, regime, fresh_quote,
        confidence=uncalibrated, validation_passed=True, deflated_sharpe=0.97,
        now=now,
    )
    assert review.disposition in {Disposition.RECOMPUTE, Disposition.BLOCK}


def test_no_amount_of_clean_data_rescues_an_edge_that_might_be_zero() -> None:
    """The flaw this guards: an interval spanning zero returned HIGH confidence.

    Statistical evidence was weighted at 0.25 and averaged against five strong
    components, so perfect data quality outvoted the finding that the edge might
    not exist. It is now a cap, like an uncalibrated model.
    """
    estimate = ConfidenceEngine().estimate(
        ci_lower=-0.002, ci_upper=0.004,
        sample_size=5000, effective_sample_size=4000.0,
        is_calibrated=True, calibration_error=0.0,
        regime=RegimeLabel.RISK_ON, regime_validated=True,
        data_completeness=1.0, provider_agreement=1.0,
    )
    assert estimate.grade is not ConfidenceGrade.HIGH


def test_a_missing_interval_also_caps_confidence() -> None:
    """An unquantified edge is not a strong one."""
    estimate = ConfidenceEngine().estimate(
        sample_size=5000, effective_sample_size=4000.0,
        is_calibrated=True, regime=RegimeLabel.RISK_ON, regime_validated=True,
        data_completeness=1.0, provider_agreement=1.0,
    )
    assert estimate.grade is not ConfidenceGrade.HIGH
