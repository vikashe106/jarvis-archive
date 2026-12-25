"""Strategy report card and admission standard.

The card exists to stop a strategy being presented by its best evidence, so
these tests are mostly about what it refuses to let through.
"""

from __future__ import annotations

import pytest

from jarvis.core.enums import RegimeLabel, StrategyState
from jarvis.research.report_card import (
    CATEGORY_NAMES,
    Grade,
    Verdict,
    build_report_card,
    state_for_verdict,
)


def excellent(**overrides):
    """A strategy that passes everything, as a baseline to break."""
    kwargs = dict(
        strategy_id="test_strategy",
        strategy_version="1.0.0",
        economic_rationale=(
            "Cross-sectional momentum persists because investors underreact to "
            "gradual information diffusion across a broad universe."
        ),
        universe="1,232-symbol point-in-time sample",
        sample_period="2016-01-04 to 2026-08-31",
        n_trades=453,
        effective_sample_size=180.0,
        net_expectancy_bps=45.0,
        net_expectancy_ci=(12.0, 78.0),
        net_alpha=0.22,
        sharpe=0.92,
        sharpe_ci=(0.4, 1.4),
        max_drawdown=-0.30,
        deflated_sharpe=0.97,
        pbo=0.10,
        risk_of_ruin=0.02,
        cost_sensitivity_survives=True,
        parameter_stability=0.8,
        regime_results={RegimeLabel.RISK_ON: 0.3, RegimeLabel.CHOPPY: 0.05},
        concentration={"top_1_share": 0.15, "top_5_share": 0.40},
        placebo_p_value=0.01,
        look_ahead_audited=True,
        survivorship_audited=True,
        accounting_reconciled=True,
        shadow_days=30,
        shadow_trades=25,
        shadow_expectancy_bps=30.0,
        execution_feasible=True,
    )
    kwargs.update(overrides)
    return build_report_card(**kwargs)


# -- the happy path ---------------------------------------------------------


def test_a_fully_evidenced_strategy_may_be_promoted() -> None:
    card = excellent()
    assert card.verdict is Verdict.APPROVED_LIVE, card.render()
    assert card.may_promote


def test_every_category_always_appears() -> None:
    """A missing category is indistinguishable from one never run."""
    names = {c.name for c in excellent().categories}
    assert names == set(CATEGORY_NAMES)


# -- refusals ---------------------------------------------------------------


def test_an_unassessed_category_prevents_promotion() -> None:
    """Absence of evidence is not evidence."""
    card = excellent(deflated_sharpe=None)
    assert card.verdict is not Verdict.APPROVED_LIVE
    assert card.verdict is Verdict.INSUFFICIENT_EVIDENCE


def test_a_failed_critical_category_rejects_outright() -> None:
    card = excellent(deflated_sharpe=0.60)
    assert card.verdict is Verdict.REJECTED
    assert any(c.name == "Multiple-testing" for c in card.failing_categories)


def test_a_confidence_interval_including_zero_fails() -> None:
    card = excellent(net_expectancy_ci=(-5.0, 60.0))
    assert card.verdict is Verdict.REJECTED


def test_a_tiny_edge_fails_economic_significance() -> None:
    """Statistically real and economically worthless are compatible."""
    card = excellent(net_expectancy_bps=3.0, net_expectancy_ci=(1.0, 5.0))
    assert card.verdict is Verdict.REJECTED
    assert any(c.name == "Economic significance" for c in card.failing_categories)


def test_too_few_trades_fails() -> None:
    card = excellent(n_trades=12)
    assert card.verdict is Verdict.REJECTED


def test_an_unexplained_edge_fails() -> None:
    """A pattern nobody can explain stops working without warning."""
    card = excellent(economic_rationale="it works")
    assert card.verdict is Verdict.REJECTED
    assert any(c.name == "Economic rationale" for c in card.failing_categories)


def test_failing_the_placebo_rejects() -> None:
    card = excellent(placebo_p_value=0.4)
    assert card.verdict is Verdict.REJECTED


def test_high_risk_of_ruin_rejects() -> None:
    card = excellent(risk_of_ruin=0.4)
    assert card.verdict is Verdict.REJECTED
    assert any(c.name == "Monte Carlo" for c in card.failing_categories)


def test_profit_from_a_handful_of_names_rejects() -> None:
    card = excellent(concentration={"top_1_share": 0.5, "top_5_share": 0.95})
    assert card.verdict is Verdict.REJECTED


def test_an_unaudited_look_ahead_check_blocks_promotion() -> None:
    card = excellent(look_ahead_audited=None)
    assert card.verdict is not Verdict.APPROVED_LIVE


def test_a_failed_look_ahead_audit_rejects() -> None:
    card = excellent(look_ahead_audited=False)
    assert card.verdict is Verdict.REJECTED


def test_fragile_parameters_reject() -> None:
    card = excellent(parameter_stability=0.2)
    assert card.verdict is Verdict.REJECTED


def test_an_edge_that_dies_on_costs_rejects() -> None:
    card = excellent(cost_sensitivity_survives=False)
    assert card.verdict is Verdict.REJECTED


# -- shadow gating ----------------------------------------------------------


def test_everything_but_shadow_yields_shadow_not_live() -> None:
    """A validated strategy earns forward testing, not capital."""
    card = excellent(shadow_days=0, shadow_trades=0)
    assert card.verdict is Verdict.SHADOW
    assert not card.may_promote


def test_negative_shadow_performance_rejects() -> None:
    card = excellent(shadow_expectancy_bps=-20.0)
    assert card.verdict is Verdict.REJECTED


# -- reporting --------------------------------------------------------------


def test_the_card_reports_failures_explicitly() -> None:
    text = excellent(deflated_sharpe=0.5).render()
    assert "REJECTED" in text
    assert "blocked by:" in text
    assert "Multiple-testing" in text


def test_the_card_shows_every_category_not_just_the_good_ones() -> None:
    """The manoeuvre this prevents: presenting only the flattering evidence."""
    text = excellent(placebo_p_value=0.4).render()
    for name in CATEGORY_NAMES:
        assert name in text


def test_intervals_and_uncertainty_are_reported() -> None:
    text = excellent().render()
    assert "CI" in text
    assert "deflated Sharpe" in text
    assert "risk of ruin" in text


def test_an_unknown_category_is_rejected() -> None:
    card = excellent()
    with pytest.raises(ValueError, match="unknown report-card category"):
        card.grade("Vibes", Grade.PASS)


# -- verdict mapping --------------------------------------------------------


@pytest.mark.parametrize(
    "verdict,state",
    [
        (Verdict.REJECTED, StrategyState.REJECTED),
        (Verdict.INSUFFICIENT_EVIDENCE, StrategyState.RESEARCH),
        (Verdict.SHADOW, StrategyState.SHADOW),
        (Verdict.APPROVED_LIVE, StrategyState.APPROVED_LIVE),
    ],
)
def test_verdicts_map_to_lifecycle_states(verdict, state) -> None:
    assert state_for_verdict(verdict) is state


def test_promotion_still_requires_a_human(strategy) -> None:
    """The card authorises; it does not perform the transition."""
    from jarvis.core.strategy import StrategyTransitionError

    shadow = strategy.model_copy(update={"state": StrategyState.SHADOW})
    assert excellent().may_promote is True
    with pytest.raises(StrategyTransitionError):
        shadow.transition_to(StrategyState.APPROVED_LIVE, actor="system")


def test_a_gap_elsewhere_still_means_insufficient_evidence() -> None:
    """Only shadow trading gets the benefit of the doubt.

    Shadow is excluded from the unassessed check because a strategy fresh out
    of research necessarily has not shadow-traded. Any other missing category
    is a genuine gap and sends the strategy back to research.
    """
    card = excellent(shadow_days=0, shadow_trades=0, parameter_stability=None)
    assert card.verdict is Verdict.INSUFFICIENT_EVIDENCE
