"""Ensembles and model disagreement.

The tests that matter are the refusals: an ensemble of near-identical members
must be called redundant, and an ensemble that beats only the *average* member
must not be called an improvement. Beating the average is most of what averaging
does.
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.research.ensembles import (
    ABSTAIN_DISAGREEMENT,
    REDUNDANT_CORRELATION,
    EnsemblePrediction,
    combine,
    disagreement,
    evaluate_ensemble,
    member_correlation,
    predict_one,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(23)


# -- combination ------------------------------------------------------------


def test_the_mean_is_the_mean() -> None:
    members = np.array([[0.2, 0.8], [0.4, 0.6]])
    assert np.allclose(combine(members, "mean"), [0.3, 0.7])


def test_the_median_resists_one_broken_member() -> None:
    """A tree extrapolating past its training range does exactly this."""
    members = np.array([[0.6], [0.62], [0.58], [99.0]])
    assert combine(members, "median")[0] == pytest.approx(0.61)
    assert combine(members, "mean")[0] > 20


def test_the_trimmed_mean_drops_the_extremes() -> None:
    members = np.array([[0.0], [0.5], [0.6], [100.0]])
    assert combine(members, "trimmed_mean")[0] == pytest.approx(0.55)


def test_trimming_two_members_would_leave_nothing() -> None:
    members = np.array([[0.2], [0.8]])
    assert combine(members, "trimmed_mean")[0] == pytest.approx(0.5)


def test_rank_combination_ignores_scale() -> None:
    """The right choice when members are calibrated differently.

    Both members rank the observations identically; only their levels differ, so
    a rank combination must treat them as agreeing completely.
    """
    members = np.array([[0.01, 0.02, 0.03], [0.90, 0.95, 0.99]])
    combined = combine(members, "rank_mean")
    assert list(np.argsort(combined)) == [0, 1, 2]
    assert combined[0] == pytest.approx(0.0)
    assert combined[-1] == pytest.approx(1.0)


def test_voting_counts_sides_not_magnitudes() -> None:
    members = np.array([[0.51], [0.99], [0.10]])
    assert combine(members, "vote")[0] == pytest.approx(2 / 3)


def test_an_empty_ensemble_is_refused() -> None:
    with pytest.raises(ValueError, match="no members"):
        combine(np.empty((0, 5)))


def test_a_one_dimensional_input_is_refused() -> None:
    """Ambiguous: one member or one observation? Guessing would be silent."""
    with pytest.raises(ValueError, match="expected"):
        combine(np.array([0.1, 0.2, 0.3]))


def test_an_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown combination method"):
        combine(np.array([[0.5]]), "telepathy")


# -- disagreement -----------------------------------------------------------


def test_unanimous_members_disagree_about_nothing() -> None:
    members = np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2]])
    assert np.allclose(disagreement(members), [0.0, 0.0])


def test_maximally_split_members_score_near_one() -> None:
    members = np.array([[0.0], [1.0]])
    assert disagreement(members)[0] == pytest.approx(1.0)


def test_one_model_cannot_disagree_with_itself() -> None:
    """Reporting zero here would be false confidence, not agreement."""
    assert np.isnan(disagreement(np.array([[0.7, 0.3]]))).all()


def test_disagreement_is_per_observation() -> None:
    members = np.array([[0.5, 0.0], [0.5, 1.0]])
    spread = disagreement(members)
    assert spread[0] == pytest.approx(0.0)
    assert spread[1] == pytest.approx(1.0)


# -- correlation and redundancy ---------------------------------------------


def test_identical_members_correlate_perfectly(rng) -> None:
    row = rng.normal(0, 1, 200)
    assert member_correlation(np.vstack([row, row])) == pytest.approx(1.0)


def test_independent_members_correlate_around_zero(rng) -> None:
    members = rng.normal(0, 1, (4, 500))
    assert abs(member_correlation(members)) < 0.15


def test_a_constant_member_is_excluded_rather_than_counted_as_zero(rng) -> None:
    """Counting it as uncorrelated would flatter the ensemble's diversity."""
    row = rng.normal(0, 1, 200)
    with_constant = np.vstack([row, row, np.full(200, 0.5)])
    assert member_correlation(with_constant) == pytest.approx(1.0)


def test_one_member_has_no_correlation_to_report() -> None:
    assert np.isnan(member_correlation(np.array([[0.1, 0.2, 0.3]])))


def test_redundant_members_are_called_redundant(rng) -> None:
    """Six models that learned the same thing are one model with extra steps."""
    base = rng.random(400)
    y = (base > 0.5).astype(float)
    members = {
        f"m{i}": np.clip(base + rng.normal(0, 0.005, 400), 0, 1) for i in range(4)
    }
    report = evaluate_ensemble(members, y)
    assert report.correlation > REDUNDANT_CORRELATION
    assert report.is_redundant
    assert not report.is_worth_it
    assert "REDUNDANT" in report.verdict()


# -- the adoption bar -------------------------------------------------------


def test_beating_the_average_member_is_not_enough(rng) -> None:
    """The central refusal.

    One strong member and two weak ones: the ensemble will beat the mean member
    almost by construction, and that is not a reason to adopt it.
    """
    n = 800
    y = (rng.random(n) < 0.5).astype(float)
    strong = np.clip(np.where(y == 1, 0.85, 0.15) + rng.normal(0, 0.08, n), 0, 1)
    weak1 = rng.random(n)
    weak2 = rng.random(n)

    report = evaluate_ensemble({"strong": strong, "weak1": weak1, "weak2": weak2}, y)
    assert report.ensemble_score > report.mean_member_score
    assert not report.beats_best_member
    assert not report.is_worth_it
    assert "NOT WORTH IT" in report.verdict()


def test_the_verdict_names_the_member_to_use_instead(rng) -> None:
    n = 800
    y = (rng.random(n) < 0.5).astype(float)
    strong = np.clip(np.where(y == 1, 0.9, 0.1) + rng.normal(0, 0.05, n), 0, 1)
    report = evaluate_ensemble({"strong": strong, "noise": rng.random(n)}, y)
    assert "strong" in report.verdict()


def test_genuinely_diverse_members_can_be_worth_combining(rng) -> None:
    """The positive case; without it the refusals prove only pessimism.

    Each member sees a different, independently informative view of the label,
    so averaging really does cancel independent errors.
    """
    n = 3000
    y = (rng.random(n) < 0.5).astype(float)
    members = {}
    for i in range(4):
        noisy = np.where(y == 1, 0.6, 0.4) + rng.normal(0, 0.30, n)
        members[f"view{i}"] = np.clip(noisy, 0, 1)

    report = evaluate_ensemble(members, y)
    assert not report.is_redundant
    assert report.beats_best_member
    assert report.is_worth_it


def test_a_thin_margin_is_flagged_even_when_it_wins(rng) -> None:
    """Half a point of AUC is inside fold noise on any realistic sample."""
    n = 4000
    y = (rng.random(n) < 0.5).astype(float)
    a = np.clip(np.where(y == 1, 0.55, 0.45) + rng.normal(0, 0.28, n), 0, 1)
    b = np.clip(np.where(y == 1, 0.55, 0.45) + rng.normal(0, 0.285, n), 0, 1)
    report = evaluate_ensemble({"a": a, "b": b}, y)
    if report.beats_best_member and report.ensemble_score - max(
        report.member_scores.values()
    ) < 0.005:
        assert any("fold noise" in n for n in report.notes)


def test_a_single_member_is_not_an_ensemble(rng) -> None:
    n = 300
    y = (rng.random(n) < 0.5).astype(float)
    report = evaluate_ensemble({"only": rng.random(n)}, y)
    assert any("not an ensemble" in n for n in report.notes)


def test_no_members_does_not_crash() -> None:
    report = evaluate_ensemble({}, np.array([1.0, 0.0]))
    assert report.best_member is None
    assert "UNASSESSABLE" in report.verdict()


def test_a_length_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="observations for"):
        evaluate_ensemble({"a": np.zeros(10)}, np.zeros(5))


def test_the_report_renders_every_member(rng) -> None:
    n = 400
    y = (rng.random(n) < 0.5).astype(float)
    text = evaluate_ensemble(
        {"alpha": rng.random(n), "beta": rng.random(n)}, y
    ).render()
    assert "alpha" in text and "beta" in text and "VERDICT" in text


# -- disagreement as information --------------------------------------------


def test_a_split_ensemble_abstains_rather_than_averaging(rng) -> None:
    """The failure this exists to prevent.

    0.5 from unanimous members and 0.5 from members at 0.1 and 0.9 are not the
    same claim, and a combined point estimate hides the difference.
    """
    split = predict_one({"a": 0.95, "b": 0.45})
    agreed = predict_one({"a": 0.72, "b": 0.68})
    # Identical combined value, entirely different claims.
    assert split.value == pytest.approx(agreed.value, abs=0.01)
    assert split.should_abstain
    assert not agreed.should_abstain


def test_unanimity_is_about_direction_not_magnitude() -> None:
    prediction = predict_one({"a": 0.55, "b": 0.95})
    assert prediction.is_unanimous_direction


def test_members_on_opposite_sides_are_not_unanimous() -> None:
    assert not predict_one({"a": 0.49, "b": 0.51}).is_unanimous_direction


def test_crossing_the_boundary_forces_abstention() -> None:
    """Even a tiny split is a split: the models disagree about the decision."""
    assert predict_one({"a": 0.499, "b": 0.501}).should_abstain


def test_agreement_cannot_manufacture_confidence() -> None:
    """The multiplier is bounded at 1. Models agreeing is not new evidence."""
    unanimous = EnsemblePrediction(
        value=0.8, disagreement=0.0, member_values=(0.8, 0.8, 0.8)
    )
    assert unanimous.confidence_multiplier == 1.0


def test_disagreement_reduces_the_multiplier() -> None:
    split = EnsemblePrediction(
        value=0.5, disagreement=0.8, member_values=(0.1, 0.9)
    )
    assert split.confidence_multiplier == pytest.approx(0.2)


def test_undefined_disagreement_yields_no_confidence() -> None:
    """A lone model gets no credit for agreeing with itself."""
    lone = EnsemblePrediction(
        value=0.9, disagreement=float("nan"), member_values=(0.9,)
    )
    assert lone.confidence_multiplier == 0.0
    assert lone.should_abstain


def test_the_abstention_threshold_is_where_it_says_it_is() -> None:
    just_under = EnsemblePrediction(
        value=0.8,
        disagreement=ABSTAIN_DISAGREEMENT - 0.01,
        member_values=(0.75, 0.85),
    )
    just_over = EnsemblePrediction(
        value=0.8,
        disagreement=ABSTAIN_DISAGREEMENT + 0.01,
        member_values=(0.75, 0.85),
    )
    assert not just_under.should_abstain
    assert just_over.should_abstain


def test_the_abstention_rate_is_reported(rng) -> None:
    n = 600
    y = (rng.random(n) < 0.5).astype(float)
    report = evaluate_ensemble(
        {"a": rng.random(n), "b": rng.random(n)}, y
    )
    # Two independent random members split constantly.
    assert report.abstention_rate > 0.5
