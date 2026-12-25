"""Conformal prediction.

The point of conformal prediction is a coverage guarantee, so the tests measure
coverage rather than inspecting interval widths. A single sample cannot validate
a coverage claim -- one draw at 90% nominal will land anywhere between 80% and
98% by luck -- so the guarantee tests average over many independent runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.statistics.conformal import (
    AdaptiveConformal,
    ClassificationConformal,
    ConformalInterval,
    SplitConformalRegressor,
    assess_coverage,
    blocked_calibration_split,
    conformal_quantile,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(3)


# -- the corrected quantile -------------------------------------------------


def test_the_quantile_refuses_a_level_it_cannot_certify() -> None:
    """18 points cannot support 95%. Infinity is the honest answer."""
    assert conformal_quantile(np.arange(18, dtype="float64"), alpha=0.05) == float("inf")


def test_the_certification_boundary_is_exact() -> None:
    """n >= (1 - alpha) / alpha. One point either side of the edge."""
    assert np.isfinite(conformal_quantile(np.arange(19, dtype="float64"), alpha=0.05))
    assert conformal_quantile(np.arange(18, dtype="float64"), alpha=0.05) == float("inf")
    assert np.isfinite(conformal_quantile(np.arange(9, dtype="float64"), alpha=0.10))
    assert conformal_quantile(np.arange(8, dtype="float64"), alpha=0.10) == float("inf")


def test_enough_points_certify_the_level() -> None:
    assert np.isfinite(conformal_quantile(np.arange(200, dtype="float64"), alpha=0.05))


def test_the_correction_is_conservative_not_the_plain_quantile() -> None:
    """The (n+1) correction must return at least the naive quantile."""
    scores = np.linspace(0, 1, 50)
    corrected = conformal_quantile(scores, alpha=0.1)
    assert corrected >= float(np.quantile(scores, 0.9))


def test_no_scores_yields_no_certification() -> None:
    assert conformal_quantile(np.array([]), alpha=0.1) == float("inf")


def test_a_tighter_level_needs_a_wider_quantile() -> None:
    scores = np.linspace(0, 1, 500)
    assert conformal_quantile(scores, 0.01) > conformal_quantile(scores, 0.20)


# -- the calibration split --------------------------------------------------


def test_calibration_always_comes_after_training() -> None:
    """A random split would leak the model's own residuals into the interval."""
    train, calibrate = blocked_calibration_split(1000, calibration_fraction=0.3)
    assert train.max() < calibrate.min()
    assert calibrate.size == 300


def test_a_gap_purges_the_boundary() -> None:
    train, calibrate = blocked_calibration_split(1000, calibration_fraction=0.3, gap=30)
    assert calibrate.min() - train.max() >= 30


def test_an_impossible_split_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot be split"):
        blocked_calibration_split(10, calibration_fraction=0.95, gap=50)


def test_a_nonsense_fraction_is_refused() -> None:
    with pytest.raises(ValueError, match="must be in"):
        blocked_calibration_split(100, calibration_fraction=1.5)


# -- the guarantee itself ---------------------------------------------------


def coverage_over_runs(alpha: float, n_runs: int = 200, n: int = 400) -> float:
    """Realised coverage of split conformal, averaged over independent draws."""
    covered = []
    for seed in range(n_runs):
        rng = np.random.default_rng(seed)
        truth = rng.normal(0, 1, n)
        predictions = truth + rng.normal(0, 0.5, n)
        split = n // 2
        model = SplitConformalRegressor(alpha=alpha).calibrate(
            predictions[:split], truth[:split]
        )
        intervals = model.intervals(predictions[split:])
        covered.append(
            np.mean(
                [iv.contains(v) for iv, v in zip(intervals, truth[split:], strict=True)]
            )
        )
    return float(np.mean(covered))


def test_split_conformal_delivers_its_nominal_coverage() -> None:
    """The central claim. Exchangeable data, so the guarantee should hold."""
    assert coverage_over_runs(alpha=0.1) == pytest.approx(0.90, abs=0.02)


def test_a_tighter_level_also_holds() -> None:
    assert coverage_over_runs(alpha=0.05) == pytest.approx(0.95, abs=0.02)


def test_conformal_never_under_covers_on_exchangeable_data() -> None:
    """The guarantee is one-sided: at least 1 - alpha, possibly more."""
    assert coverage_over_runs(alpha=0.2) >= 0.79


def test_a_hopeless_model_gets_wide_intervals_not_wrong_ones(rng) -> None:
    """Conformal does not require the model to be any good.

    A prediction of pure noise still gets valid coverage; it just pays for it in
    width. That property is the reason this is worth having.
    """
    truth = rng.normal(0, 1, 600)
    useless = rng.normal(0, 1, 600)  # no relationship at all
    model = SplitConformalRegressor(alpha=0.1).calibrate(useless[:300], truth[:300])
    intervals = model.intervals(useless[300:])
    report = assess_coverage(intervals, truth[300:])
    assert report.is_valid
    assert report.mean_width > 3.0


def test_a_better_model_earns_narrower_intervals(rng) -> None:
    truth = rng.normal(0, 1, 800)
    sharp = truth + rng.normal(0, 0.1, 800)
    blunt = truth + rng.normal(0, 1.5, 800)
    narrow = SplitConformalRegressor(alpha=0.1).calibrate(sharp[:400], truth[:400])
    wide = SplitConformalRegressor(alpha=0.1).calibrate(blunt[:400], truth[:400])
    assert narrow.interval(0.0).width < wide.interval(0.0).width


def test_calibrating_is_required_before_predicting() -> None:
    with pytest.raises(RuntimeError, match="calibrate"):
        SplitConformalRegressor().interval(0.5)


def test_mismatched_calibration_lengths_are_refused() -> None:
    with pytest.raises(ValueError, match="predictions for"):
        SplitConformalRegressor().calibrate(np.zeros(10), np.zeros(5))


def test_an_invalid_alpha_is_refused() -> None:
    with pytest.raises(ValueError, match="alpha must be in"):
        SplitConformalRegressor(alpha=0.0)


# -- normalised intervals ---------------------------------------------------


def test_normalised_intervals_widen_for_harder_observations(rng) -> None:
    """A constant band is wrong when volatility is not constant."""
    n = 800
    difficulty = rng.uniform(0.2, 3.0, n)
    truth = rng.normal(0, difficulty)
    predictions = np.zeros(n)
    model = SplitConformalRegressor(alpha=0.1, normalise=True).calibrate(
        predictions[:400], truth[:400], difficulty[:400]
    )
    easy = model.interval(0.0, difficulty=0.2)
    hard = model.interval(0.0, difficulty=3.0)
    assert hard.width > easy.width * 5


def test_normalised_coverage_still_holds(rng) -> None:
    n = 2000
    difficulty = rng.uniform(0.2, 3.0, n)
    truth = rng.normal(0, difficulty)
    predictions = np.zeros(n)
    model = SplitConformalRegressor(alpha=0.1, normalise=True).calibrate(
        predictions[:1000], truth[:1000], difficulty[:1000]
    )
    intervals = model.intervals(predictions[1000:], difficulty[1000:])
    assert assess_coverage(intervals, truth[1000:]).is_valid


def test_a_zero_difficulty_cannot_produce_an_infinite_score(rng) -> None:
    truth = rng.normal(0, 1, 200)
    model = SplitConformalRegressor(alpha=0.1, normalise=True).calibrate(
        np.zeros(200), truth, np.zeros(200)
    )
    assert np.isfinite(model.interval(0.0, difficulty=1.0).width)


# -- coverage reporting -----------------------------------------------------


def test_under_coverage_is_reported_not_hidden() -> None:
    """Intervals that miss are flagged, which is the only way anyone finds out."""
    intervals = [ConformalInterval(0.0, -0.1, 0.1, alpha=0.1) for _ in range(200)]
    actuals = np.full(200, 5.0)  # every one outside
    report = assess_coverage(intervals, actuals)
    assert report.realised == 0.0
    assert not report.is_valid
    assert report.shortfall == pytest.approx(0.9)
    assert any("exchangeability" in n for n in report.notes)


def test_constant_widths_are_called_out() -> None:
    intervals = [ConformalInterval(0.0, -3.0, 3.0, alpha=0.1) for _ in range(200)]
    report = assess_coverage(intervals, np.zeros(200))
    assert any("same width" in n for n in report.notes)


def test_too_few_observations_is_not_validity() -> None:
    """Ten covered points do not establish 90% coverage."""
    intervals = [ConformalInterval(0.0, -1.0, 1.0, alpha=0.1) for _ in range(10)]
    assert not assess_coverage(intervals, np.zeros(10)).is_valid


def test_a_length_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="intervals for"):
        assess_coverage([ConformalInterval(0, -1, 1, 0.1)], np.zeros(5))


# -- adaptive conformal -----------------------------------------------------


def test_adaptive_conformal_holds_coverage_under_a_regime_break(rng) -> None:
    """The reason it exists.

    Volatility triples halfway through. Plain split conformal calibrated on the
    calm period under-covers badly in the storm; the adaptive version widens.
    """
    calm = rng.normal(0, 1, 1500)
    storm = rng.normal(0, 3, 1500)
    truth = np.concatenate([calm, storm])
    predictions = np.zeros(truth.size)

    fixed = SplitConformalRegressor(alpha=0.1).calibrate(
        predictions[:1500], truth[:1500]
    )
    fixed_report = assess_coverage(fixed.intervals(predictions[1500:]), truth[1500:])

    adaptive = AdaptiveConformal(alpha=0.1, gamma=0.02)
    adaptive_intervals = adaptive.run(predictions, truth)
    adaptive_report = assess_coverage(adaptive_intervals[1500:], truth[1500:])

    assert not fixed_report.is_valid  # the failure being corrected
    assert adaptive_report.realised > fixed_report.realised


def test_adaptive_long_run_error_rate_approaches_the_target(rng) -> None:
    truth = rng.normal(0, 1, 4000)
    adaptive = AdaptiveConformal(alpha=0.1, gamma=0.01)
    adaptive.run(np.zeros(truth.size), truth)
    assert adaptive.realised_error_rate == pytest.approx(0.1, abs=0.04)


def test_a_violation_widens_the_next_interval() -> None:
    """The feedback direction. Getting this backwards would be catastrophic."""
    adaptive = AdaptiveConformal(alpha=0.1, gamma=0.05)
    for value in np.linspace(-1, 1, 60):
        adaptive.update(0.0, float(value))
    before = adaptive.working_alpha
    adaptive.update(0.0, 500.0)  # a large miss
    assert adaptive.working_alpha < before  # lower alpha means a wider interval


def test_the_working_level_cannot_run_off_the_end() -> None:
    """Pinned at a boundary, adaptation could never recover."""
    adaptive = AdaptiveConformal(alpha=0.1, gamma=0.5)
    for _ in range(200):
        adaptive.update(0.0, 0.0)  # always covered, pushes alpha up
    assert 0.0 < adaptive.working_alpha < 1.0


def test_the_first_interval_is_infinite_not_invented() -> None:
    """With no residuals yet there is nothing to build an interval from."""
    assert AdaptiveConformal().interval(0.0).is_infinite


def test_the_alpha_path_records_the_adaptation(rng) -> None:
    adaptive = AdaptiveConformal(alpha=0.1, gamma=0.02)
    adaptive.run(np.zeros(500), rng.normal(0, 1, 500))
    assert adaptive.alpha_path.size == 500
    assert np.std(adaptive.alpha_path) > 0


def test_adaptive_reports_the_promised_level_not_the_working_one() -> None:
    """Coverage must be judged against the claim that was made, not the
    working level the algorithm happens to have drifted to."""
    adaptive = AdaptiveConformal(alpha=0.1, gamma=0.05)
    for value in np.linspace(-1, 1, 60):
        adaptive.update(0.0, float(value))
    for step in range(30):
        # Each miss is strictly larger than every residual seen so far, so it
        # genuinely falls outside and registers as a violation.
        adaptive.update(0.0, 50.0 + step)
    assert adaptive.working_alpha != adaptive.target_alpha
    assert adaptive.interval(0.0).alpha == 0.1


# -- classification sets ----------------------------------------------------


def test_a_confident_model_produces_decisive_sets(rng) -> None:
    n = 2000
    labels = (rng.random(n) < 0.5).astype(int)
    # Well separated: the model is genuinely confident and should commit.
    probabilities = np.where(labels == 1, rng.uniform(0.9, 0.99, n), rng.uniform(0.01, 0.1, n))
    model = ClassificationConformal(alpha=0.1).calibrate(
        probabilities[:1000], labels[:1000]
    )
    summary = model.summarise(model.predict_sets(probabilities[1000:]))
    assert summary["decisive_rate"] > 0.9


def test_a_useless_model_abstains_rather_than_guessing(rng) -> None:
    """The property that matters for trading.

    Given no information the model must return {0, 1} -- 'I do not know' -- not
    a coin flip presented as a decision.
    """
    n = 2000
    labels = (rng.random(n) < 0.5).astype(int)
    probabilities = rng.uniform(0.45, 0.55, n)  # no signal whatsoever
    model = ClassificationConformal(alpha=0.05).calibrate(
        probabilities[:1000], labels[:1000]
    )
    summary = model.summarise(model.predict_sets(probabilities[1000:]))
    assert summary["abstention_rate"] > 0.8


def test_classification_sets_cover_the_true_label(rng) -> None:
    n = 3000
    labels = (rng.random(n) < 0.5).astype(int)
    probabilities = np.clip(
        np.where(labels == 1, 0.65, 0.35) + rng.normal(0, 0.15, n), 0.01, 0.99
    )
    model = ClassificationConformal(alpha=0.1).calibrate(
        probabilities[:1500], labels[:1500]
    )
    sets = model.predict_sets(probabilities[1500:])
    covered = np.mean(
        [int(y) in s for s, y in zip(sets, labels[1500:], strict=True)]
    )
    assert covered >= 0.88


def test_class_conditional_covers_the_minority_class(rng) -> None:
    """Pooled calibration meets its overall target by neglecting the rare class.

    This universe is 44.5% positive, so the distinction is not academic.
    """
    n = 4000
    labels = (rng.random(n) < 0.12).astype(int)  # heavily imbalanced
    probabilities = np.clip(
        np.where(labels == 1, 0.55, 0.30) + rng.normal(0, 0.18, n), 0.01, 0.99
    )
    split = n // 2

    def minority_coverage(class_conditional: bool) -> float:
        model = ClassificationConformal(
            alpha=0.1, class_conditional=class_conditional
        ).calibrate(probabilities[:split], labels[:split])
        sets = model.predict_sets(probabilities[split:])
        truth = labels[split:]
        rare = [s for s, y in zip(sets, truth, strict=True) if y == 1]
        return float(np.mean([1 in s for s in rare]))

    assert minority_coverage(True) >= minority_coverage(False)
    assert minority_coverage(True) >= 0.85


def test_an_absent_class_certifies_nothing(rng) -> None:
    """Inventing a threshold from the other class would be a fabricated claim."""
    probabilities = rng.uniform(0, 1, 100)
    model = ClassificationConformal(alpha=0.1).calibrate(
        probabilities, np.zeros(100, dtype=int)
    )
    assert model._thresholds[1] == float("inf")


def test_the_margin_score_also_produces_valid_sets(rng) -> None:
    n = 2000
    labels = (rng.random(n) < 0.5).astype(int)
    probabilities = np.clip(
        np.where(labels == 1, 0.7, 0.3) + rng.normal(0, 0.15, n), 0.01, 0.99
    )
    model = ClassificationConformal(alpha=0.1, score="margin").calibrate(
        probabilities[:1000], labels[:1000]
    )
    sets = model.predict_sets(probabilities[1000:])
    covered = np.mean([int(y) in s for s, y in zip(sets, labels[1000:], strict=True)])
    assert covered >= 0.88


def test_a_two_column_matrix_is_accepted(rng) -> None:
    """sklearn's predict_proba shape must work without reshaping at the call site."""
    n = 600
    labels = (rng.random(n) < 0.5).astype(int)
    p1 = np.clip(np.where(labels == 1, 0.7, 0.3) + rng.normal(0, 0.1, n), 0.01, 0.99)
    matrix = np.column_stack([1 - p1, p1])
    model = ClassificationConformal(alpha=0.1).calibrate(matrix[:300], labels[:300])
    assert len(model.predict_sets(matrix[300:])) == 300


def test_calibrating_is_required_before_predicting_sets() -> None:
    with pytest.raises(RuntimeError, match="calibrate"):
        ClassificationConformal().predict_set(0.5)


def test_a_probability_label_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="probability rows for"):
        ClassificationConformal().calibrate(np.zeros(10), np.zeros(5))


def test_summarising_nothing_is_not_an_error() -> None:
    assert ClassificationConformal().summarise([]) == {"n": 0}
