"""The statistics package, checked against synthetic data with known answers.

Every test constructs data whose correct answer is known by construction. That
is the only way to tell a working implementation from a plausible one -- and a
plausible-but-wrong statistic is worse than none, because it gets believed.
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis import statistics as st
from jarvis.statistics.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    assess,
    calibration_line,
    log_loss,
    reliability_bins,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)


def ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, 1)
    return x


# -- bootstrap --------------------------------------------------------------


def test_bootstrap_interval_has_correct_coverage() -> None:
    """A 95% interval must contain the truth about 95% of the time.

    Tested across many draws rather than one. A single sample proves nothing
    about an interval: seed 7 alone produces a sample mean 3.3 sigma from the
    truth, and a test built on it would fail a correct implementation.
    """
    truth, covered, trials = 0.5, 0, 200
    for seed in range(trials):
        gen = np.random.default_rng(1000 + seed)
        x = gen.normal(truth, 1.0, 400)
        result = st.bootstrap_statistic(
            x, st.mean_statistic, n_resamples=200, seed=seed
        )
        covered += result.lower < truth < result.upper
    coverage = covered / trials
    assert 0.88 <= coverage <= 0.99, f"coverage {coverage:.2%}, expected ~95%"


def test_bootstrap_rarely_claims_an_edge_in_noise() -> None:
    """The failure that matters: claiming an edge where none exists.

    A 95% interval excludes zero about 5% of the time under the null by
    construction, so the property to test is the rate, not any single draw.
    """
    false_positives, trials = 0, 200
    for seed in range(trials):
        gen = np.random.default_rng(5000 + seed)
        x = gen.normal(0.0, 0.01, 400)
        result = st.bootstrap_statistic(
            x, st.mean_statistic, n_resamples=200, seed=seed
        )
        false_positives += result.excludes_zero
    rate = false_positives / trials
    assert rate <= 0.12, f"false positive rate {rate:.2%}, expected ~5%"


def test_bootstrap_detects_a_real_edge(rng) -> None:
    x = rng.normal(0.003, 0.005, 800)
    result = st.bootstrap_statistic(x, st.mean_statistic, n_resamples=500)
    assert result.excludes_zero is True
    assert result.lower > 0


def test_block_bootstrap_gives_wider_intervals_on_dependent_data(rng) -> None:
    """An IID bootstrap resamples the dependence away and lies about precision."""
    x = ar1(1000, 0.85, rng)
    iid = st.bootstrap_statistic(x, st.mean_statistic, method="iid", n_resamples=400)
    block = st.bootstrap_statistic(
        x, st.mean_statistic, method="stationary", n_resamples=400
    )
    assert block.width > iid.width


def test_optimal_block_length_grows_with_dependence(rng) -> None:
    from jarvis.statistics.bootstrap import optimal_block_length

    independent = optimal_block_length(rng.normal(0, 1, 1000))
    dependent = optimal_block_length(ar1(1000, 0.9, rng))
    assert dependent > independent


def test_bootstrap_is_reproducible(rng) -> None:
    x = rng.normal(0.001, 0.01, 500)
    a = st.bootstrap_statistic(x, st.mean_statistic, n_resamples=200, seed=11)
    b = st.bootstrap_statistic(x, st.mean_statistic, n_resamples=200, seed=11)
    assert (a.lower, a.upper) == (b.lower, b.upper)


@pytest.mark.parametrize("interval", ["percentile", "basic", "bca"])
def test_every_interval_method_brackets_the_estimate(rng, interval: str) -> None:
    x = rng.normal(0.002, 0.01, 500)
    result = st.bootstrap_statistic(
        x, st.mean_statistic, n_resamples=400, interval=interval
    )
    assert result.lower <= result.point_estimate <= result.upper


def test_bootstrap_refuses_a_tiny_sample() -> None:
    with pytest.raises(ValueError, match="at least 8"):
        st.bootstrap_statistic(np.array([0.1, 0.2]), st.mean_statistic)


def test_statistics_helpers_are_correct() -> None:
    x = np.array([0.1, -0.05, 0.2, -0.1, 0.05])
    assert st.win_rate_statistic(x) == pytest.approx(0.6)
    assert st.profit_factor_statistic(x) == pytest.approx(0.35 / 0.15)
    assert st.max_drawdown_statistic(x) < 0


# -- effective sample size --------------------------------------------------


def test_dependence_reduces_effective_sample_size(rng) -> None:
    """Ten thousand overlapping observations are not ten thousand observations."""
    independent = st.effective_sample_size(rng.normal(0, 1, 2000))
    dependent = st.effective_sample_size(ar1(2000, 0.8, rng))
    assert dependent < independent / 3


def test_independent_data_keeps_most_of_its_sample(rng) -> None:
    n = 2000
    assert st.effective_sample_size(rng.normal(0, 1, n)) > n * 0.7


def test_overlapping_labels_divide_the_sample() -> None:
    assert st.overlapping_effective_size(1000, 5) == pytest.approx(200.0)
    assert st.overlapping_effective_size(1000, 1) == pytest.approx(1000.0)


# -- significance -----------------------------------------------------------


def test_hac_standard_errors_exceed_iid_on_autocorrelated_data(rng) -> None:
    """The IID error is too small, which biases every test toward finding an edge."""
    x = ar1(1000, 0.8, rng)
    iid = st.mean_significance(x, method="iid")
    hac = st.mean_significance(x, method="newey_west")
    assert hac.standard_error > iid.standard_error * 1.5


def test_significance_reports_effect_and_interval_not_just_a_p_value(rng) -> None:
    result = st.mean_significance(rng.normal(0.002, 0.01, 500))
    assert result.effect_size != 0
    assert result.ci_lower < result.effect_size < result.ci_upper
    assert "effect" in result.render()


def test_noise_is_rarely_significant() -> None:
    """Under the null, p<=0.05 happens about 5% of the time by definition."""
    significant, trials = 0, 200
    for seed in range(trials):
        gen = np.random.default_rng(9000 + seed)
        result = st.mean_significance(gen.normal(0.0, 0.01, 500))
        significant += result.p_value <= 0.05
    rate = significant / trials
    assert rate <= 0.12, f"false positive rate {rate:.2%}, expected ~5%"


def test_a_strong_edge_is_significant(rng) -> None:
    result = st.mean_significance(rng.normal(0.005, 0.005, 500))
    assert result.p_value < 0.01


def test_information_loss_is_reported(rng) -> None:
    result = st.mean_significance(ar1(1000, 0.8, rng))
    assert result.information_loss > 0.5


# -- economic significance --------------------------------------------------


def test_a_tiny_but_significant_edge_is_still_rejected() -> None:
    """Statistical and economic significance are different claims."""
    ok, reason = st.economic_significance(2.0, cost_bps=1.0, min_edge_bps=15.0)
    assert ok is False
    assert "below the" in reason


def test_an_edge_destroyed_by_costs_is_rejected() -> None:
    ok, reason = st.economic_significance(10.0, cost_bps=12.0)
    assert ok is False
    assert "does not survive" in reason


def test_a_large_edge_passes() -> None:
    ok, _ = st.economic_significance(60.0, cost_bps=20.0, min_edge_bps=15.0)
    assert ok is True


# -- multiple testing -------------------------------------------------------


def test_corrections_are_ordered_by_conservatism() -> None:
    p = [0.001, 0.01, 0.02, 0.03, 0.04, 0.2, 0.6, 0.9]
    bonf = st.bonferroni(p).n_rejected
    holm = st.holm(p).n_rejected
    bh = st.benjamini_hochberg(p).n_rejected
    assert bonf <= holm <= bh


def test_adjusted_p_values_never_shrink() -> None:
    p = [0.001, 0.01, 0.04]
    for method in ("bonferroni", "holm", "benjamini_hochberg"):
        result = st.correct(p, method)
        for raw, adj in zip(result.p_values, result.adjusted, strict=True):
            assert adj >= raw - 1e-12


def test_adjusted_p_values_are_monotone() -> None:
    """A smaller raw p-value must never adjust to a larger corrected one."""
    p = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
    for method in ("holm", "benjamini_hochberg"):
        adjusted = st.correct(p, method).adjusted
        assert list(adjusted) == sorted(adjusted)


def test_a_single_strong_result_survives_correction() -> None:
    assert st.holm([0.0001, 0.5, 0.6, 0.7]).n_rejected == 1


def test_twenty_noise_tests_yield_no_survivors(rng) -> None:
    """The whole point: one in twenty clears 0.05 by construction."""
    p = rng.uniform(0, 1, 20).tolist()
    assert st.holm(p).n_rejected <= 1


def test_method_is_chosen_in_advance_by_purpose() -> None:
    assert st.recommend_method(30, "promotion") == "holm"
    assert st.recommend_method(30, "screening") == "benjamini_hochberg"


# -- data snooping ----------------------------------------------------------


def test_reality_check_finds_nothing_in_noise(rng) -> None:
    performance = rng.normal(0, 0.01, (400, 15))
    assert st.reality_check(performance, n_bootstrap=300).p_value > 0.10


def test_reality_check_detects_a_genuinely_superior_model(rng) -> None:
    performance = rng.normal(0, 0.01, (400, 15))
    performance[:, 4] += 0.008
    result = st.reality_check(performance, n_bootstrap=300)
    assert result.p_value < 0.05
    assert result.best_label == "model_4"


def test_spa_finds_nothing_in_noise(rng) -> None:
    performance = rng.normal(0, 0.01, (400, 15))
    assert st.superior_predictive_ability(performance, n_bootstrap=300).p_value > 0.10


def test_spa_reports_how_many_models_it_discounted(rng) -> None:
    performance = rng.normal(0, 0.01, (400, 15))
    performance[:, 0] -= 0.05  # a hopeless model
    result = st.superior_predictive_ability(performance, n_bootstrap=200)
    assert result.notes


# -- placebo tests ----------------------------------------------------------


def test_sign_flip_finds_nothing_in_symmetric_noise(rng) -> None:
    assert st.sign_flip_test(rng.normal(0, 0.01, 500), n_permutations=400).p_value > 0.05


def test_sign_flip_detects_a_real_mean(rng) -> None:
    result = st.sign_flip_test(rng.normal(0.004, 0.005, 500), n_permutations=400)
    assert result.p_value < 0.05
    assert result.beats_placebo


def test_random_selection_placebo_matches_a_random_strategy(rng) -> None:
    """A strategy that picks at random must not beat picking at random."""
    candidates = rng.normal(0.01, 0.05, (40, 30))
    # "Observed" is itself a random pick, so it should sit mid-distribution.
    observed = float(np.prod(1 + candidates[:, :5].mean(axis=1)) - 1)
    result = st.shuffle_selection_test(
        candidates, 5, observed, n_permutations=300
    )
    assert 0.02 < result.p_value < 0.98


def test_random_selection_placebo_flags_genuine_selection(rng) -> None:
    candidates = rng.normal(0.005, 0.03, (40, 30))
    strong = float(np.prod(1 + np.sort(candidates, axis=1)[:, -5:].mean(axis=1)) - 1)
    result = st.shuffle_selection_test(candidates, 5, strong, n_permutations=300)
    assert result.p_value < 0.05


def test_permutation_p_values_are_never_exactly_zero(rng) -> None:
    """A finite permutation count cannot support a claim of zero probability."""
    result = st.sign_flip_test(rng.normal(0.05, 0.001, 200), n_permutations=100)
    assert result.p_value > 0


# -- concentration ----------------------------------------------------------


def test_concentration_flags_a_result_carried_by_one_name() -> None:
    pnl = {"AAA": 10_000.0, "BBB": 500.0, "CCC": 300.0, "DDD": -200.0}
    conc = st.contribution_concentration(pnl)
    assert conc["top_1_share"] > 0.9
    assert "single security" in st.concentration_warning(conc)


def test_a_broad_result_raises_no_warning() -> None:
    pnl = {f"S{i}": 100.0 for i in range(40)}
    assert st.concentration_warning(st.contribution_concentration(pnl)) is None


def test_concentration_handles_an_all_losing_book() -> None:
    conc = st.contribution_concentration({"A": -5.0, "B": -3.0})
    assert conc["gross_profit"] == 0.0


# -- calibration ------------------------------------------------------------


def test_perfectly_calibrated_probabilities_are_recognised(rng) -> None:
    p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < p).astype(float)
    report = assess(y, p)
    assert report.is_calibrated
    assert report.expected_calibration_error < 0.05


def test_overconfident_probabilities_are_caught(rng) -> None:
    """Predictions pushed to the extremes: the classic boosted-tree failure."""
    true_p = rng.uniform(0.2, 0.8, 4000)
    y = (rng.random(4000) < true_p).astype(float)
    overconfident = np.clip((true_p - 0.5) * 3.0 + 0.5, 0.01, 0.99)
    report = assess(y, overconfident)
    assert not report.is_calibrated
    assert "over-confident" in report.direction


def test_platt_calibration_improves_a_miscalibrated_model(rng) -> None:
    true_p = rng.uniform(0.2, 0.8, 4000)
    y = (rng.random(4000) < true_p).astype(float)
    bad = np.clip((true_p - 0.5) * 3.0 + 0.5, 0.01, 0.99)

    calibrator = PlattCalibrator().fit(y[:2000], bad[:2000])
    fixed = calibrator.transform(bad[2000:])
    before = assess(y[2000:], bad[2000:])
    after = assess(y[2000:], fixed)
    assert after.expected_calibration_error < before.expected_calibration_error
    # And it must never make things dramatically worse, which is what an
    # unguarded Newton fit did by saturating every prediction to 0 or 1.
    assert after.expected_calibration_error < 0.5


def test_isotonic_calibration_runs_and_is_monotone(rng) -> None:
    true_p = rng.uniform(0.1, 0.9, 3000)
    y = (rng.random(3000) < true_p).astype(float)
    bad = np.clip(true_p**2, 0.01, 0.99)
    calibrator = IsotonicCalibrator().fit(y[:1500], bad[:1500])
    out = calibrator.transform(np.linspace(0.05, 0.95, 50))
    assert np.all(np.diff(out) >= -1e-9)


def test_an_unfitted_calibrator_refuses_to_transform() -> None:
    with pytest.raises(RuntimeError, match="held-out"):
        PlattCalibrator().transform(np.array([0.5]))


def test_brier_and_log_loss_reward_correct_confidence() -> None:
    y = np.array([1.0, 1.0, 0.0, 0.0])
    confident = np.array([0.9, 0.9, 0.1, 0.1])
    hedged = np.array([0.5, 0.5, 0.5, 0.5])
    assert st.brier_score(y, confident) < st.brier_score(y, hedged)
    assert log_loss(y, confident) < log_loss(y, hedged)


def test_calibration_slope_detects_direction(rng) -> None:
    true_p = rng.uniform(0.15, 0.85, 3000)
    y = (rng.random(3000) < true_p).astype(float)
    timid = 0.5 + (true_p - 0.5) * 0.4
    _, slope = calibration_line(y, timid)
    assert slope > 1.25  # under-confident


def test_calibrator_choice_depends_on_sample_size() -> None:
    assert st.choose_calibrator(50) == "none"
    assert st.choose_calibrator(800) == "platt"
    assert st.choose_calibrator(5000) == "isotonic"


def test_a_constant_predictor_is_calibrated_but_useless(rng) -> None:
    """Calibration must always be read alongside sharpness."""
    y = (rng.random(2000) < 0.4).astype(float)
    constant = np.full(2000, 0.4)
    report = assess(y, constant)
    assert report.expected_calibration_error < 0.05
    assert st.sharpness(constant) == pytest.approx(0.0)


def test_reliability_bins_partition_the_predictions(rng) -> None:
    p = rng.uniform(0, 1, 1000)
    y = (rng.random(1000) < p).astype(float)
    bins = reliability_bins(y, p, n_bins=10)
    assert sum(b.count for b in bins) == 1000


def test_calibration_warns_on_a_small_holdout(rng) -> None:
    y = (rng.random(40) < 0.5).astype(float)
    report = assess(y, rng.uniform(0, 1, 40))
    assert any("noisy" in n for n in report.notes)
