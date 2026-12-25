"""Regime-conditioned statistics.

The tests that matter are the ones about *not* finding a regime effect. Any
partition of a noisy series into groups produces groups with different means, so
a regime analysis that cannot return "this is nothing" will always find
something.
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.statistics.regime_conditional import (
    MIN_CREDIBLE_OBSERVATIONS,
    conditional_statistics,
    edge_concentration,
    regime_placebo_test,
    trailing_quantile_bins,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(17)


def two_regimes(n: int = 600) -> np.ndarray:
    return np.array(["calm"] * n + ["storm"] * n, dtype=object)


# -- labelling without hindsight --------------------------------------------


def test_labels_use_only_prior_history() -> None:
    """The first observations cannot be ranked against a history they lack."""
    values = np.arange(500, dtype="float64")
    bins = trailing_quantile_bins(values, n_bins=3, min_history=250)
    assert all(b == "insufficient_history" for b in bins[:250])
    assert all(b != "insufficient_history" for b in bins[250:])


def test_a_rising_series_lands_in_the_top_bin() -> None:
    """Every later value exceeds everything before it, so it must rank high."""
    values = np.arange(600, dtype="float64")
    bins = trailing_quantile_bins(
        values, n_bins=3, min_history=250, labels=("low", "mid", "high")
    )
    assert set(bins[300:]) == {"high"}


def test_the_same_value_can_change_regime_as_history_accumulates() -> None:
    """The point of trailing quantiles.

    A volatility of 20 is high in a calm decade and low in a turbulent one, and
    the label must reflect what was knowable at the time.
    """
    calm = np.full(300, 10.0)
    values = np.concatenate([calm, [20.0], np.full(500, 40.0), [20.0]])
    bins = trailing_quantile_bins(
        values, n_bins=2, min_history=250, labels=("low", "high")
    )
    assert bins[300] == "high"  # against a calm history
    assert bins[-1] == "low"  # against a turbulent one


def test_a_full_sample_quantile_would_have_been_look_ahead() -> None:
    """Pinned as a contrast: the naive labelling disagrees with the honest one."""
    values = np.concatenate([np.full(300, 10.0), np.full(301, 40.0)])
    trailing = trailing_quantile_bins(
        values, n_bins=2, min_history=250, labels=("low", "high")
    )
    naive = np.where(values > np.median(values), "high", "low")
    assert trailing[300] != naive[300]


def test_too_few_bins_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 2 bins"):
        trailing_quantile_bins(np.arange(100.0), n_bins=1)


def test_mismatched_labels_are_refused() -> None:
    with pytest.raises(ValueError, match="labels for"):
        trailing_quantile_bins(np.arange(100.0), n_bins=3, labels=("a", "b"))


# -- the central negative case ----------------------------------------------


def test_noise_is_rarely_called_regime_dependent() -> None:
    """The most important test in the module.

    Pure noise cut in half always shows two different means. What matters is how
    often that reads as a regime effect, and one draw cannot measure a rate --
    at a nominal 5% roughly one seed in twenty will fire, and picking a single
    seed either hides the problem or invents one. Measured over 40 independent
    draws instead.
    """
    false_positives = 0
    for seed in range(40):
        returns = np.random.default_rng(seed).normal(0.0, 0.02, 1200)
        report = conditional_statistics(
            returns, two_regimes(), n_permutations=200, seed=seed
        )
        false_positives += int(report.is_regime_dependent)
    # Two gates at a nominal 5% that are driven by the same observed dispersion,
    # so the joint rate is near 5% rather than its product.
    assert false_positives / 40 <= 0.10


def test_a_genuine_regime_effect_is_detected(rng) -> None:
    calm = rng.normal(0.004, 0.015, 600)
    storm = rng.normal(-0.004, 0.015, 600)
    report = conditional_statistics(
        np.concatenate([calm, storm]), two_regimes(), n_permutations=400, seed=5
    )
    assert report.is_regime_dependent
    assert "calm" in report.positive_regimes
    assert "storm" in report.negative_regimes


def test_the_verdict_names_the_losing_regime(rng) -> None:
    calm = rng.normal(0.005, 0.012, 600)
    storm = rng.normal(-0.005, 0.012, 600)
    report = conditional_statistics(
        np.concatenate([calm, storm]), two_regimes(), n_permutations=300, seed=5
    )
    assert "REGIME DEPENDENT" in report.verdict()
    assert "storm" in report.verdict()


def test_a_broad_edge_is_reported_as_broad(rng) -> None:
    """Positive everywhere is a different claim from positive on average."""
    calm = rng.normal(0.005, 0.010, 600)
    storm = rng.normal(0.005, 0.010, 600)
    report = conditional_statistics(
        np.concatenate([calm, storm]), two_regimes(), n_permutations=300, seed=5
    )
    assert report.is_broad
    assert "BROAD" in report.verdict()


# -- thin regimes -----------------------------------------------------------


def test_a_thin_regime_is_never_treated_as_evidence(rng) -> None:
    """Twelve observations do not establish anything, whatever their mean."""
    returns = np.concatenate([rng.normal(0.0, 0.02, 600), np.full(12, 0.15)])
    labels = np.array(["main"] * 600 + ["rare"] * 12, dtype=object)
    report = conditional_statistics(returns, labels, n_permutations=200, seed=5)
    assert not report.per_regime["rare"].is_credible
    assert "rare" not in report.positive_regimes
    assert any("not treated as evidence" in n for n in report.notes)


def test_thin_regimes_are_excluded_from_comparisons(rng) -> None:
    """A p-value against a 12-point group is noise with a decimal point."""
    returns = np.concatenate([rng.normal(0.0, 0.02, 600), np.full(12, 0.15)])
    labels = np.array(["main"] * 600 + ["rare"] * 12, dtype=object)
    report = conditional_statistics(returns, labels, n_permutations=200, seed=5)
    assert all("rare" not in (c.left, c.right) for c in report.comparisons)


def test_all_regimes_thin_yields_an_unassessable_verdict(rng) -> None:
    returns = rng.normal(0.0, 0.02, 40)
    labels = np.array(["a"] * 20 + ["b"] * 20, dtype=object)
    report = conditional_statistics(returns, labels, n_permutations=100, seed=5)
    assert "UNASSESSABLE" in report.verdict()
    assert not report.is_regime_dependent


def test_the_credibility_floor_is_where_it_says_it_is(rng) -> None:
    returns = rng.normal(0.01, 0.005, 2 * MIN_CREDIBLE_OBSERVATIONS)
    below = np.array(
        ["a"] * (MIN_CREDIBLE_OBSERVATIONS - 1)
        + ["b"] * (MIN_CREDIBLE_OBSERVATIONS + 1),
        dtype=object,
    )
    report = conditional_statistics(returns, below, run_placebo=False, seed=5)
    assert not report.per_regime["a"].is_credible
    assert report.per_regime["b"].is_credible


# -- multiple testing -------------------------------------------------------


def test_pairwise_comparisons_are_corrected(rng) -> None:
    """Five regimes is ten comparisons; one will look significant by luck."""
    returns = rng.normal(0.0, 0.02, 1500)
    labels = np.array(
        [name for name in ("a", "b", "c", "d", "e") for _ in range(300)], dtype=object
    )
    report = conditional_statistics(returns, labels, n_permutations=200, seed=5)
    assert len(report.comparisons) == 10
    for comparison in report.comparisons:
        assert comparison.adjusted_p_value >= comparison.p_value


def test_correction_prevents_a_false_regime_claim(rng) -> None:
    """Uncorrected, ten comparisons on noise find something. Corrected, not."""
    returns = rng.normal(0.0, 0.02, 1500)
    labels = np.array(
        [name for name in ("a", "b", "c", "d", "e") for _ in range(300)], dtype=object
    )
    report = conditional_statistics(returns, labels, n_permutations=300, seed=5)
    assert not report.is_regime_dependent


def test_an_uncorrected_p_value_is_never_used_for_significance() -> None:
    from jarvis.statistics.regime_conditional import RegimeComparison

    comparison = RegimeComparison(left="a", right="b", difference=0.01, p_value=0.001)
    assert not comparison.is_significant  # not yet adjusted
    comparison.adjusted_p_value = 0.30
    assert not comparison.is_significant
    comparison.adjusted_p_value = 0.01
    assert comparison.is_significant


# -- the placebo ------------------------------------------------------------


def test_the_null_preserves_regime_persistence(rng) -> None:
    """An i.i.d. shuffle would make any persistent labelling look significant.

    Regimes last months. If the null destroys that persistence, the real labels
    are compared against an easier null than they deserve, and every persistent
    labelling looks like a discovery. Tested on the permutation itself rather
    than through a p-value, so it measures the mechanism directly.
    """
    from jarvis.statistics.regime_conditional import _circular_block_permutation

    labels = np.array((["calm"] * 60 + ["storm"] * 60) * 10, dtype=object)
    original_changes = int(np.sum(labels[1:] != labels[:-1]))

    permuted = _circular_block_permutation(labels, 60, rng)
    block_changes = int(np.sum(permuted[1:] != permuted[:-1]))

    shuffled = labels.copy()
    rng.shuffle(shuffled)
    iid_changes = int(np.sum(shuffled[1:] != shuffled[:-1]))

    # Blocks keep runs roughly as long as the real ones; an i.i.d. shuffle
    # produces a change on nearly every step.
    assert block_changes < 4 * original_changes
    assert iid_changes > 10 * block_changes


def test_the_placebo_p_value_can_never_be_zero(rng) -> None:
    """The observed labelling is one of the arrangements being counted."""
    returns = np.concatenate([np.full(600, 0.05), np.full(600, -0.05)])
    p = regime_placebo_test(returns, two_regimes(), n_permutations=200, seed=5)
    assert p > 0.0


def test_the_placebo_detects_a_real_separation() -> None:
    returns = np.concatenate([np.full(600, 0.05), np.full(600, -0.05)])
    p = regime_placebo_test(returns, two_regimes(), n_permutations=400, seed=5)
    assert p < 0.05


def test_a_single_regime_cannot_be_separated(rng) -> None:
    returns = rng.normal(0.0, 0.02, 600)
    labels = np.array(["only"] * 600, dtype=object)
    assert regime_placebo_test(returns, labels, n_permutations=100, seed=5) == 1.0


def test_a_length_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="returns for"):
        regime_placebo_test(np.zeros(10), np.array(["a"] * 5, dtype=object))


# -- concentration ----------------------------------------------------------


def test_concentration_is_measured_against_an_even_share(rng) -> None:
    """A raw share is not comparable across regime counts."""
    returns = rng.normal(0.001, 0.02, 1200)
    report = conditional_statistics(
        returns, two_regimes(), run_placebo=False, seed=5
    )
    # With two regimes, an even split is 50%, so the ratio anchors at 1.0.
    assert report.concentration >= 0.5
    assert report.concentration_ratio == pytest.approx(
        report.concentration * 2, rel=1e-9
    )


def test_a_one_regime_bet_is_called_concentrated() -> None:
    generator = np.random.default_rng(2)
    returns = np.concatenate(
        [
            generator.normal(0.0002, 0.004, 300),
            generator.normal(0.0002, 0.004, 300),
            generator.normal(0.030, 0.004, 300),
        ]
    )
    labels = np.array(["a"] * 300 + ["b"] * 300 + ["c"] * 300, dtype=object)
    report = conditional_statistics(returns, labels, run_placebo=False, seed=5)
    assert report.is_concentrated
    assert "CONCENTRATED" in report.verdict()


def test_an_even_contribution_is_not_concentrated() -> None:
    returns = np.random.default_rng(4).normal(0.01, 0.002, 900)
    labels = np.array(["a", "b", "c"] * 300, dtype=object)
    report = conditional_statistics(returns, labels, run_placebo=False, seed=5)
    assert report.concentration_ratio == pytest.approx(1.0, abs=0.05)
    assert not report.is_concentrated


def test_concentration_of_nothing_is_zero() -> None:
    assert edge_concentration({}) == 0.0


# -- housekeeping -----------------------------------------------------------


def test_insufficient_history_rows_are_excluded_by_default(rng) -> None:
    """They are not a regime; pooling them would invent one."""
    returns = rng.normal(0.0, 0.02, 800)
    labels = np.array(
        ["insufficient_history"] * 250 + ["calm"] * 275 + ["storm"] * 275,
        dtype=object,
    )
    report = conditional_statistics(returns, labels, n_permutations=200, seed=5)
    assert "insufficient_history" not in report.per_regime
    assert any("excluded" in n for n in report.notes)


def test_non_finite_returns_are_dropped(rng) -> None:
    returns = rng.normal(0.0, 0.02, 600)
    returns[10] = np.nan
    report = conditional_statistics(
        returns, np.array(["a"] * 300 + ["b"] * 300, dtype=object),
        run_placebo=False, seed=5,
    )
    assert report.unconditional.n_observations == 599


def test_an_empty_series_does_not_crash() -> None:
    report = conditional_statistics(
        np.array([]), np.array([], dtype=object), run_placebo=False
    )
    assert "no observations remain" in report.notes


def test_returns_and_labels_must_match() -> None:
    with pytest.raises(ValueError, match="returns for"):
        conditional_statistics(np.zeros(10), np.array(["a"] * 3, dtype=object))


def test_the_report_renders_every_regime(rng) -> None:
    returns = rng.normal(0.001, 0.02, 900)
    labels = np.array(["a"] * 300 + ["b"] * 300 + ["c"] * 300, dtype=object)
    text = conditional_statistics(
        returns, labels, n_permutations=100, seed=5
    ).render()
    for name in ("a", "b", "c"):
        assert f"  {name} " in text
    assert "VERDICT" in text


# -- the pairwise test itself -----------------------------------------------
#
# These exist because the first version of `_welch_p_value` divided the
# Newey-West variance of the mean by the effective sample size, when that
# division already happens inside `newey_west_variance`. The standard error came
# out roughly sqrt(n_eff) too small and every regime comparison returned
# p=0.0000, including on data a block permutation could not tell from noise.


def test_the_pairwise_test_controls_its_false_positive_rate() -> None:
    """Two samples from the same distribution must rarely differ.

    Measured over 400 draws. A rate near 5% is correct; the 0.0000 p-values the
    broken version produced would show up here as a rate near 100%.
    """
    from jarvis.statistics.regime_conditional import _welch_p_value

    false_positives = 0
    for seed in range(400):
        generator = np.random.default_rng(seed)
        p_value = _welch_p_value(
            generator.normal(0.0, 0.02, 300), generator.normal(0.0, 0.02, 300)
        )
        false_positives += int(p_value < 0.05)
    # Newey-West runs mildly liberal in finite samples; 5% nominal, 10% ceiling.
    assert false_positives / 400 <= 0.10


def test_the_pairwise_test_still_finds_a_real_difference() -> None:
    """Controlling false positives is worthless without power."""
    from jarvis.statistics.regime_conditional import _welch_p_value

    generator = np.random.default_rng(1)
    p_value = _welch_p_value(
        generator.normal(0.010, 0.02, 300), generator.normal(-0.010, 0.02, 300)
    )
    assert p_value < 0.01


def test_the_variance_of_the_mean_is_not_divided_twice() -> None:
    """The bug, pinned directly against its source.

    `newey_west_variance` returns Var(mean), so the two-sample standard error is
    sqrt(var_a + var_b). Anything materially smaller means the division happened
    again.
    """
    from jarvis.research.validation import normal_cdf
    from jarvis.statistics.regime_conditional import _welch_p_value
    from jarvis.statistics.significance import newey_west_variance

    generator = np.random.default_rng(9)
    a = generator.normal(0.003, 0.02, 400)
    b = generator.normal(0.000, 0.02, 400)

    var_a, _ = newey_west_variance(a)
    var_b, _ = newey_west_variance(b)
    expected_se = np.sqrt(var_a + var_b)
    t = (a.mean() - b.mean()) / expected_se
    expected_p = 2.0 * (1.0 - normal_cdf(abs(t)))

    assert _welch_p_value(a, b) == pytest.approx(expected_p, rel=1e-9)


def test_too_small_a_group_yields_no_p_value() -> None:
    from jarvis.statistics.regime_conditional import _welch_p_value

    generator = np.random.default_rng(0)
    assert np.isnan(_welch_p_value(generator.normal(0, 1, 5), generator.normal(0, 1, 300)))
