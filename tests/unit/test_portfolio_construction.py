"""Portfolio construction.

The load-bearing test is that minimum variance actually minimises variance. An
early version returned a portfolio with a 70% position and HIGHER volatility
than equal weight, because it clipped negatives to zero and renormalised instead
of projecting onto the simplex. It looked like a working optimiser and was
returning the minimum of nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.portfolio.construction import (
    AllocationConstraints,
    allocate,
    compare_methods,
    equal_risk_contribution,
    hierarchical_risk_parity,
    ledoit_wolf_covariance,
    recommend,
)


@pytest.fixture
def clustered() -> np.ndarray:
    """Three correlated clusters of four, with distinct volatilities."""
    rng = np.random.default_rng(4)
    n, k = 750, 12
    factor = rng.normal(0, 0.01, (n, 3))
    vols = np.repeat([0.008, 0.015, 0.025], 4)
    returns = np.zeros((n, k))
    for i in range(k):
        returns[:, i] = factor[:, i // 4] + rng.normal(0, vols[i], n)
    return returns


def covariance_of(returns: np.ndarray) -> np.ndarray:
    return ledoit_wolf_covariance(returns)[0]


# -- the projection, and what it fixed --------------------------------------


def test_minimum_variance_actually_minimises_variance(clustered) -> None:
    """The bug this file exists for.

    A minimum-variance portfolio that is more volatile than equal weight is not
    a minimum of anything.
    """
    results = {r.method: r for r in compare_methods(clustered)}
    minimum = results["minimum_variance"].expected_volatility
    for name, other in results.items():
        if name != "minimum_variance":
            assert minimum <= other.expected_volatility + 1e-9, (
                f"minimum_variance ({minimum:.4%}) is not below {name} "
                f"({other.expected_volatility:.4%})"
            )


def test_the_simplex_projection_is_the_euclidean_one() -> None:
    """Clip-and-renormalise is not this projection, and the difference drives
    weights to zero prematurely."""
    from jarvis.portfolio.construction import _project_to_simplex

    v = np.array([0.6, 0.4, -0.3, 0.3])
    projected = _project_to_simplex(v)
    assert projected.sum() == pytest.approx(1.0)
    assert (projected >= 0).all()

    naive = np.maximum(v, 0.0)
    naive = naive / naive.sum()
    assert not np.allclose(projected, naive)


def test_projection_leaves_a_valid_portfolio_untouched() -> None:
    from jarvis.portfolio.construction import _project_to_simplex

    already = np.array([0.25, 0.25, 0.25, 0.25])
    assert np.allclose(_project_to_simplex(already), already)


# -- constraints -------------------------------------------------------------


def test_the_position_cap_is_respected(clustered) -> None:
    constraints = AllocationConstraints(max_weight=0.15)
    for result in compare_methods(clustered, constraints=constraints):
        assert result.max_weight <= 0.15 + 1e-9, result.method


def test_a_cap_can_open_new_positions() -> None:
    """A 15% cap mathematically requires at least seven positions.

    Redistribution restricted to already-nonzero names could not un-concentrate
    a concentrated portfolio at all: with everything else at zero there was
    nowhere for the excess to go, and the cap silently did nothing.
    """
    concentrated = np.zeros(10)
    concentrated[0] = 1.0
    capped = AllocationConstraints(max_weight=0.15).apply(concentrated)
    assert capped.max() <= 0.15 + 1e-9
    assert np.count_nonzero(capped) >= 7
    assert capped.sum() == pytest.approx(1.0)


def test_weights_always_sum_to_one(clustered) -> None:
    for result in compare_methods(clustered):
        assert result.weights.sum() == pytest.approx(1.0)


def test_weights_are_never_negative(clustered) -> None:
    """This account cannot short, so a negative weight is unexecutable."""
    for result in compare_methods(clustered):
        assert (result.weights >= -1e-12).all(), result.method


def test_the_position_count_can_be_limited(clustered) -> None:
    constraints = AllocationConstraints(max_weight=0.30, max_positions=5)
    result = allocate(clustered, "equal_risk_contribution", constraints=constraints)
    assert np.count_nonzero(result.weights) <= 5


# -- the allocators ----------------------------------------------------------


def test_inverse_volatility_underweights_volatile_assets(clustered) -> None:
    result = allocate(clustered, "inverse_volatility")
    quiet = result.weights[:4].mean()      # 0.8% vol cluster
    loud = result.weights[-4:].mean()      # 2.5% vol cluster
    assert quiet > loud


def test_equal_risk_contribution_equalises_risk_not_capital(clustered) -> None:
    """Putting 10% of capital into something three times as volatile is not
    diversification."""
    covariance = covariance_of(clustered)
    weights = equal_risk_contribution(covariance)
    marginal = covariance @ weights
    contributions = weights * marginal
    contributions = contributions / contributions.sum()
    # Every asset should carry a similar share of total risk.
    assert contributions.std() < 0.02


def test_equal_risk_contribution_beats_equal_weight_on_volatility(clustered) -> None:
    results = {r.method: r for r in compare_methods(clustered)}
    assert (
        results["equal_risk_contribution"].expected_volatility
        < results["equal_weight"].expected_volatility
    )


def test_hierarchical_risk_parity_spreads_across_clusters(clustered) -> None:
    """HRP should not put everything in the quietest cluster."""
    weights = hierarchical_risk_parity(covariance_of(clustered))
    cluster_weights = [weights[0:4].sum(), weights[4:8].sum(), weights[8:12].sum()]
    assert min(cluster_weights) > 0.05
    assert weights.sum() == pytest.approx(1.0)


def test_hrp_handles_a_single_asset() -> None:
    assert hierarchical_risk_parity(np.array([[0.01]])) == pytest.approx([1.0])


def test_equal_weight_is_equal(clustered) -> None:
    result = allocate(clustered, "equal_weight")
    assert result.weights == pytest.approx(np.full(12, 1 / 12))


def test_an_unknown_method_is_refused(clustered) -> None:
    with pytest.raises(ValueError, match="unknown allocation method"):
        allocate(clustered, "astrology")


# -- covariance shrinkage ----------------------------------------------------


def test_shrinkage_is_reported_not_hidden(clustered) -> None:
    """An intensity near 1 means the sample carried little information, and the
    caller should know that rather than see a clean matrix."""
    result = allocate(clustered, "equal_risk_contribution")
    assert result.shrinkage is not None
    assert 0.0 <= result.shrinkage <= 1.0


def test_shrinkage_rises_when_data_is_scarce(clustered) -> None:
    """Measured on data with real correlation structure.

    On pure uncorrelated noise the constant-correlation target is already the
    truth, so the intensity sits near 1 whatever the sample size and the
    comparison says nothing. The question is only meaningful when the sample
    estimate has something to be right about.
    """
    plenty = ledoit_wolf_covariance(clustered)[1]
    scarce = ledoit_wolf_covariance(clustered[:25])[1]
    assert scarce > plenty


def test_uncorrelated_noise_shrinks_almost_entirely() -> None:
    """A sanity check on the above: with no structure to find, the estimate
    should collapse onto the target rather than trust the sample."""
    rng = np.random.default_rng(2)
    intensity = ledoit_wolf_covariance(rng.normal(0, 0.01, (200, 8)))[1]
    assert intensity > 0.8


def test_a_high_shrinkage_is_flagged() -> None:
    rng = np.random.default_rng(2)
    scarce = rng.normal(0, 0.01, (12, 10))
    result = allocate(scarce, "equal_risk_contribution")
    assert result.shrinkage > 0.8
    assert any("little usable information" in n for n in result.notes)


def test_the_shrunk_covariance_stays_positive_semidefinite(clustered) -> None:
    covariance, _ = ledoit_wolf_covariance(clustered)
    assert np.linalg.eigvalsh(covariance).min() > -1e-12


def test_too_few_observations_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 2 observations"):
        ledoit_wolf_covariance(np.zeros((1, 5)))


def test_a_rank_deficient_sample_is_flagged() -> None:
    rng = np.random.default_rng(1)
    result = allocate(rng.normal(0, 0.01, (6, 20)), "equal_risk_contribution")
    assert any("rank-deficient" in n for n in result.notes)


# -- what the data supports --------------------------------------------------


def test_a_small_book_is_told_not_to_cluster() -> None:
    """Hierarchical clustering across seven holdings is theatre."""
    method, why = recommend(n_assets=7, n_observations=500)
    assert method == "equal_risk_contribution"
    assert "too few for clustering" in why


def test_two_assets_have_no_decision_to_make() -> None:
    method, why = recommend(n_assets=2, n_observations=500)
    assert method == "equal_weight"
    assert "no diversification decision" in why


def test_scarce_data_falls_back_to_variances_only() -> None:
    """Correlations need far more data than variances do."""
    method, why = recommend(n_assets=30, n_observations=50)
    assert method == "inverse_volatility"
    assert "too poorly estimated" in why


def test_ample_data_supports_clustering() -> None:
    method, _ = recommend(n_assets=40, n_observations=2000)
    assert method == "hierarchical_risk_parity"


# -- reporting ---------------------------------------------------------------


def test_effective_positions_reflects_concentration() -> None:
    from jarvis.portfolio.construction import AllocationResult

    spread = AllocationResult("x", np.full(10, 0.1))
    concentrated = AllocationResult("y", np.array([0.9] + [0.1 / 9] * 9))
    spread.effective_positions = 1.0 / spread.concentration
    concentrated.effective_positions = 1.0 / concentrated.concentration
    assert spread.effective_positions == pytest.approx(10.0)
    assert concentrated.effective_positions < 1.5


def test_minimum_variance_carries_its_warning(clustered) -> None:
    result = allocate(clustered, "minimum_variance")
    assert any("concentrates" in n for n in result.notes)


def test_a_bad_shape_is_refused() -> None:
    with pytest.raises(ValueError, match="expected"):
        allocate(np.zeros(10), "equal_weight")


def test_no_assets_is_refused() -> None:
    with pytest.raises(ValueError, match="no assets"):
        allocate(np.zeros((10, 0)), "equal_weight")
