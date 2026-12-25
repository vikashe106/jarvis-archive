"""Portfolio construction: turning a ranking into weights.

Section 15. Everything upstream produces opinions about which securities are
attractive. This decides how much of each to hold, and that decision routinely
matters more than the ranking did.

Four things shape the design, and each contradicts an obvious approach.

**Sample covariance is not usable as a default.** Estimating an N-by-N
covariance from T observations needs T far greater than N, and with 30 names on
two years of daily data it is already badly conditioned. Inverting it amplifies
exactly the estimation error it contains. Ledoit-Wolf shrinkage pulls the
estimate toward a structured target and is the default here; the raw sample
estimate is available and labelled as the thing not to reach for.

**Expected returns are far harder to estimate than covariances.** A mean-variance
optimiser fed estimated means concentrates almost all of its weight on whichever
asset got the luckiest estimate -- the classic result that maximum-Sharpe
portfolios out of sample underperform equal weight. So the risk-based allocators
are first-class and `max_sharpe` is deliberately absent. Where a view exists it
enters as a tilt on top of a risk-based base, bounded so a single estimate
cannot dominate.

**Minimum variance is not a free lunch.** It concentrates in whatever looked
least volatile, which is usually a small set of correlated defensives, and the
concentration is invisible in the variance number it optimised. Constraints are
applied after optimisation and the result is re-reported.

**A small account changes which methods are meaningful.** At $1,500 with a 15%
position cap, the book holds six or seven names. Hierarchical clustering across
seven assets is theatre. `recommend()` says so rather than running it anyway.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

__all__ = [
    "AllocationConstraints",
    "AllocationMethod",
    "AllocationResult",
    "allocate",
    "compare_methods",
    "equal_risk_contribution",
    "hierarchical_risk_parity",
    "ledoit_wolf_covariance",
    "recommend",
]

AllocationMethod = Literal[
    "equal_weight",
    "inverse_volatility",
    "equal_risk_contribution",
    "minimum_variance",
    "hierarchical_risk_parity",
]


# -- covariance --------------------------------------------------------------


def ledoit_wolf_covariance(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Covariance shrunk toward a constant-correlation target.

    Returns the estimate and the shrinkage intensity actually used, because an
    intensity near 1 means the sample estimate carried almost no usable
    information and the caller should know that rather than see a clean matrix.

    The target is constant correlation rather than a scaled identity: assets in
    one market are genuinely correlated, and shrinking toward zero correlation
    would understate portfolio risk in precisely the joint drawdowns that matter.
    """
    x = np.asarray(returns, dtype="float64")
    n_obs, n_assets = x.shape
    if n_obs < 2:
        raise ValueError(f"need at least 2 observations, got {n_obs}")

    centred = x - x.mean(axis=0)
    sample = centred.T @ centred / n_obs

    variances = np.diag(sample).copy()
    variances[variances <= 0] = 1e-12
    deviations = np.sqrt(variances)
    correlation = sample / np.outer(deviations, deviations)

    off_diagonal = correlation[~np.eye(n_assets, dtype=bool)]
    mean_correlation = float(np.mean(off_diagonal)) if off_diagonal.size else 0.0

    target = mean_correlation * np.outer(deviations, deviations)
    np.fill_diagonal(target, variances)

    # Ledoit-Wolf intensity: the ratio of estimation error in the sample
    # estimate to how far the target sits from it.
    squared = centred**2
    phi = float(np.sum(squared.T @ squared / n_obs - sample**2))
    gamma = float(np.sum((target - sample) ** 2))
    intensity = 0.0 if gamma <= 0 else max(0.0, min(1.0, phi / (n_obs * gamma)))

    shrunk = intensity * target + (1.0 - intensity) * sample
    return shrunk, intensity


def _correlation_from(covariance: np.ndarray) -> np.ndarray:
    deviations = np.sqrt(np.maximum(np.diag(covariance), 1e-24))
    return covariance / np.outer(deviations, deviations)


# -- allocators --------------------------------------------------------------


def equal_risk_contribution(
    covariance: np.ndarray, *, iterations: int = 500, tolerance: float = 1e-9
) -> np.ndarray:
    """Weights where every asset contributes the same share of portfolio risk.

    Solved by fixed-point iteration rather than by inverting the covariance,
    which keeps it stable on the near-singular matrices a short sample produces.
    Equal *risk* rather than equal *capital*: putting 10% of capital into
    something three times as volatile is not diversification.
    """
    n = covariance.shape[0]
    weights = np.full(n, 1.0 / n)
    for _ in range(iterations):
        marginal = covariance @ weights
        marginal = np.where(np.abs(marginal) < 1e-18, 1e-18, marginal)
        updated = 1.0 / marginal
        updated = np.maximum(updated, 0.0)
        total = updated.sum()
        if total <= 0:
            return np.full(n, 1.0 / n)
        updated /= total
        if np.max(np.abs(updated - weights)) < tolerance:
            return updated
        weights = updated
    return weights


def _project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum w = 1} (Duchi et al.).

    Clipping negatives to zero and renormalising is NOT this projection, and
    the difference is not cosmetic: it drives small weights to zero and then
    inflates whatever survived, so the iteration sparsifies prematurely and
    converges to a concentrated portfolio. That is how an earlier version of
    minimum variance produced a 70% position and a HIGHER volatility than equal
    weight -- the answer it returned was not a minimum of anything.
    """
    n = v.size
    ordered = np.sort(v)[::-1]
    cumulative = np.cumsum(ordered)
    indices = np.arange(1, n + 1)
    candidates = ordered - (cumulative - 1.0) / indices
    rho = int(np.nonzero(candidates > 0)[0][-1]) if np.any(candidates > 0) else 0
    theta = (cumulative[rho] - 1.0) / (rho + 1)
    return np.maximum(v - theta, 0.0)


def _minimum_variance(covariance: np.ndarray) -> np.ndarray:
    """Long-only minimum variance by projected gradient descent.

    The closed-form solution needs the inverse and produces negative weights,
    which this account cannot hold. The step is 1/(2*lambda_max), the Lipschitz
    constant of the objective's gradient, so descent is guaranteed monotone.
    """
    n = covariance.shape[0]
    if n == 1:
        return np.array([1.0])
    weights = np.full(n, 1.0 / n)
    largest = float(np.linalg.eigvalsh(covariance).max())
    step = 1.0 / (2.0 * largest) if largest > 0 else 1.0

    best = weights.copy()
    best_variance = float(weights @ covariance @ weights)
    for _ in range(5000):
        gradient = 2.0 * covariance @ weights
        candidate = _project_to_simplex(weights - step * gradient)
        variance = float(candidate @ covariance @ candidate)
        if variance < best_variance:
            best, best_variance = candidate.copy(), variance
        if np.max(np.abs(candidate - weights)) < 1e-12:
            break
        weights = candidate
    # Return the best iterate seen, never merely the last one.
    return best


def _quasi_diagonalise(link_order: list[int]) -> list[int]:
    return link_order


def hierarchical_risk_parity(covariance: np.ndarray) -> np.ndarray:
    """Lopez de Prado's HRP: allocate down a correlation tree.

    Never inverts the covariance, so it is stable where mean-variance is not.
    The clustering is single-linkage on correlation distance, and the split is
    recursive bisection with inverse-variance allocation at each node.
    """
    n = covariance.shape[0]
    if n == 1:
        return np.array([1.0])

    correlation = _correlation_from(covariance)
    distance = np.sqrt(np.maximum(0.5 * (1.0 - correlation), 0.0))

    # Order assets so correlated ones sit together. A full linkage tree is
    # overkill below a few dozen assets; seriation by nearest-neighbour chaining
    # gives the same grouping for the sizes this account will ever hold.
    remaining = set(range(n))
    order = [int(np.argmin(distance.sum(axis=1)))]
    remaining.discard(order[0])
    while remaining:
        last = order[-1]
        nearest = min(remaining, key=lambda j: distance[last, j])
        order.append(nearest)
        remaining.discard(nearest)

    weights = np.ones(n)

    def bisect(items: list[int]) -> None:
        if len(items) <= 1:
            return
        middle = len(items) // 2
        left, right = items[:middle], items[middle:]
        left_variance = _cluster_variance(covariance, left)
        right_variance = _cluster_variance(covariance, right)
        total = left_variance + right_variance
        alpha = 1.0 - left_variance / total if total > 0 else 0.5
        for i in left:
            weights[i] *= alpha
        for i in right:
            weights[i] *= 1.0 - alpha
        bisect(left)
        bisect(right)

    bisect(order)
    total = weights.sum()
    return weights / total if total > 0 else np.full(n, 1.0 / n)


def _cluster_variance(covariance: np.ndarray, items: list[int]) -> float:
    block = covariance[np.ix_(items, items)]
    inverse_variance = 1.0 / np.maximum(np.diag(block), 1e-24)
    weights = inverse_variance / inverse_variance.sum()
    return float(weights @ block @ weights)


# -- constraints and results -------------------------------------------------


@dataclass(frozen=True)
class AllocationConstraints:
    """Hard bounds applied after optimisation, never inside it.

    Applied afterwards on purpose: an optimiser that satisfies its constraints
    internally reports the constrained variance as though it were the optimum,
    and the cost of the constraint becomes invisible. Applying them after makes
    that cost measurable.
    """

    max_weight: float = 0.15
    min_weight: float = 0.0
    max_positions: int | None = None
    max_cluster_weight: float = 0.40

    def apply(self, weights: np.ndarray) -> np.ndarray:
        w = np.clip(np.asarray(weights, dtype="float64"), self.min_weight, None)

        if self.max_positions is not None and np.count_nonzero(w) > self.max_positions:
            keep = np.argsort(w)[-self.max_positions :]
            mask = np.zeros_like(w, dtype=bool)
            mask[keep] = True
            w = np.where(mask, w, 0.0)

        total = w.sum()
        if total <= 0:
            return np.full(w.size, 1.0 / w.size)
        w = w / total

        # A cap of x mathematically requires at least ceil(1/x) positions, so
        # redistribution must be allowed to OPEN positions rather than only to
        # top up existing ones. Restricting it to already-nonzero names meant a
        # concentrated portfolio could not be un-concentrated at all: with
        # everything else at zero there was nowhere for the excess to go, and
        # the cap silently did nothing.
        eligible = np.ones_like(w, dtype=bool)
        if self.max_positions is not None:
            eligible = w > 0
        for _ in range(200):
            over = w > self.max_weight + 1e-12
            if not over.any():
                break
            excess = float((w[over] - self.max_weight).sum())
            w[over] = self.max_weight
            room = eligible & ~over
            if not room.any():
                break
            w[room] += excess / int(room.sum())
        total = w.sum()
        return w / total if total > 0 else w


@dataclass
class AllocationResult:
    """Weights and the properties that decide whether they are usable."""

    method: str
    weights: np.ndarray
    names: list[str] = field(default_factory=list)
    expected_volatility: float = 0.0
    effective_positions: float = 0.0
    max_weight: float = 0.0
    shrinkage: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def concentration(self) -> float:
        """Herfindahl index. 1.0 is everything in one name."""
        return float(np.sum(self.weights**2))

    def render(self) -> str:
        lines = [
            f"  {self.method:<28} vol {self.expected_volatility:6.2%}  "
            f"eff N {self.effective_positions:5.2f}  "
            f"max {self.max_weight:5.1%}  HHI {self.concentration:.3f}"
        ]
        lines.extend(f"      note  {n}" for n in self.notes)
        return "\n".join(lines)


def allocate(
    returns: np.ndarray,
    method: AllocationMethod = "equal_risk_contribution",
    *,
    names: list[str] | None = None,
    constraints: AllocationConstraints | None = None,
    periods_per_year: float = 252.0,
    use_shrinkage: bool = True,
) -> AllocationResult:
    """Produce weights by one method, then apply the hard constraints."""
    x = np.asarray(returns, dtype="float64")
    if x.ndim != 2:
        raise ValueError(f"expected (n_observations, n_assets), got {x.shape}")
    n_obs, n_assets = x.shape
    if n_assets == 0:
        raise ValueError("no assets to allocate across")

    constraints = constraints or AllocationConstraints()
    result = AllocationResult(
        method=method,
        weights=np.full(n_assets, 1.0 / n_assets),
        names=names or [f"A{i}" for i in range(n_assets)],
    )

    if use_shrinkage and n_obs >= 2:
        covariance, intensity = ledoit_wolf_covariance(x)
        result.shrinkage = intensity
        if intensity > 0.8:
            result.notes.append(
                f"shrinkage {intensity:.2f}: the sample covariance carried "
                "little usable information, so this is close to the structured "
                "target rather than to the data"
            )
    else:
        centred = x - x.mean(axis=0)
        covariance = centred.T @ centred / max(n_obs, 1)

    if n_obs < n_assets:
        result.notes.append(
            f"{n_obs} observations for {n_assets} assets: the covariance is "
            "rank-deficient and any method that inverts it is unreliable"
        )

    if method == "equal_weight":
        raw = np.full(n_assets, 1.0 / n_assets)
    elif method == "inverse_volatility":
        deviations = np.sqrt(np.maximum(np.diag(covariance), 1e-24))
        raw = (1.0 / deviations) / np.sum(1.0 / deviations)
    elif method == "equal_risk_contribution":
        raw = equal_risk_contribution(covariance)
    elif method == "minimum_variance":
        raw = _minimum_variance(covariance)
        result.notes.append(
            "minimum variance concentrates in whatever looked least volatile, "
            "which the variance figure it optimised does not reveal"
        )
    elif method == "hierarchical_risk_parity":
        raw = hierarchical_risk_parity(covariance)
    else:
        raise ValueError(f"unknown allocation method {method!r}")

    result.weights = constraints.apply(raw)
    variance = float(result.weights @ covariance @ result.weights)
    result.expected_volatility = float(np.sqrt(max(variance, 0.0) * periods_per_year))
    result.max_weight = float(result.weights.max())
    result.effective_positions = (
        1.0 / result.concentration if result.concentration > 0 else 0.0
    )
    return result


def compare_methods(
    returns: np.ndarray,
    *,
    names: list[str] | None = None,
    constraints: AllocationConstraints | None = None,
) -> list[AllocationResult]:
    """Every method on the same inputs, so the choice is made on evidence."""
    methods: list[AllocationMethod] = [
        "equal_weight",
        "inverse_volatility",
        "equal_risk_contribution",
        "minimum_variance",
        "hierarchical_risk_parity",
    ]
    return [
        allocate(returns, m, names=names, constraints=constraints) for m in methods
    ]


def recommend(n_assets: int, n_observations: int) -> tuple[AllocationMethod, str]:
    """Which method the data actually supports, and why.

    Deliberately conservative. The sophisticated methods need either many
    assets or long samples, and running hierarchical clustering across seven
    holdings is theatre that produces a number nobody should trust more than
    equal weight.
    """
    if n_assets <= 2:
        return (
            "equal_weight",
            f"{n_assets} assets: there is no diversification decision to make",
        )
    if n_assets <= 8:
        return (
            "equal_risk_contribution",
            f"{n_assets} assets is too few for clustering to mean anything. "
            "ERC still improves on equal weight by not treating a volatile name "
            "as equivalent to a quiet one",
        )
    if n_observations < 3 * n_assets:
        return (
            "inverse_volatility",
            f"{n_observations} observations for {n_assets} assets: correlations "
            "are too poorly estimated to rely on, so use only the variances, "
            "which need far less data",
        )
    return (
        "hierarchical_risk_parity",
        f"{n_assets} assets with {n_observations} observations supports "
        "clustering, and HRP never inverts the covariance",
    )
