"""Significance testing and effective sample size for dependent data.

Two related corrections live here, both addressing the same illusion: that a
long series of overlapping, autocorrelated observations carries as much
information as its length suggests.

**HAC standard errors** (Newey-West) widen the standard error to account for
serial correlation and heteroskedasticity. Without them, a t-statistic on daily
returns overstates significance, and the overstatement grows with the
autocorrelation.

**Effective sample size** answers the same question directly. Ten thousand
overlapping five-day returns are not ten thousand independent observations; they
are closer to two thousand. Reporting the raw count alongside the effective one
keeps the distinction visible rather than letting a large-looking n do work it
cannot support.

Nothing here reports a p-value without the effect size and interval beside it.
A p-value alone answers "probably not random", which is not the question that
decides whether to commit capital.

References:
  Newey & West (1987), "A Simple, Positive Semi-Definite, Heteroskedasticity and
    Autocorrelation Consistent Covariance Matrix", Econometrica 55(3).
  Lo (2002), "The Statistics of Sharpe Ratios", Financial Analysts Journal 58(4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from jarvis.research.validation import normal_cdf


@dataclass(frozen=True)
class SignificanceResult:
    """Effect size, uncertainty and significance, reported together."""

    effect_size: float
    standard_error: float
    t_statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    n_observations: int
    effective_observations: float
    method: str
    lags_used: int = 0

    @property
    def significant_at(self) -> float | None:
        for level in (0.001, 0.01, 0.05, 0.10):
            if self.p_value <= level:
                return level
        return None

    @property
    def information_loss(self) -> float:
        """How much of the nominal sample the dependence costs."""
        if self.n_observations == 0:
            return 0.0
        return 1.0 - self.effective_observations / self.n_observations

    def render(self) -> str:
        level = self.significant_at
        verdict = f"p<={level}" if level else "not significant"
        return (
            f"effect {self.effect_size:.6f} "
            f"[{self.ci_lower:.6f}, {self.ci_upper:.6f}]  "
            f"se {self.standard_error:.6f}  t {self.t_statistic:.2f}  "
            f"p {self.p_value:.4f} ({verdict})\n"
            f"  n={self.n_observations} effective={self.effective_observations:.0f} "
            f"({self.information_loss:.0%} lost to dependence)  "
            f"method={self.method}"
        )


def autocorrelation(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype="float64")
    n = x.size
    if lag <= 0 or lag >= n:
        return 1.0 if lag == 0 else 0.0
    centred = x - x.mean()
    denominator = float(np.dot(centred, centred))
    if denominator == 0:
        return 0.0
    return float(np.dot(centred[:-lag], centred[lag:]) / denominator)


def effective_sample_size(x: np.ndarray, max_lag: int | None = None) -> float:
    """Independent-equivalent observation count.

    Uses the standard variance-inflation form: n divided by one plus twice the
    sum of autocorrelations. Summation stops at the first non-positive
    autocorrelation (the initial-positive-sequence rule), which keeps noise in
    long lags from inflating or deflating the estimate.
    """
    x = np.asarray(x, dtype="float64")
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4:
        return float(n)

    max_lag = max_lag or min(n // 4, 200)
    total = 0.0
    for lag in range(1, max_lag + 1):
        rho = autocorrelation(x, lag)
        if rho <= 0:
            break
        total += rho

    inflation = 1.0 + 2.0 * total
    if inflation <= 0:
        return float(n)
    return float(min(n, n / inflation))


def overlapping_effective_size(n_observations: int, holding_periods: int) -> float:
    """Effective count when labels overlap by construction.

    A five-day forward return computed daily reuses four fifths of each window.
    This is the deterministic part of the dependence and is known in advance,
    unlike the estimated autocorrelation above.
    """
    if holding_periods <= 1:
        return float(n_observations)
    return float(n_observations) / float(holding_periods)


def newey_west_variance(x: np.ndarray, lags: int | None = None) -> tuple[float, int]:
    """HAC variance of the sample mean, plus the lag count used."""
    x = np.asarray(x, dtype="float64")
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4:
        return float(np.var(x, ddof=1) / max(n, 1)), 0

    # Newey-West rule of thumb for the truncation lag.
    if lags is None:
        lags = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lags = max(0, min(lags, n - 2))

    centred = x - x.mean()
    gamma0 = float(np.dot(centred, centred) / n)
    total = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)  # Bartlett kernel
        gamma = float(np.dot(centred[:-lag], centred[lag:]) / n)
        total += 2.0 * weight * gamma

    total = max(total, 1e-18)
    return total / n, lags


def mean_significance(
    x: np.ndarray,
    *,
    null_value: float = 0.0,
    method: str = "newey_west",
    confidence: float = 0.95,
    holding_periods: int = 1,
) -> SignificanceResult:
    """Test whether a mean differs from a null, accounting for dependence.

    `method="newey_west"` is the default because financial returns are both
    autocorrelated and heteroskedastic, and the IID standard error is
    consequently too small -- which biases every test toward declaring an edge.
    """
    values = np.asarray(x, dtype="float64")
    values = values[np.isfinite(values)]
    n = values.size
    if n < 4:
        raise ValueError(f"need at least 4 observations, got {n}")

    mean = float(values.mean())
    if method == "newey_west":
        variance, lags = newey_west_variance(values)
    elif method == "iid":
        variance, lags = float(np.var(values, ddof=1) / n), 0
    else:
        raise ValueError(f"unknown method {method!r}")

    standard_error = math.sqrt(max(variance, 1e-18))
    effect = mean - null_value
    t_stat = effect / standard_error
    p_value = 2.0 * (1.0 - normal_cdf(abs(t_stat)))

    from jarvis.research.validation import normal_ppf

    z = normal_ppf(1.0 - (1.0 - confidence) / 2.0)

    estimated = effective_sample_size(values)
    if holding_periods > 1:
        estimated = min(estimated, overlapping_effective_size(n, holding_periods))

    return SignificanceResult(
        effect_size=effect,
        standard_error=standard_error,
        t_statistic=t_stat,
        p_value=p_value,
        ci_lower=effect - z * standard_error,
        ci_upper=effect + z * standard_error,
        n_observations=n,
        effective_observations=estimated,
        method=method,
        lags_used=lags,
    )


def economic_significance(
    net_expectancy_bps: float,
    cost_bps: float,
    *,
    min_edge_bps: float = 15.0,
) -> tuple[bool, str]:
    """Whether an edge is large enough to matter after costs.

    Statistical and economic significance are different claims and both are
    required. An edge of a fifth of a basis point can be overwhelmingly
    significant on a long enough sample and still be worthless once a spread is
    paid, and that combination is common rather than exotic.
    """
    net_of_costs = net_expectancy_bps - cost_bps
    if net_of_costs <= 0:
        return False, (
            f"edge {net_expectancy_bps:.1f}bps does not survive {cost_bps:.1f}bps "
            "of costs"
        )
    if net_of_costs < min_edge_bps:
        return False, (
            f"edge {net_of_costs:.1f}bps after costs is below the "
            f"{min_edge_bps:.1f}bps minimum; too small to justify the risk"
        )
    return True, f"edge {net_of_costs:.1f}bps after costs clears the minimum"
