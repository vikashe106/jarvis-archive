"""Bootstrap resampling for dependent data.

Financial return series violate the independence assumption that ordinary
bootstrap and textbook confidence intervals rest on. Returns are serially
correlated, volatility clusters, and holding periods overlap. An IID bootstrap
resamples that structure away and produces intervals far too narrow -- which is
the specific error that makes a marginal strategy look decisively profitable.

Three resamplers are provided, in increasing sophistication:

**Moving block** (Kunsch 1989) draws fixed-length contiguous blocks. Simple and
adequate for most uses, but the fixed block length imposes an artificial
periodicity and the endpoints are under-sampled.

**Stationary** (Politis & Romano 1994) draws blocks of geometrically distributed
length, which makes the resampled series stationary and removes the dependence
on one arbitrary block length.

**Circular block** wraps the series, so every observation has an equal chance of
appearing -- correcting the moving block's endpoint bias.

Block length matters more than the choice between them. `optimal_block_length`
implements the Politis & White (2004) automatic selection rather than leaving it
to a guess.

References:
  Kunsch (1989), "The Jackknife and the Bootstrap for General Stationary
    Observations", Annals of Statistics 17(3).
  Politis & Romano (1994), "The Stationary Bootstrap", JASA 89(428).
  Politis & White (2004), "Automatic Block-Length Selection for the Dependent
    Bootstrap", Econometric Reviews 23(1).
  Efron (1987), "Better Bootstrap Confidence Intervals", JASA 82(397). [BCa]
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

BootstrapMethod = Literal["moving_block", "stationary", "circular", "iid"]


@dataclass(frozen=True)
class BootstrapResult:
    """Resampled statistic distribution and the interval derived from it."""

    point_estimate: float
    lower: float
    upper: float
    confidence: float
    method: str
    interval_method: str
    n_resamples: int
    n_observations: int
    block_length: int | None
    distribution: np.ndarray

    @property
    def excludes_zero(self) -> bool:
        return self.lower > 0 or self.upper < 0

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def probability_above(self, threshold: float = 0.0) -> float:
        """Share of resampled statistics above a threshold."""
        if self.distribution.size == 0:
            return float("nan")
        return float(np.mean(self.distribution > threshold))

    def percentile(self, q: float) -> float:
        return float(np.percentile(self.distribution, q))

    def summary(self) -> dict[str, object]:
        return {
            "point_estimate": self.point_estimate,
            "ci_lower": self.lower,
            "ci_upper": self.upper,
            "confidence": self.confidence,
            "resampling_method": self.method,
            "interval_method": self.interval_method,
            "block_length": self.block_length,
            "n_resamples": self.n_resamples,
            "n_observations": self.n_observations,
            "excludes_zero": self.excludes_zero,
        }


def optimal_block_length(x: np.ndarray, max_lag: int | None = None) -> int:
    """Automatic block length (Politis & White 2004, simplified).

    Uses the autocorrelation structure to pick a length rather than defaulting
    to a round number. A block far shorter than the dependence in the data
    breaks the very structure the block bootstrap exists to preserve.
    """
    x = np.asarray(x, dtype="float64")
    n = x.size
    if n < 16:
        return max(1, n // 4)

    max_lag = max_lag or min(int(math.ceil(2 * math.sqrt(n))), n // 3)
    centred = x - x.mean()
    variance = float(np.dot(centred, centred) / n)
    if variance <= 0:
        return max(1, int(round(n ** (1 / 3))))

    # Significance band for autocorrelations (Politis & White use 2*sqrt(log10 n / n)).
    threshold = 2.0 * math.sqrt(math.log10(n) / n)
    significant_lag = 0
    for lag in range(1, max_lag + 1):
        rho = float(np.dot(centred[:-lag], centred[lag:]) / (n * variance))
        if abs(rho) > threshold:
            significant_lag = lag

    # Rule of thumb: block length scales with n^(1/3) and observed dependence.
    base = max(1, int(round(n ** (1 / 3))))
    return int(min(max(base, 2 * significant_lag), max(2, n // 4)))


def _moving_block_indices(
    n: int, block_length: int, rng: np.random.Generator
) -> np.ndarray:
    n_blocks = int(math.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=n_blocks)
    return np.concatenate([np.arange(s, s + block_length) for s in starts])[:n]


def _circular_block_indices(
    n: int, block_length: int, rng: np.random.Generator
) -> np.ndarray:
    """Wraps at the end, so no observation is under-sampled."""
    n_blocks = int(math.ceil(n / block_length))
    starts = rng.integers(0, n, size=n_blocks)
    return np.concatenate(
        [np.arange(s, s + block_length) % n for s in starts]
    )[:n]


def _stationary_indices(
    n: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    """Geometric block lengths (Politis & Romano).

    Removes the dependence on one arbitrary block length: the expected length is
    specified, but each block is drawn, so no single periodicity is imposed.
    """
    p = 1.0 / max(mean_block, 1.0)
    indices = np.empty(n, dtype="int64")
    i = 0
    current = int(rng.integers(0, n))
    while i < n:
        indices[i] = current
        i += 1
        if rng.random() < p:
            current = int(rng.integers(0, n))
        else:
            current = (current + 1) % n
    return indices


def resample_indices(
    n: int,
    method: BootstrapMethod,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if method == "iid":
        return rng.integers(0, n, size=n)
    if method == "moving_block":
        return _moving_block_indices(n, block_length, rng)
    if method == "circular":
        return _circular_block_indices(n, block_length, rng)
    if method == "stationary":
        return _stationary_indices(n, float(block_length), rng)
    raise ValueError(f"unknown bootstrap method {method!r}")


def bootstrap_statistic(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    method: BootstrapMethod = "stationary",
    block_length: int | None = None,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    interval: Literal["percentile", "basic", "bca"] = "bca",
    seed: int = 42,
) -> BootstrapResult:
    """Bootstrap any statistic, with a dependence-aware resampler.

    `interval="bca"` (bias-corrected and accelerated, Efron 1987) adjusts for
    skew in the bootstrap distribution and for bias in the estimator. Sharpe
    ratios and profit factors are both skewed, so a plain percentile interval is
    mis-centred for exactly the statistics that matter here.
    """
    x = np.asarray(data, dtype="float64")
    x = x[np.isfinite(x)]
    n = x.size
    if n < 8:
        raise ValueError(f"need at least 8 observations to bootstrap, got {n}")

    if method == "iid":
        chosen_block = 1
    else:
        chosen_block = block_length or optimal_block_length(x)

    rng = np.random.default_rng(seed)
    point = float(statistic(x))

    draws = np.empty(n_resamples, dtype="float64")
    for i in range(n_resamples):
        idx = resample_indices(n, method, chosen_block, rng)
        draws[i] = statistic(x[idx])

    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        raise ValueError("every bootstrap resample produced a non-finite statistic")

    alpha = 1.0 - confidence
    if interval == "percentile":
        lower = float(np.percentile(draws, 100 * alpha / 2))
        upper = float(np.percentile(draws, 100 * (1 - alpha / 2)))
    elif interval == "basic":
        # Reflects the distribution about the point estimate.
        lo = float(np.percentile(draws, 100 * (1 - alpha / 2)))
        hi = float(np.percentile(draws, 100 * alpha / 2))
        lower, upper = 2 * point - lo, 2 * point - hi
    elif interval == "bca":
        lower, upper = _bca_interval(x, draws, point, statistic, alpha)
    else:
        raise ValueError(f"unknown interval method {interval!r}")

    return BootstrapResult(
        point_estimate=point,
        lower=lower,
        upper=upper,
        confidence=confidence,
        method=method,
        interval_method=interval,
        n_resamples=int(draws.size),
        n_observations=n,
        block_length=None if method == "iid" else chosen_block,
        distribution=draws,
    )


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _normal_ppf(p: float) -> float:
    from jarvis.research.validation import normal_ppf

    return normal_ppf(p)


def _bca_interval(
    x: np.ndarray,
    draws: np.ndarray,
    point: float,
    statistic: Callable[[np.ndarray], float],
    alpha: float,
) -> tuple[float, float]:
    """Bias-corrected and accelerated interval.

    Falls back to percentile when the acceleration cannot be estimated, rather
    than producing a silently wrong interval.
    """
    proportion_below = float(np.mean(draws < point))
    if proportion_below <= 0.0 or proportion_below >= 1.0:
        return (
            float(np.percentile(draws, 100 * alpha / 2)),
            float(np.percentile(draws, 100 * (1 - alpha / 2))),
        )
    z0 = _normal_ppf(proportion_below)

    # Jackknife acceleration. Capped for cost: the estimate stabilises quickly
    # and a full leave-one-out pass on a long series is wasteful.
    n = x.size
    max_jack = min(n, 500)
    step = max(1, n // max_jack)
    jack = np.array(
        [statistic(np.delete(x, i)) for i in range(0, n, step)], dtype="float64"
    )
    jack = jack[np.isfinite(jack)]
    if jack.size < 3:
        return (
            float(np.percentile(draws, 100 * alpha / 2)),
            float(np.percentile(draws, 100 * (1 - alpha / 2))),
        )
    jack_mean = jack.mean()
    diff = jack_mean - jack
    denominator = 6.0 * (float(np.sum(diff**2)) ** 1.5)
    acceleration = 0.0 if denominator == 0 else float(np.sum(diff**3)) / denominator

    def adjusted(z: float) -> float:
        value = z0 + (z0 + z) / max(1e-12, 1.0 - acceleration * (z0 + z))
        return float(np.clip(_normal_cdf(value) * 100.0, 0.0, 100.0))

    lower_pct = adjusted(_normal_ppf(alpha / 2))
    upper_pct = adjusted(_normal_ppf(1 - alpha / 2))
    if lower_pct >= upper_pct:
        lower_pct, upper_pct = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return (
        float(np.percentile(draws, lower_pct)),
        float(np.percentile(draws, upper_pct)),
    )


# -- common statistics ------------------------------------------------------


def mean_statistic(x: np.ndarray) -> float:
    return float(np.mean(x))


def sharpe_statistic(x: np.ndarray, periods_per_year: int = 252) -> float:
    sd = float(np.std(x, ddof=1))
    return 0.0 if sd == 0 else float(np.mean(x) / sd * math.sqrt(periods_per_year))


def profit_factor_statistic(x: np.ndarray) -> float:
    gains = float(np.sum(x[x > 0]))
    losses = float(abs(np.sum(x[x < 0])))
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return gains / losses


def win_rate_statistic(x: np.ndarray) -> float:
    return float(np.mean(x > 0))


def max_drawdown_statistic(x: np.ndarray) -> float:
    """Max drawdown of the equity path implied by a return series."""
    equity = np.cumprod(1.0 + x)
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1.0))
