"""Permutation and placebo tests.

The question these answer is deliberately hostile: would a strategy that knows
nothing have produced a result this good?

A backtest returning 30% a year sounds like evidence until you discover that
randomly picking the same number of names from the same universe, at the same
times, returns 28%. That gap -- not the headline -- is what the strategy
contributed. In a rising market with a survivorship-corrected universe, random
long-only selection is a surprisingly strong competitor, and a strategy that
cannot beat it has demonstrated nothing.

Three placebos, each destroying a different claim:

**Signal shuffling** keeps the number and timing of trades but randomises which
names were chosen. Destroys selection skill; preserves market exposure and
trade count. This is the one that catches "the strategy is just beta".

**Timing shuffling** keeps the names but randomises when they were held.
Destroys timing skill; preserves selection.

**Sign flipping** randomly negates returns, which is the sharpest test of
whether an apparent mean is distinguishable from a symmetric null.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PlaceboResult:
    """Observed statistic against a distribution of null versions."""

    test: str
    observed: float
    null_mean: float
    null_std: float
    p_value: float
    percentile_rank: float
    n_permutations: int
    null_distribution: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))

    @property
    def beats_placebo(self) -> bool:
        """Conventional threshold, stated explicitly rather than implied."""
        return self.p_value < 0.05

    @property
    def edge_over_null(self) -> float:
        return self.observed - self.null_mean

    def render(self) -> str:
        verdict = "beats placebo" if self.beats_placebo else "INDISTINGUISHABLE"
        return (
            f"{self.test}: observed {self.observed:.5f} vs null mean "
            f"{self.null_mean:.5f} (sd {self.null_std:.5f})\n"
            f"  edge over null {self.edge_over_null:+.5f}  "
            f"percentile {self.percentile_rank:.1f}  p={self.p_value:.4f}  "
            f"-> {verdict}"
        )


def _summarise(
    test: str, observed: float, null: np.ndarray, n_permutations: int
) -> PlaceboResult:
    null = null[np.isfinite(null)]
    if null.size == 0:
        raise ValueError("every permutation produced a non-finite statistic")
    # One-sided: how often does a strategy with no skill do at least this well?
    # The +1 correction keeps the p-value from ever being exactly zero, which
    # would claim more certainty than a finite number of permutations supports.
    p_value = float((np.sum(null >= observed) + 1) / (null.size + 1))
    return PlaceboResult(
        test=test,
        observed=float(observed),
        null_mean=float(np.mean(null)),
        null_std=float(np.std(null, ddof=1)) if null.size > 1 else 0.0,
        p_value=p_value,
        percentile_rank=float(np.mean(null < observed) * 100.0),
        n_permutations=int(null.size),
        null_distribution=null,
    )


def sign_flip_test(
    returns: np.ndarray,
    statistic: Callable[[np.ndarray], float] | None = None,
    *,
    n_permutations: int = 2000,
    seed: int = 42,
) -> PlaceboResult:
    """Randomly negate returns to test a symmetric null.

    Preserves the magnitude distribution exactly, so it isolates whether the
    *sign* pattern carries information.
    """
    x = np.asarray(returns, dtype="float64")
    x = x[np.isfinite(x)]
    if x.size < 20:
        raise ValueError(f"need at least 20 observations, got {x.size}")

    statistic = statistic or (lambda a: float(np.mean(a)))
    observed = float(statistic(x))
    rng = np.random.default_rng(seed)

    null = np.empty(n_permutations, dtype="float64")
    for i in range(n_permutations):
        signs = rng.choice([-1.0, 1.0], size=x.size)
        null[i] = statistic(x * signs)
    return _summarise("Sign-flip placebo", observed, null, n_permutations)


def shuffle_selection_test(
    candidate_returns: np.ndarray,
    n_selected: int,
    observed_return: float,
    *,
    n_permutations: int = 2000,
    seed: int = 42,
) -> PlaceboResult:
    """Random selection from the same universe at the same times.

    `candidate_returns` is (periods x candidates) of the returns available to
    choose from. The null picks `n_selected` at random each period.

    This is the placebo that matters most for a long-only strategy in a rising
    market: it holds market exposure, trade count and universe constant, so
    whatever remains is selection skill and nothing else.
    """
    matrix = np.asarray(candidate_returns, dtype="float64")
    if matrix.ndim != 2:
        raise ValueError("candidate_returns must be 2-D (periods x candidates)")
    periods, candidates = matrix.shape
    if n_selected < 1 or n_selected > candidates:
        raise ValueError(
            f"n_selected must be in [1, {candidates}], got {n_selected}"
        )

    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype="float64")
    for i in range(n_permutations):
        total = 1.0
        for period in range(periods):
            row = matrix[period]
            usable = np.flatnonzero(np.isfinite(row))
            if usable.size == 0:
                continue
            take = min(n_selected, usable.size)
            picked = rng.choice(usable, size=take, replace=False)
            total *= 1.0 + float(np.mean(row[picked]))
        null[i] = total - 1.0
    return _summarise("Random-selection placebo", observed_return, null, n_permutations)


def shuffle_timing_test(
    strategy_returns: np.ndarray,
    market_returns: np.ndarray,
    *,
    n_permutations: int = 2000,
    seed: int = 42,
) -> PlaceboResult:
    """Randomise when exposure was taken, holding how much constant.

    Keeps the strategy's exposure profile and shuffles its position in time, so
    it tests timing skill specifically. A strategy whose returns come from being
    invested rather than from being invested *then* fails this.
    """
    strategy = np.asarray(strategy_returns, dtype="float64")
    market = np.asarray(market_returns, dtype="float64")
    n = min(strategy.size, market.size)
    if n < 20:
        raise ValueError(f"need at least 20 aligned observations, got {n}")
    strategy, market = strategy[:n], market[:n]

    # Exposure implied by the strategy relative to the market each period.
    with np.errstate(divide="ignore", invalid="ignore"):
        exposure = np.where(np.abs(market) > 1e-9, strategy / market, 0.0)
    exposure = np.clip(np.nan_to_num(exposure), -3.0, 3.0)

    observed = float(np.prod(1.0 + strategy) - 1.0)
    rng = np.random.default_rng(seed)

    null = np.empty(n_permutations, dtype="float64")
    for i in range(n_permutations):
        shuffled = rng.permutation(exposure)
        null[i] = float(np.prod(1.0 + shuffled * market) - 1.0)
    return _summarise("Random-timing placebo", observed, null, n_permutations)


def contribution_concentration(
    pnl_by_symbol: dict[str, float],
) -> dict[str, float]:
    """How much of the profit came from how few names.

    A strategy whose entire result rests on three securities has not
    demonstrated a general effect; it has found three securities. Reported as
    shares of *gross* profit so that offsetting losses cannot disguise the
    concentration.
    """
    if not pnl_by_symbol:
        return {}
    gains = sorted(
        (v for v in pnl_by_symbol.values() if v > 0), reverse=True
    )
    total_gain = sum(gains)
    if total_gain <= 0:
        return {"top_1_share": 0.0, "top_5_share": 0.0, "top_10_share": 0.0,
                "n_profitable": 0.0, "gross_profit": 0.0}
    return {
        "top_1_share": gains[0] / total_gain,
        "top_5_share": sum(gains[:5]) / total_gain,
        "top_10_share": sum(gains[:10]) / total_gain,
        "n_profitable": float(len(gains)),
        "gross_profit": float(total_gain),
    }


def concentration_warning(
    concentration: dict[str, float],
    *,
    max_top_1: float = 0.35,
    max_top_5: float = 0.70,
) -> str | None:
    """Flag a result carried by too few names."""
    if not concentration:
        return None
    top1 = concentration.get("top_1_share", 0.0)
    top5 = concentration.get("top_5_share", 0.0)
    if top1 > max_top_1:
        return (
            f"a single security produced {top1:.0%} of gross profit; the result "
            "is that security, not the strategy"
        )
    if top5 > max_top_5:
        return (
            f"five securities produced {top5:.0%} of gross profit; the effect "
            "is not broad"
        )
    return None
