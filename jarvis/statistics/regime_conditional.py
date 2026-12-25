"""Regime-conditioned statistics: is the edge real, or is it one good year?

A strategy with a positive full-sample mean can be a strategy that worked in
2020 and lost money every other year. The unconditional average hides that
completely, and the unconditional confidence interval, computed on a sample the
strategy only had an edge in a fifth of, is not measuring what it appears to
measure.

This module partitions performance by regime and asks four separate questions:

**Does the edge survive in each regime?** Reported per regime with its own
interval and its own effective sample size, because a regime with 14
observations supports no conclusion regardless of what its mean is.

**Is the difference between regimes larger than noise?** Pairwise, with a
multiple-testing correction, because comparing five regimes is ten comparisons
and one of them will look significant by construction.

**How concentrated is the edge?** If one regime contributes 90% of the total,
the strategy is a bet on that regime occurring, and should be described that way
rather than as a general edge.

**Would random labels do as well?** The placebo. Regime labels are permuted in
blocks and the observed dispersion is compared against the permutation
distribution. This is the test that catches regime analysis itself overfitting.

Two traps this is built to avoid.

**Look-ahead in the regime definition.** Calling 2019 "low volatility" using a
quantile computed over 2016-2026 uses information from 2020 to label 2019.
`trailing_quantile_bins` labels each observation using only data available
before it, which is the only version that could have been traded.

**I.i.d. permutation of persistent labels.** Regimes last months. Shuffling
labels one at a time destroys that persistence and makes the real labelling look
far more significant than it is. The placebo permutes in circular blocks so the
null preserves regime durations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from jarvis.statistics.bootstrap import bootstrap_statistic
from jarvis.statistics.multiple_testing import benjamini_hochberg, holm
from jarvis.statistics.significance import (
    effective_sample_size,
    mean_significance,
)

__all__ = [
    "MIN_CREDIBLE_OBSERVATIONS",
    "RegimeComparison",
    "RegimeConditionalReport",
    "RegimeStatistics",
    "conditional_statistics",
    "edge_concentration",
    "regime_placebo_test",
    "trailing_quantile_bins",
]

# Below this a regime's mean is reported but never treated as evidence. Chosen
# so that a block bootstrap has something to resample and a 90% interval is
# certifiable; it is a floor, not a sufficiency threshold.
MIN_CREDIBLE_OBSERVATIONS = 30


# -- defining regimes without hindsight -------------------------------------


def trailing_quantile_bins(
    values: np.ndarray,
    *,
    n_bins: int = 3,
    min_history: int = 250,
    labels: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Bin a conditioning variable using only data available before each point.

    Calling a period "high volatility" with a quantile computed over the whole
    sample uses the future to label the past. A strategy could not have known in
    2019 that volatility was low relative to 2020, so a backtest conditioned
    that way is not reproducible in real time.

    Each observation is placed in a bin by its rank against the *preceding*
    history only. The first `min_history` observations get the label
    `"insufficient_history"` rather than a guess, and callers should exclude
    them rather than let them pool into a regime.
    """
    x = np.asarray(values, dtype="float64")
    if n_bins < 2:
        raise ValueError(f"need at least 2 bins, got {n_bins}")
    names = labels or tuple(f"q{i + 1}" for i in range(n_bins))
    if len(names) != n_bins:
        raise ValueError(f"{len(names)} labels for {n_bins} bins")

    out = np.full(x.size, "insufficient_history", dtype=object)
    edges = np.linspace(0, 1, n_bins + 1)[1:-1]
    for i in range(min_history, x.size):
        history = x[:i]
        history = history[np.isfinite(history)]
        if history.size < min_history or not np.isfinite(x[i]):
            continue
        cuts = np.quantile(history, edges)
        out[i] = names[int(np.searchsorted(cuts, x[i], side="right"))]
    return out


# -- per-regime results -----------------------------------------------------


@dataclass
class RegimeStatistics:
    """Performance within one regime, with its own uncertainty."""

    label: str
    n_observations: int
    effective_n: float
    mean: float
    median: float
    std: float
    ci_lower: float
    ci_upper: float
    hit_rate: float
    t_statistic: float
    p_value: float
    total_contribution: float

    @property
    def is_credible(self) -> bool:
        """Enough independent information to support any claim at all."""
        return (
            self.n_observations >= MIN_CREDIBLE_OBSERVATIONS
            and self.effective_n >= 10
        )

    @property
    def is_positive(self) -> bool:
        """Positive and the interval excludes zero. Credibility comes first."""
        return self.is_credible and self.ci_lower > 0

    @property
    def is_negative(self) -> bool:
        return self.is_credible and self.ci_upper < 0

    def render(self) -> str:
        if not self.is_credible:
            marker = "  [too few observations to judge]"
        elif self.is_positive:
            marker = "  [positive]"
        elif self.is_negative:
            marker = "  [NEGATIVE]"
        else:
            marker = "  [indistinguishable from zero]"
        return (
            f"  {self.label:<24} {self.mean:+.4%}  "
            f"CI [{self.ci_lower:+.4%}, {self.ci_upper:+.4%}]  "
            f"n={self.n_observations} (eff {self.effective_n:.0f})  "
            f"hit {self.hit_rate:.1%}{marker}"
        )


@dataclass
class RegimeComparison:
    """One pairwise difference between regimes."""

    left: str
    right: str
    difference: float
    p_value: float
    adjusted_p_value: float = float("nan")

    @property
    def is_significant(self) -> bool:
        """After correction, never before."""
        return bool(np.isfinite(self.adjusted_p_value) and self.adjusted_p_value < 0.05)


@dataclass
class RegimeConditionalReport:
    """The full picture: unconditional, per regime, and whether it means anything."""

    unconditional: RegimeStatistics
    per_regime: dict[str, RegimeStatistics] = field(default_factory=dict)
    comparisons: list[RegimeComparison] = field(default_factory=list)
    placebo_p_value: float | None = None
    concentration: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def credible_regimes(self) -> dict[str, RegimeStatistics]:
        return {k: v for k, v in self.per_regime.items() if v.is_credible}

    @property
    def positive_regimes(self) -> list[str]:
        return sorted(k for k, v in self.per_regime.items() if v.is_positive)

    @property
    def negative_regimes(self) -> list[str]:
        return sorted(k for k, v in self.per_regime.items() if v.is_negative)

    @property
    def is_regime_dependent(self) -> bool:
        """A real regime effect, not a story told about noise.

        Requires all three: a surviving pairwise difference after correction, a
        placebo that does not reproduce the dispersion, and at least two regimes
        with enough data to compare. Any one alone is not evidence.
        """
        if len(self.credible_regimes) < 2:
            return False
        if not any(c.is_significant for c in self.comparisons):
            return False
        return self.placebo_p_value is not None and self.placebo_p_value < 0.05

    @property
    def concentration_ratio(self) -> float:
        """Top regime's share against what an even split would give.

        A raw share is not comparable across regime counts -- with two regimes
        50% is the floor and with five it is a 2.5x concentration. This is 1.0
        when every regime contributes equally and rises as the result comes to
        rest on one of them.
        """
        n = len(self.per_regime)
        return self.concentration * n if n else 0.0

    @property
    def is_concentrated(self) -> bool:
        """One regime carries half again more than its even share."""
        return self.concentration_ratio > 1.5

    @property
    def is_broad(self) -> bool:
        """Positive in every regime that has enough data to judge."""
        credible = self.credible_regimes
        return bool(credible) and all(v.is_positive for v in credible.values())

    def verdict(self) -> str:
        """One line a human can act on."""
        credible = self.credible_regimes
        if not credible:
            return (
                "UNASSESSABLE: no regime has enough observations. The "
                "unconditional result may still be real, but nothing here "
                "supports or refutes regime dependence."
            )
        if self.is_broad:
            return (
                "BROAD: positive in every regime with enough data. The edge is "
                "not a bet on one environment."
            )
        if self.negative_regimes and self.positive_regimes:
            return (
                f"REGIME DEPENDENT: positive in {self.positive_regimes}, "
                f"negative in {self.negative_regimes}. Trading it "
                "unconditionally accepts the losing regimes to get the winning "
                "ones."
            )
        if self.is_concentrated:
            return (
                f"CONCENTRATED: {self.concentration:.0%} of the total edge comes "
                f"from a single regime, {self.concentration_ratio:.1f}x an even "
                "share. This is a bet on that regime occurring, and should be "
                "described as one."
            )
        if not self.positive_regimes:
            return (
                "NO REGIME CARRIES IT: no regime is individually positive. The "
                "unconditional mean is not supported by any subperiod."
            )
        return (
            f"PARTIAL: positive in {self.positive_regimes}, indistinguishable "
            "from zero elsewhere."
        )

    def render(self) -> str:
        lines = [
            "REGIME-CONDITIONED PERFORMANCE",
            "=" * 72,
            "unconditional:",
            self.unconditional.render(),
            "",
            "by regime:",
        ]
        lines.extend(
            self.per_regime[k].render() for k in sorted(self.per_regime)
        )
        if self.comparisons:
            lines.extend(["", "pairwise differences (multiple-testing corrected):"])
            for c in sorted(self.comparisons, key=lambda c: c.adjusted_p_value):
                flag = "  <- significant" if c.is_significant else ""
                lines.append(
                    f"  {c.left} vs {c.right}: {c.difference:+.4%}  "
                    f"p={c.p_value:.4f}  adjusted p={c.adjusted_p_value:.4f}{flag}"
                )
        lines.extend(
            [
                "",
                f"edge concentration    {self.concentration:.1%} from one "
                f"regime ({self.concentration_ratio:.2f}x an even share)",
            ]
        )
        if self.placebo_p_value is not None:
            verdict = (
                "real" if self.placebo_p_value < 0.05 else "NOT distinguishable"
            )
            lines.append(
                f"placebo (block-permuted labels)  p={self.placebo_p_value:.4f}  "
                f"[{verdict}]"
            )
        lines.extend(["", f"VERDICT: {self.verdict()}"])
        lines.extend(f"note  {n}" for n in self.notes)
        return "\n".join(lines)


# -- the computation --------------------------------------------------------


def _statistics_for(
    label: str, values: np.ndarray, grand_total: float, *, seed: int
) -> RegimeStatistics:
    n = values.size
    total = float(np.sum(values))
    contribution = total / grand_total if grand_total not in (0.0,) else 0.0

    if n < 8:
        # Too few even to bootstrap. Report the mean, certify nothing.
        return RegimeStatistics(
            label=label,
            n_observations=n,
            effective_n=float(n),
            mean=float(np.mean(values)) if n else 0.0,
            median=float(np.median(values)) if n else 0.0,
            std=float(np.std(values, ddof=1)) if n > 1 else 0.0,
            ci_lower=float("-inf"),
            ci_upper=float("inf"),
            hit_rate=float(np.mean(values > 0)) if n else 0.0,
            t_statistic=float("nan"),
            p_value=float("nan"),
            total_contribution=contribution,
        )

    try:
        boot = bootstrap_statistic(
            values,
            np.mean,
            method="moving_block",
            confidence=0.95,
            interval="bca",
            seed=seed,
        )
        lower, upper = boot.lower, boot.upper
    except ValueError:
        lower, upper = float("-inf"), float("inf")

    significance = mean_significance(values)
    return RegimeStatistics(
        label=label,
        n_observations=n,
        effective_n=float(effective_sample_size(values)),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        std=float(np.std(values, ddof=1)),
        ci_lower=float(lower),
        ci_upper=float(upper),
        hit_rate=float(np.mean(values > 0)),
        t_statistic=significance.t_statistic,
        p_value=significance.p_value,
        total_contribution=contribution,
    )


def edge_concentration(per_regime: dict[str, RegimeStatistics]) -> float:
    """Share of total positive contribution coming from the single best regime.

    Uses absolute contributions so that a large negative regime does not flatter
    the number by cancelling a large positive one. A value near 1 means the
    result rests on one environment.
    """
    magnitudes = {
        k: abs(v.total_contribution) for k, v in per_regime.items()
    }
    total = sum(magnitudes.values())
    if total <= 0:
        return 0.0
    return max(magnitudes.values()) / total


def _circular_block_permutation(
    labels: np.ndarray, block_length: int, rng: np.random.Generator
) -> np.ndarray:
    """Permute labels in contiguous blocks, preserving regime persistence.

    An i.i.d. shuffle destroys the fact that regimes last months, which makes
    the real labelling look far more informative than it is. Rotating and
    reassembling blocks keeps the run-length structure under the null.
    """
    n = labels.size
    n_blocks = max(1, int(np.ceil(n / block_length)))
    starts = rng.integers(0, n, size=n_blocks)
    pieces = [
        np.take(labels, np.arange(s, s + block_length) % n, mode="wrap")
        for s in starts
    ]
    return np.concatenate(pieces)[:n]


def regime_placebo_test(
    returns: np.ndarray,
    labels: np.ndarray,
    *,
    n_permutations: int = 1000,
    block_length: int | None = None,
    seed: int = 42,
) -> float:
    """How often do permuted labels separate the data as well as the real ones?

    The statistic is the spread of per-regime means. If randomly rotated labels
    produce as much spread as the genuine ones, the regime analysis has
    discovered nothing -- any partition of a noisy series into groups produces
    groups with different means.
    """
    r = np.asarray(returns, dtype="float64")
    lab = np.asarray(labels, dtype=object)
    if r.size != lab.size:
        raise ValueError(f"{r.size} returns for {lab.size} labels")

    def dispersion(assignment: np.ndarray) -> float:
        means = [
            float(np.mean(r[assignment == u]))
            for u in np.unique(assignment)
            if int(np.sum(assignment == u)) >= 8
        ]
        return float(np.std(means)) if len(means) >= 2 else 0.0

    observed = dispersion(lab)
    if observed == 0.0:
        return 1.0

    # Default block length from the labels' own persistence, so the null keeps
    # runs of the length actually observed.
    if block_length is None:
        changes = int(np.sum(lab[1:] != lab[:-1]))
        block_length = max(2, int(round(lab.size / max(changes, 1))))

    rng = np.random.default_rng(seed)
    at_least_as_extreme = 0
    for _ in range(n_permutations):
        permuted = _circular_block_permutation(lab, block_length, rng)
        if dispersion(permuted) >= observed:
            at_least_as_extreme += 1
    # The +1 convention: the observed labelling is itself one of the possible
    # arrangements, so a p-value of exactly zero is not attainable.
    return (at_least_as_extreme + 1) / (n_permutations + 1)


def conditional_statistics(
    returns: np.ndarray,
    labels: np.ndarray,
    *,
    exclude: tuple[str, ...] = ("insufficient_history",),
    run_placebo: bool = True,
    n_permutations: int = 1000,
    correction: str = "holm",
    seed: int = 42,
) -> RegimeConditionalReport:
    """Partition performance by regime and test whether the split means anything.

    `correction` is chosen in advance by purpose, never after seeing the
    answers: `holm` controls the probability of any false claim and is right
    when a single regime difference would change the decision; `bh` controls the
    expected proportion of false claims and is right when screening many regimes
    for follow-up.
    """
    r = np.asarray(returns, dtype="float64")
    lab = np.asarray(labels, dtype=object)
    if r.size != lab.size:
        raise ValueError(f"{r.size} returns for {lab.size} labels")

    keep = np.array([v not in exclude for v in lab], dtype=bool)
    keep &= np.isfinite(r)
    r, lab = r[keep], lab[keep]

    notes: list[str] = []
    dropped = int(np.sum(~keep))
    if dropped:
        notes.append(
            f"{dropped} observations excluded ({', '.join(exclude)} or non-finite)"
        )
    if r.size == 0:
        empty = _statistics_for("unconditional", r, 1.0, seed=seed)
        return RegimeConditionalReport(
            unconditional=empty, notes=[*notes, "no observations remain"]
        )

    grand_total = float(np.sum(np.abs(r))) or 1.0
    unconditional = _statistics_for("unconditional", r, grand_total, seed=seed)

    per_regime: dict[str, RegimeStatistics] = {}
    for name in sorted({str(v) for v in lab}):
        values = r[lab == name]
        per_regime[name] = _statistics_for(name, values, grand_total, seed=seed)

    thin = [k for k, v in per_regime.items() if not v.is_credible]
    if thin:
        notes.append(
            f"reported but not treated as evidence (under "
            f"{MIN_CREDIBLE_OBSERVATIONS} observations or effective n below 10): "
            f"{', '.join(sorted(thin))}"
        )

    # Pairwise differences, credible regimes only. Comparing against a regime
    # with 12 observations produces a p-value that means nothing.
    credible = sorted(k for k, v in per_regime.items() if v.is_credible)
    comparisons: list[RegimeComparison] = []
    for i, left in enumerate(credible):
        for right in credible[i + 1 :]:
            a, b = r[lab == left], r[lab == right]
            comparisons.append(
                RegimeComparison(
                    left=left,
                    right=right,
                    difference=float(np.mean(a) - np.mean(b)),
                    p_value=_welch_p_value(a, b),
                )
            )

    if comparisons:
        raw = [c.p_value for c in comparisons]
        adjusted = (
            holm(raw).adjusted
            if correction == "holm"
            else benjamini_hochberg(raw).adjusted
        )
        for comparison, value in zip(comparisons, adjusted, strict=True):
            comparison.adjusted_p_value = float(value)
        notes.append(
            f"{len(comparisons)} pairwise comparisons corrected by "
            f"{'Holm' if correction == 'holm' else 'Benjamini-Hochberg'}"
        )

    placebo = (
        regime_placebo_test(
            r, lab, n_permutations=n_permutations, seed=seed
        )
        if run_placebo and len(credible) >= 2
        else None
    )
    if run_placebo and placebo is None:
        notes.append(
            "placebo not run: fewer than two regimes have enough observations"
        )

    return RegimeConditionalReport(
        unconditional=unconditional,
        per_regime=per_regime,
        comparisons=comparisons,
        placebo_p_value=placebo,
        concentration=edge_concentration(per_regime),
        notes=notes,
    )


def _welch_p_value(a: np.ndarray, b: np.ndarray) -> float:
    """Welch's t-test, HAC-corrected for the dependence within each group.

    Plain Welch assumes independent observations; returns inside a regime are
    autocorrelated, so the IID standard error is too small and every comparison
    tilts toward declaring a difference.

    `newey_west_variance` already returns the variance **of the sample mean** --
    the division by n happens inside it. Dividing again by the effective sample
    size, as an earlier version of this function did, shrinks the standard error
    by another factor of sqrt(n_eff) and produces p-values of 0.0000 on data a
    block permutation cannot distinguish from noise. The two variances are
    summed directly.
    """
    from jarvis.research.validation import normal_cdf
    from jarvis.statistics.significance import newey_west_variance

    if a.size < 8 or b.size < 8:
        return float("nan")
    var_mean_a, _ = newey_west_variance(a)
    var_mean_b, _ = newey_west_variance(b)
    se = np.sqrt(var_mean_a + var_mean_b)
    if se <= 0 or not np.isfinite(se):
        return float("nan")
    t = (float(np.mean(a)) - float(np.mean(b))) / se
    return float(2.0 * (1.0 - normal_cdf(abs(t))))
