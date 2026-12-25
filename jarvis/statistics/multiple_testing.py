"""Multiple-hypothesis correction.

This project will test many ideas. Once it has, a raw p-value stops meaning what
it appears to mean: test twenty independent nulls at 5% and one will clear the
bar by construction. The research ledger counts hypotheses precisely so these
corrections can be applied with the real number rather than a flattering one.

Four families, with different guarantees:

**Bonferroni** controls the family-wise error rate by brute force. Correct but
so conservative on large families that it rejects real effects.

**Holm** controls the same thing with strictly more power. There is no reason to
prefer Bonferroni when Holm is available, so it is the default FWER method.

**Benjamini-Hochberg** controls the false *discovery* rate instead: the expected
share of rejections that are wrong. The right choice for screening many
strategies where a few false positives are tolerable because shadow trading will
catch them.

**White's Reality Check and Hansen's SPA** answer a different question -- whether
the *best* of a family beats a benchmark, accounting for the search itself.
That is the question actually being asked when the best backtest of thirty is
presented, and neither Holm nor BH answers it.

Choosing the method after seeing which one gives the desired answer defeats all
of them. `recommend_method` states the rule in advance.

References:
  Holm (1979), "A Simple Sequentially Rejective Multiple Test Procedure",
    Scandinavian Journal of Statistics 6(2).
  Benjamini & Hochberg (1995), "Controlling the False Discovery Rate", JRSS-B
    57(1).
  White (2000), "A Reality Check for Data Snooping", Econometrica 68(5).
  Hansen (2005), "A Test for Superior Predictive Ability", JBES 23(4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

CorrectionMethod = Literal["bonferroni", "holm", "benjamini_hochberg", "none"]


@dataclass(frozen=True)
class CorrectionResult:
    """Adjusted p-values and which hypotheses survive."""

    method: str
    alpha: float
    p_values: tuple[float, ...]
    adjusted: tuple[float, ...]
    rejected: tuple[bool, ...]
    labels: tuple[str, ...] = ()

    @property
    def n_tested(self) -> int:
        return len(self.p_values)

    @property
    def n_rejected(self) -> int:
        return sum(self.rejected)

    def surviving(self) -> list[str]:
        if not self.labels:
            return [str(i) for i, r in enumerate(self.rejected) if r]
        return [label for label, r in zip(self.labels, self.rejected, strict=True) if r]

    def render(self) -> str:
        lines = [
            f"{self.method} correction at alpha={self.alpha}",
            f"  tested {self.n_tested}, survived {self.n_rejected}",
        ]
        labels = self.labels or tuple(str(i) for i in range(self.n_tested))
        for label, raw, adj, rej in zip(
            labels, self.p_values, self.adjusted, self.rejected, strict=True
        ):
            mark = "PASS" if rej else "    "
            lines.append(f"  {mark}  {label:<28} p={raw:.4f}  adj={adj:.4f}")
        return "\n".join(lines)


def bonferroni(p_values, alpha: float = 0.05, labels=()) -> CorrectionResult:
    p = np.asarray(list(p_values), dtype="float64")
    n = p.size
    adjusted = np.minimum(p * n, 1.0)
    return CorrectionResult(
        method="bonferroni",
        alpha=alpha,
        p_values=tuple(p.tolist()),
        adjusted=tuple(adjusted.tolist()),
        rejected=tuple((adjusted <= alpha).tolist()),
        labels=tuple(labels),
    )


def holm(p_values, alpha: float = 0.05, labels=()) -> CorrectionResult:
    """Holm-Bonferroni. Strictly more powerful than Bonferroni, same guarantee."""
    p = np.asarray(list(p_values), dtype="float64")
    n = p.size
    order = np.argsort(p)
    adjusted = np.empty(n, dtype="float64")

    running_max = 0.0
    for rank, idx in enumerate(order):
        value = (n - rank) * p[idx]
        running_max = max(running_max, value)  # enforce monotonicity
        adjusted[idx] = min(running_max, 1.0)

    return CorrectionResult(
        method="holm",
        alpha=alpha,
        p_values=tuple(p.tolist()),
        adjusted=tuple(adjusted.tolist()),
        rejected=tuple((adjusted <= alpha).tolist()),
        labels=tuple(labels),
    )


def benjamini_hochberg(p_values, alpha: float = 0.05, labels=()) -> CorrectionResult:
    """Controls the expected proportion of false discoveries.

    Assumes independence or positive dependence. Strategy p-values are usually
    positively dependent (they share a market), which is the case BH tolerates.
    """
    p = np.asarray(list(p_values), dtype="float64")
    n = p.size
    order = np.argsort(p)
    adjusted = np.empty(n, dtype="float64")

    running_min = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        value = p[idx] * n / (rank + 1)
        running_min = min(running_min, value)  # enforce monotonicity
        adjusted[idx] = min(running_min, 1.0)

    return CorrectionResult(
        method="benjamini_hochberg",
        alpha=alpha,
        p_values=tuple(p.tolist()),
        adjusted=tuple(adjusted.tolist()),
        rejected=tuple((adjusted <= alpha).tolist()),
        labels=tuple(labels),
    )


def correct(
    p_values,
    method: CorrectionMethod = "holm",
    alpha: float = 0.05,
    labels=(),
) -> CorrectionResult:
    if method == "bonferroni":
        return bonferroni(p_values, alpha, labels)
    if method == "holm":
        return holm(p_values, alpha, labels)
    if method == "benjamini_hochberg":
        return benjamini_hochberg(p_values, alpha, labels)
    if method == "none":
        p = tuple(float(v) for v in p_values)
        return CorrectionResult(
            method="none",
            alpha=alpha,
            p_values=p,
            adjusted=p,
            rejected=tuple(v <= alpha for v in p),
            labels=tuple(labels),
        )
    raise ValueError(f"unknown correction method {method!r}")


def recommend_method(n_hypotheses: int, purpose: str) -> CorrectionMethod:
    """State the method in advance, so it cannot be chosen to suit the answer.

    Screening tolerates false positives because shadow trading filters them.
    A promotion decision commits capital, so it takes the stricter guarantee.
    """
    if purpose == "promotion":
        return "holm"
    if purpose == "screening":
        return "benjamini_hochberg" if n_hypotheses >= 10 else "holm"
    return "holm"


# -- data-snooping tests ----------------------------------------------------


@dataclass(frozen=True)
class SnoopingResult:
    """Whether the best of a family beats the benchmark, given the search."""

    test: str
    best_label: str
    best_statistic: float
    p_value: float
    n_models: int
    n_observations: int
    n_bootstrap: int
    block_length: int
    notes: list[str] = field(default_factory=list)

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def render(self) -> str:
        verdict = "SIGNIFICANT" if self.significant else "not significant"
        return (
            f"{self.test}: best={self.best_label} "
            f"stat={self.best_statistic:.5f} p={self.p_value:.4f} "
            f"({verdict}; {self.n_models} models, {self.n_observations} obs)"
        )


def _stationary_bootstrap_indices(
    n: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty(n, dtype="int64")
    current = int(rng.integers(0, n))
    for i in range(n):
        idx[i] = current
        current = (
            int(rng.integers(0, n)) if rng.random() < p else (current + 1) % n
        )
    return idx


def reality_check(
    performance: np.ndarray,
    labels: list[str] | None = None,
    *,
    n_bootstrap: int = 1000,
    block_length: int | None = None,
    seed: int = 42,
) -> SnoopingResult:
    """White's Reality Check.

    `performance` is (observations x models) of per-period outperformance
    against the benchmark -- for strategies, excess return per period.

    The null is that the *best* model has no expected outperformance. Comparing
    the observed best against a bootstrap distribution of the best under the
    null is what accounts for having searched, which a per-model p-value cannot.
    """
    perf = np.asarray(performance, dtype="float64")
    if perf.ndim != 2:
        raise ValueError("performance must be 2-D (observations x models)")
    n, k = perf.shape
    if n < 20 or k < 1:
        raise ValueError(f"need >=20 observations and >=1 model, got {n}x{k}")

    labels = labels or [f"model_{i}" for i in range(k)]
    block = block_length or max(2, int(round(n ** (1 / 3))))
    rng = np.random.default_rng(seed)

    means = perf.mean(axis=0)
    scaled = math.sqrt(n) * means
    best_idx = int(np.argmax(scaled))
    observed = float(scaled[best_idx])

    # Bootstrap the maximum under the null by recentring each model on its own
    # mean, which is what imposes "no outperformance" without assuming a
    # distribution.
    null_max = np.empty(n_bootstrap, dtype="float64")
    for b in range(n_bootstrap):
        idx = _stationary_bootstrap_indices(n, block, rng)
        resampled = perf[idx].mean(axis=0)
        null_max[b] = float(np.max(math.sqrt(n) * (resampled - means)))

    p_value = float(np.mean(null_max >= observed))
    return SnoopingResult(
        test="White Reality Check",
        best_label=labels[best_idx],
        best_statistic=float(means[best_idx]),
        p_value=p_value,
        n_models=k,
        n_observations=n,
        n_bootstrap=n_bootstrap,
        block_length=block,
    )


def superior_predictive_ability(
    performance: np.ndarray,
    labels: list[str] | None = None,
    *,
    n_bootstrap: int = 1000,
    block_length: int | None = None,
    seed: int = 42,
) -> SnoopingResult:
    """Hansen's SPA test.

    Improves on the Reality Check by studentising each model and dropping ones
    so poor they cannot plausibly be best. The Reality Check's power collapses
    when a family contains many bad models -- which is exactly what a research
    ledger full of rejected variants looks like -- because a single hopeless
    model drags the null distribution.
    """
    perf = np.asarray(performance, dtype="float64")
    if perf.ndim != 2:
        raise ValueError("performance must be 2-D (observations x models)")
    n, k = perf.shape
    if n < 20 or k < 1:
        raise ValueError(f"need >=20 observations and >=1 model, got {n}x{k}")

    labels = labels or [f"model_{i}" for i in range(k)]
    block = block_length or max(2, int(round(n ** (1 / 3))))
    rng = np.random.default_rng(seed)

    means = perf.mean(axis=0)
    sd = perf.std(axis=0, ddof=1)
    sd = np.where(sd <= 0, np.nan, sd)
    studentised = math.sqrt(n) * means / sd
    studentised = np.nan_to_num(studentised, nan=-np.inf)

    best_idx = int(np.argmax(studentised))
    observed = float(max(0.0, studentised[best_idx]))

    # Hansen's recentring threshold: models below it are treated as certainly
    # not best and recentred to zero rather than dragging the null.
    threshold = -math.sqrt(2.0 * math.log(math.log(n))) if n > 15 else 0.0
    keep = studentised >= threshold * np.ones(k)
    recentre = np.where(keep, means, 0.0)

    null_max = np.empty(n_bootstrap, dtype="float64")
    for b in range(n_bootstrap):
        idx = _stationary_bootstrap_indices(n, block, rng)
        resampled = perf[idx].mean(axis=0)
        stat = math.sqrt(n) * (resampled - recentre) / sd
        stat = np.nan_to_num(stat, nan=-np.inf)
        null_max[b] = float(max(0.0, np.max(stat)))

    p_value = float(np.mean(null_max >= observed))
    return SnoopingResult(
        test="Hansen SPA",
        best_label=labels[best_idx],
        best_statistic=float(means[best_idx]),
        p_value=p_value,
        n_models=k,
        n_observations=n,
        n_bootstrap=n_bootstrap,
        block_length=block,
        notes=[f"{int(k - keep.sum())} of {k} models recentred as non-contenders"],
    )
