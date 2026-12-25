"""Ensembles, and the disagreement between their members treated as information.

Two ideas that are usually conflated and are not the same.

**Combining models** can reduce variance -- but only when the members are
genuinely different. An ensemble of six models that all learned the same thing
from the same features is one model with extra steps and a false sense of
robustness, and averaging their predictions reduces nothing while making the
result harder to interpret. `member_correlation` measures that directly, and an
ensemble whose members correlate above 0.95 is reported as redundant rather than
diversified.

**Disagreement between members is a signal in its own right**, and the more
useful of the two. When every model says the same thing, the prediction rests on
something they all see. When they split, the observation sits where the models'
inductive biases diverge, and the honest response is to widen the interval or
stand aside -- not to average the disagreement away into a confident-looking
number halfway between them.

The bar for adoption is deliberately awkward. An ensemble must beat its **best**
member out of sample, not the average member. Beating the average is nearly
automatic -- it is most of what averaging does -- and reporting it as an
improvement is the most common way an ensemble gets adopted for nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

__all__ = [
    "REDUNDANT_CORRELATION",
    "CombinationMethod",
    "EnsemblePrediction",
    "EnsembleReport",
    "combine",
    "disagreement",
    "evaluate_ensemble",
    "member_correlation",
]

CombinationMethod = Literal["mean", "median", "trimmed_mean", "rank_mean", "vote"]

# Above this, members are describing the same thing and the ensemble is a
# relabelling rather than a diversification.
REDUNDANT_CORRELATION = 0.95

# Below this level of agreement the observation sits where the models' biases
# diverge, and a combined point estimate misrepresents how much is known.
ABSTAIN_DISAGREEMENT = 0.25


def combine(
    predictions: np.ndarray, method: CombinationMethod = "mean"
) -> np.ndarray:
    """Combine member predictions, shape (n_members, n_observations).

    `median` and `trimmed_mean` exist because a single member that fails badly
    on a subset -- which is what a tree ensemble extrapolating past its training
    range does -- drags a plain mean with it. `rank_mean` combines orderings
    rather than levels, which is the right choice when members are calibrated
    differently and only their ranking is comparable.
    """
    p = np.asarray(predictions, dtype="float64")
    if p.ndim != 2:
        raise ValueError(f"expected (n_members, n_observations), got shape {p.shape}")
    if p.shape[0] == 0:
        raise ValueError("no members to combine")

    if method == "mean":
        return np.nanmean(p, axis=0)
    if method == "median":
        return np.nanmedian(p, axis=0)
    if method == "trimmed_mean":
        if p.shape[0] < 3:
            # Trimming two of two members leaves nothing.
            return np.nanmean(p, axis=0)
        ordered = np.sort(p, axis=0)
        return np.nanmean(ordered[1:-1], axis=0)
    if method == "rank_mean":
        ranks = np.argsort(np.argsort(p, axis=1), axis=1).astype("float64")
        denominator = max(p.shape[1] - 1, 1)
        return np.nanmean(ranks / denominator, axis=0)
    if method == "vote":
        return np.nanmean((p >= 0.5).astype("float64"), axis=0)
    raise ValueError(f"unknown combination method {method!r}")


def disagreement(predictions: np.ndarray) -> np.ndarray:
    """Per-observation spread across members, scaled to roughly [0, 1].

    Standard deviation rather than range, so one outlying member does not
    dominate, and doubled because the maximum standard deviation of values in
    [0, 1] is 0.5 (half the members at each extreme). A value near 1 means the
    members are as split as they can be.
    """
    p = np.asarray(predictions, dtype="float64")
    if p.ndim != 2:
        raise ValueError(f"expected (n_members, n_observations), got shape {p.shape}")
    if p.shape[0] < 2:
        # One model cannot disagree with itself, and pretending it agrees with
        # itself would report false confidence.
        return np.full(p.shape[1], np.nan)
    return np.nanstd(p, axis=0) * 2.0


def member_correlation(predictions: np.ndarray) -> float:
    """Mean pairwise correlation between members.

    The number that decides whether an ensemble is diversification or theatre.
    Members correlating above `REDUNDANT_CORRELATION` have learned the same
    thing, and combining them reduces no variance.
    """
    p = np.asarray(predictions, dtype="float64")
    if p.shape[0] < 2:
        return float("nan")
    correlations: list[float] = []
    for i in range(p.shape[0]):
        for j in range(i + 1, p.shape[0]):
            a, b = p[i], p[j]
            mask = np.isfinite(a) & np.isfinite(b)
            if mask.sum() < 3:
                continue
            if np.std(a[mask]) == 0 or np.std(b[mask]) == 0:
                # A constant member correlates with nothing; treating that as
                # zero would flatter the ensemble's apparent diversity.
                continue
            correlations.append(float(np.corrcoef(a[mask], b[mask])[0, 1]))
    return float(np.mean(correlations)) if correlations else float("nan")


@dataclass(frozen=True)
class EnsemblePrediction:
    """One combined prediction, with how much the members disagreed."""

    value: float
    disagreement: float
    member_values: tuple[float, ...]
    method: CombinationMethod = "mean"

    @property
    def is_unanimous_direction(self) -> bool:
        """Every member on the same side of the decision boundary."""
        above = [v >= 0.5 for v in self.member_values]
        return all(above) or not any(above)

    @property
    def should_abstain(self) -> bool:
        """Stand aside where the models diverge.

        Averaging a split into a confident-looking midpoint is the failure this
        exists to prevent: 0.5 from unanimous members and 0.5 from two members
        at 0.1 and 0.9 are not the same claim.
        """
        if not np.isfinite(self.disagreement):
            return True
        return (
            self.disagreement > ABSTAIN_DISAGREEMENT
            or not self.is_unanimous_direction
        )

    @property
    def confidence_multiplier(self) -> float:
        """A factor for the ConfidenceEngine, never a confidence itself.

        Bounded at 1.0: agreement between models cannot manufacture confidence
        the underlying evidence does not support. It can only take it away.
        """
        if not np.isfinite(self.disagreement):
            return 0.0
        return float(max(0.0, min(1.0, 1.0 - self.disagreement)))


@dataclass
class EnsembleReport:
    """Whether combining these models is worth doing."""

    method: CombinationMethod
    member_names: list[str] = field(default_factory=list)
    member_scores: dict[str, float] = field(default_factory=dict)
    ensemble_score: float = float("nan")
    correlation: float = float("nan")
    mean_disagreement: float = float("nan")
    abstention_rate: float = float("nan")
    notes: list[str] = field(default_factory=list)

    @property
    def best_member(self) -> tuple[str, float] | None:
        if not self.member_scores:
            return None
        name = max(self.member_scores, key=lambda k: self.member_scores[k])
        return name, self.member_scores[name]

    @property
    def mean_member_score(self) -> float:
        values = list(self.member_scores.values())
        return float(np.mean(values)) if values else float("nan")

    @property
    def is_redundant(self) -> bool:
        return (
            np.isfinite(self.correlation)
            and self.correlation > REDUNDANT_CORRELATION
        )

    @property
    def beats_best_member(self) -> bool:
        """The only comparison that justifies adopting an ensemble.

        Beating the *average* member is nearly automatic and is most of what
        averaging does; reporting that as an improvement is the usual way an
        ensemble gets adopted for nothing.
        """
        best = self.best_member
        if best is None or not np.isfinite(self.ensemble_score):
            return False
        return self.ensemble_score > best[1]

    @property
    def is_worth_it(self) -> bool:
        return self.beats_best_member and not self.is_redundant

    def verdict(self) -> str:
        best = self.best_member
        if best is None:
            return "UNASSESSABLE: no member scores"
        if self.is_redundant:
            return (
                f"REDUNDANT: members correlate {self.correlation:.3f}. These "
                "models learned the same thing; combining them reduces no "
                "variance and only obscures which one is responsible."
            )
        if not self.beats_best_member:
            return (
                f"NOT WORTH IT: ensemble {self.ensemble_score:.4f} does not beat "
                f"{best[0]} alone at {best[1]:.4f}. Use the single model -- it is "
                "simpler, faster and attributable."
            )
        margin = self.ensemble_score - best[1]
        return (
            f"WORTH IT: ensemble {self.ensemble_score:.4f} beats the best member "
            f"({best[0]}, {best[1]:.4f}) by {margin:+.4f} with member "
            f"correlation {self.correlation:.3f}."
        )

    def render(self) -> str:
        lines = [
            f"ENSEMBLE ({self.method})",
            "=" * 72,
            "  members:",
        ]
        for name in sorted(self.member_scores, key=lambda k: -self.member_scores[k]):
            lines.append(f"    {name:<34} {self.member_scores[name]:.4f}")
        lines.extend(
            [
                f"  best member          {self.best_member[1]:.4f}"
                if self.best_member
                else "  best member          n/a",
                f"  mean member          {self.mean_member_score:.4f}",
                f"  ensemble             {self.ensemble_score:.4f}",
                f"  member correlation   {self.correlation:.3f}",
                f"  mean disagreement    {self.mean_disagreement:.3f}",
                f"  abstention rate      {self.abstention_rate:.1%}",
                "",
                f"VERDICT: {self.verdict()}",
            ]
        )
        lines.extend(f"  note  {n}" for n in self.notes)
        return "\n".join(lines)


def evaluate_ensemble(
    member_predictions: dict[str, np.ndarray],
    actuals: np.ndarray,
    *,
    method: CombinationMethod = "mean",
    scorer=None,
) -> EnsembleReport:
    """Score each member and the ensemble on the same out-of-sample predictions.

    `scorer` defaults to AUC. Whatever it is, it must be the same for members
    and ensemble, or the comparison is meaningless.
    """
    if not member_predictions:
        return EnsembleReport(method=method, notes=["no members supplied"])

    if scorer is None:
        from jarvis.research.models import roc_auc

        def scorer(y, p):
            return roc_auc(y, p)

    names = list(member_predictions)
    matrix = np.vstack([np.asarray(member_predictions[n], dtype="float64") for n in names])
    y = np.asarray(actuals, dtype="float64")
    if matrix.shape[1] != y.size:
        raise ValueError(
            f"members predict {matrix.shape[1]} observations for {y.size} actuals"
        )

    report = EnsembleReport(method=method, member_names=names)
    for name, row in zip(names, matrix, strict=True):
        score = scorer(y, row)
        if score is not None:
            report.member_scores[name] = float(score)

    combined = combine(matrix, method)
    ensemble_score = scorer(y, combined)
    report.ensemble_score = (
        float(ensemble_score) if ensemble_score is not None else float("nan")
    )

    report.correlation = member_correlation(matrix)
    spread = disagreement(matrix)
    # All-NaN with a single member, which is a known and meaningful state
    # rather than an error: one model has no disagreement to report.
    report.mean_disagreement = (
        float(np.nanmean(spread))
        if spread.size and np.isfinite(spread).any()
        else float("nan")
    )

    above = matrix >= 0.5
    split = ~(above.all(axis=0) | (~above).all(axis=0))
    report.abstention_rate = float(
        np.mean(split | (spread > ABSTAIN_DISAGREEMENT))
    )

    if len(names) < 2:
        report.notes.append(
            "a single member is not an ensemble; disagreement is undefined"
        )
    if report.is_redundant:
        report.notes.append(
            "members are near-duplicates; add a genuinely different model or "
            "drop the ensemble"
        )
    if report.beats_best_member and report.ensemble_score - max(
        report.member_scores.values(), default=0.0
    ) < 0.005:
        report.notes.append(
            "the margin over the best member is under half a point of AUC, "
            "which is inside fold noise on any realistic sample"
        )
    return report


def predict_one(
    member_values: dict[str, float], method: CombinationMethod = "mean"
) -> EnsemblePrediction:
    """Combine one observation's member predictions, keeping the disagreement."""
    names = list(member_values)
    values = np.array([[member_values[n]] for n in names], dtype="float64")
    combined = combine(values, method)[0]
    spread = disagreement(values)[0]
    return EnsemblePrediction(
        value=float(combined),
        disagreement=float(spread),
        member_values=tuple(member_values[n] for n in names),
        method=method,
    )
