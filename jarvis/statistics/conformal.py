"""Conformal prediction: intervals with a coverage guarantee, not a promise.

A model that says 62% and is right 45% of the time is worse than useless for
sizing, because the number gets used as though it meant something. Calibration
(`jarvis.statistics.calibration`) fixes the average. Conformal prediction fixes
something different and more important for risk: it produces an interval or a
set around each individual prediction whose coverage is guaranteed by
construction, without assuming the model is correct, well specified, or even
sensible.

The guarantee is distribution-free but not assumption-free. Split conformal
requires **exchangeability**, and financial time series are not exchangeable --
volatility clusters, regimes persist, and the residuals of 2019 say little about
March 2020. The honest consequence is that plain split conformal will
under-cover exactly when it matters most, during a regime break.

Two things here address that rather than ignoring it.

**Blocked calibration.** The calibration set is a contiguous, later slice, never
a random sample, so residuals are not drawn from the same period the model
trained on.

**Adaptive conformal inference** (Gibbs and Candes 2021). The miscoverage level
is adjusted online from realised errors, so a run of violations widens the
intervals rather than quietly failing. Long-run coverage is retained under
distribution shift, which plain conformal cannot claim on this data.

Coverage is always reported empirically alongside the nominal level. A conformal
interval whose realised coverage is 78% against a nominal 90% is a broken
interval, and the only way to know is to measure it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

__all__ = [
    "AdaptiveConformal",
    "ClassificationConformal",
    "ConformalInterval",
    "CoverageReport",
    "SplitConformalRegressor",
    "assess_coverage",
    "blocked_calibration_split",
    "conformal_quantile",
]


# -- the quantile at the heart of it ----------------------------------------


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The finite-sample-corrected quantile of conformity scores.

    The correction is `ceil((n + 1)(1 - alpha)) / n`, not the plain `1 - alpha`
    quantile. It needs `n >= (1 - alpha) / alpha` points to certify a level at
    all: 19 scores are exactly enough for alpha 0.05 (the interval is then the
    largest residual), and 18 are not. In that case this returns infinity, which
    is the honest answer -- 18 points cannot support a 95% interval, and a plain
    quantile would return a finite number that silently under-covers.
    """
    s = np.asarray(scores, dtype="float64")
    s = s[np.isfinite(s)]
    n = s.size
    if n == 0:
        return float("inf")
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    if level > 1.0:
        # Too few calibration points to certify this level at all.
        return float("inf")
    return float(np.quantile(s, level, method="higher"))


def blocked_calibration_split(
    n_samples: int, *, calibration_fraction: float = 0.3, gap: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Proper-training and calibration indices, split by time and never shuffled.

    A random split would put calibration points on both sides of the training
    data. With overlapping labels that hands the model its own calibration
    residuals, and the resulting intervals are too narrow by exactly the amount
    that makes them dangerous.

    `gap` purges the boundary the same way the walk-forward splitter does.
    """
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError(
            f"calibration_fraction must be in (0, 1), got {calibration_fraction}"
        )
    n_calibration = int(round(n_samples * calibration_fraction))
    train_end = n_samples - n_calibration - gap
    if train_end < 1 or n_calibration < 1:
        raise ValueError(
            f"{n_samples} samples cannot be split into a training set and a "
            f"{calibration_fraction:.0%} calibration set with a gap of {gap}"
        )
    return np.arange(train_end), np.arange(n_samples - n_calibration, n_samples)


# -- results ----------------------------------------------------------------


@dataclass(frozen=True)
class ConformalInterval:
    """One prediction with its interval."""

    prediction: float
    lower: float
    upper: float
    alpha: float

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def is_infinite(self) -> bool:
        """An honest refusal: too little calibration data to certify the level."""
        return not np.isfinite(self.width)

    def contains(self, y: float) -> bool:
        return bool(self.lower <= y <= self.upper)


@dataclass
class CoverageReport:
    """Nominal versus realised coverage. The second is the one that counts."""

    nominal: float
    realised: float
    n_observations: int
    mean_width: float
    median_width: float
    infinite_intervals: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def shortfall(self) -> float:
        """Positive when the interval covers less than it claims."""
        return self.nominal - self.realised

    @property
    def is_valid(self) -> bool:
        """Coverage within Monte Carlo error of the nominal level.

        The tolerance is two standard errors of a binomial proportion, so a
        genuinely valid interval is not flagged for ordinary sampling noise and
        a systematically broken one is.
        """
        if self.n_observations < 20:
            return False
        se = np.sqrt(
            max(self.nominal * (1 - self.nominal), 1e-12) / self.n_observations
        )
        return self.realised >= self.nominal - 2 * se

    def render(self) -> str:
        verdict = "valid" if self.is_valid else "UNDER-COVERS"
        lines = [
            f"  nominal coverage  {self.nominal:.1%}",
            f"  realised coverage {self.realised:.1%}  [{verdict}]",
            f"  shortfall         {self.shortfall:+.1%}",
            f"  interval width    mean {self.mean_width:.4f}, "
            f"median {self.median_width:.4f}",
            f"  observations      {self.n_observations}",
        ]
        if self.infinite_intervals:
            lines.append(
                f"  infinite          {self.infinite_intervals} "
                "(calibration set too small to certify the level)"
            )
        lines.extend(f"  note  {n}" for n in self.notes)
        return "\n".join(lines)


def assess_coverage(
    intervals: list[ConformalInterval], actuals: np.ndarray
) -> CoverageReport:
    """Measure what the intervals actually did."""
    y = np.asarray(actuals, dtype="float64")
    if len(intervals) != y.size:
        raise ValueError(f"{len(intervals)} intervals for {y.size} actuals")
    if not intervals:
        return CoverageReport(0.0, 0.0, 0, 0.0, 0.0, notes=["no intervals"])

    covered = np.array(
        [iv.contains(v) for iv, v in zip(intervals, y, strict=True)], dtype=bool
    )
    widths = np.array([iv.width for iv in intervals], dtype="float64")
    finite = np.isfinite(widths)
    alpha = float(np.mean([iv.alpha for iv in intervals]))

    report = CoverageReport(
        nominal=1.0 - alpha,
        realised=float(np.mean(covered)),
        n_observations=int(y.size),
        mean_width=float(np.mean(widths[finite])) if finite.any() else float("inf"),
        median_width=float(np.median(widths[finite])) if finite.any() else float("inf"),
        infinite_intervals=int((~finite).sum()),
    )
    if not report.is_valid and report.n_observations >= 20:
        report.notes.append(
            "coverage is below nominal beyond sampling error; the exchangeability "
            "assumption is likely violated -- prefer AdaptiveConformal"
        )
    if finite.any() and np.std(widths[finite]) < 1e-12:
        report.notes.append(
            "every interval has the same width; the model is not expressing any "
            "per-observation uncertainty"
        )
    return report


# -- split conformal regression ---------------------------------------------


class SplitConformalRegressor:
    """Distribution-free prediction intervals around a point forecast.

    The interval is the prediction plus and minus a quantile of the absolute
    residuals seen on held-out calibration data. It makes no claim that the
    model is right -- a badly wrong model simply gets wide intervals, which is
    the correct behaviour and the reason this is worth having.

    `normalise=True` scales residuals by a per-observation difficulty estimate,
    producing intervals that widen for hard cases instead of applying one
    constant band to everything. On return forecasting a constant band is almost
    always wrong, because volatility is not constant.
    """

    def __init__(self, *, alpha: float = 0.1, normalise: bool = False) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.normalise = normalise
        self._quantile: float | None = None
        self._n_calibration = 0

    def calibrate(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
        difficulty: np.ndarray | None = None,
    ) -> SplitConformalRegressor:
        """Fit the interval width from held-out residuals.

        `predictions` and `actuals` must come from data the model never trained
        on. Calibrating on training residuals produces intervals too narrow by
        the model's overfit, which is the whole error being corrected for.
        """
        p = np.asarray(predictions, dtype="float64")
        a = np.asarray(actuals, dtype="float64")
        if p.size != a.size:
            raise ValueError(f"{p.size} predictions for {a.size} actuals")

        scores = np.abs(a - p)
        if self.normalise:
            scores = scores / self._difficulty(difficulty, p.size)

        self._quantile = conformal_quantile(scores, self.alpha)
        self._n_calibration = int(np.isfinite(scores).sum())
        return self

    def _difficulty(self, difficulty: np.ndarray | None, n: int) -> np.ndarray:
        if difficulty is None:
            return np.ones(n)
        d = np.asarray(difficulty, dtype="float64")
        if d.size != n:
            raise ValueError(f"{d.size} difficulty estimates for {n} observations")
        # Floored so a near-zero estimate cannot manufacture an infinite score.
        return np.maximum(d, 1e-8)

    def interval(
        self, prediction: float, difficulty: float | None = None
    ) -> ConformalInterval:
        if self._quantile is None:
            raise RuntimeError("calibrate() before requesting an interval")
        scale = 1.0 if difficulty is None else max(float(difficulty), 1e-8)
        half = self._quantile * (scale if self.normalise else 1.0)
        return ConformalInterval(
            prediction=float(prediction),
            lower=float(prediction) - half,
            upper=float(prediction) + half,
            alpha=self.alpha,
        )

    def intervals(
        self, predictions: np.ndarray, difficulty: np.ndarray | None = None
    ) -> list[ConformalInterval]:
        p = np.asarray(predictions, dtype="float64")
        scales: Any = (
            self._difficulty(difficulty, p.size)
            if self.normalise
            else [None] * p.size
        )
        return [
            self.interval(pred, scale) for pred, scale in zip(p, scales, strict=True)
        ]

    @property
    def n_calibration(self) -> int:
        return self._n_calibration


# -- adaptive conformal ------------------------------------------------------


class AdaptiveConformal:
    """Online conformal that adapts to distribution shift (Gibbs and Candes 2021).

    Plain split conformal assumes exchangeability. Markets are not exchangeable,
    so its coverage silently decays precisely during the regime changes that
    matter. This variant updates the working miscoverage level after every
    observation::

        alpha_next = alpha_now + gamma * (target_alpha - error)

    A violation pushes the level down and the next interval is wider; a covered
    point nudges it back. Long-run coverage converges to the target regardless
    of how the distribution moves, which is a materially weaker but actually
    true guarantee.

    `gamma` is the adaptation rate. Larger reacts faster and produces noisier
    widths; 0.005 to 0.05 is the usual range for daily data.
    """

    def __init__(self, *, alpha: float = 0.1, gamma: float = 0.01) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        self.target_alpha = alpha
        self.gamma = gamma
        self.working_alpha = alpha
        self._scores: list[float] = []
        self._errors: list[bool] = []
        self._alphas: list[float] = []

    def interval(self, prediction: float) -> ConformalInterval:
        """Interval at the current working level, from residuals seen so far."""
        half = (
            conformal_quantile(np.asarray(self._scores), self.working_alpha)
            if self._scores
            else float("inf")
        )
        return ConformalInterval(
            prediction=float(prediction),
            lower=float(prediction) - half,
            upper=float(prediction) + half,
            # Report the level actually promised, not the working one, so
            # coverage is assessed against the claim that was made.
            alpha=self.target_alpha,
        )

    def update(self, prediction: float, actual: float) -> None:
        """Record the outcome and move the working level."""
        interval = self.interval(prediction)
        errored = not interval.contains(float(actual))
        self._errors.append(errored)
        self._alphas.append(self.working_alpha)
        self._scores.append(abs(float(actual) - float(prediction)))

        self.working_alpha += self.gamma * (self.target_alpha - float(errored))
        # Clipped: a level at or beyond the boundary means an interval of zero
        # or infinite width forever, and adaptation could never recover.
        self.working_alpha = float(np.clip(self.working_alpha, 1e-4, 1.0 - 1e-4))

    def run(
        self, predictions: np.ndarray, actuals: np.ndarray
    ) -> list[ConformalInterval]:
        """Stream through a series, predicting before seeing each outcome."""
        p = np.asarray(predictions, dtype="float64")
        a = np.asarray(actuals, dtype="float64")
        if p.size != a.size:
            raise ValueError(f"{p.size} predictions for {a.size} actuals")
        out: list[ConformalInterval] = []
        for pred, act in zip(p, a, strict=True):
            out.append(self.interval(pred))
            self.update(pred, act)
        return out

    @property
    def realised_error_rate(self) -> float:
        return float(np.mean(self._errors)) if self._errors else 0.0

    @property
    def alpha_path(self) -> np.ndarray:
        """How hard the level had to move. A wandering path means shift."""
        return np.asarray(self._alphas, dtype="float64")


# -- classification ---------------------------------------------------------


class ClassificationConformal:
    """Prediction *sets* for a classifier, with a coverage guarantee.

    For a binary problem the output is one of four sets, and the distinction is
    the entire point:

    - ``{1}`` -- confidently positive
    - ``{0}`` -- confidently negative
    - ``{0, 1}`` -- **the model does not know**, and says so
    - ``set()`` -- this observation looks unlike anything in calibration

    A plain classifier is forced to pick a side on every row. Here abstention is
    a first-class output, and for trading that is the difference between sitting
    out and taking a coin flip at full size.

    `class_conditional=True` calibrates each class separately (Mondrian
    conformal), which matters here because the classes are imbalanced -- only
    44.5% of this universe beats the benchmark over 20 sessions, and pooled
    calibration would meet its overall target while under-covering the minority
    class.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.1,
        class_conditional: bool = True,
        score: Literal["softmax", "margin"] = "softmax",
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.class_conditional = class_conditional
        self.score = score
        self._thresholds: dict[int, float] = {}
        self._n_calibration = 0

    @staticmethod
    def _as_row(probability: float | np.ndarray) -> np.ndarray:
        """One observation as a 1x2 matrix of [P(0), P(1)].

        Kept separate from `_as_matrix` because a bare length-2 array is
        ambiguous: as a batch it means two scalar probabilities, as a single
        observation it means one full row. Reading a row as a batch swaps the
        two classes, which is silent and destroys coverage.
        """
        p = np.asarray(probability, dtype="float64").ravel()
        if p.size == 1:
            return np.array([[1.0 - p[0], p[0]]])
        if p.size == 2:
            return p.reshape(1, 2)
        raise ValueError(
            f"expected P(class 1) or a two-element row, got {p.size} values"
        )

    @staticmethod
    def _as_matrix(probabilities: np.ndarray) -> np.ndarray:
        """A batch: either P(class 1) per row, or a two-column matrix."""
        p = np.asarray(probabilities, dtype="float64")
        if p.ndim == 1:
            return np.column_stack([1.0 - p, p])
        if p.shape[1] == 1:
            return np.column_stack([1.0 - p[:, 0], p[:, 0]])
        return p

    def _conformity(self, matrix: np.ndarray, label: int) -> np.ndarray:
        """Non-conformity: high means the true label looked unlikely."""
        truth = matrix[:, label]
        if self.score == "softmax":
            return 1.0 - truth
        # Margin: how far the true class sits below its best rival.
        return matrix[:, 1 - label] - truth

    def calibrate(
        self, probabilities: np.ndarray, labels: np.ndarray
    ) -> ClassificationConformal:
        """Fit thresholds from held-out predicted probabilities."""
        p = self._as_matrix(probabilities)
        y = np.asarray(labels).astype(int)
        if p.shape[0] != y.size:
            raise ValueError(f"{p.shape[0]} probability rows for {y.size} labels")

        self._thresholds.clear()
        if self.class_conditional:
            for label in (0, 1):
                mask = y == label
                if not mask.any():
                    # No examples of this class: certify nothing rather than
                    # inventing a threshold from the other class's residuals.
                    self._thresholds[label] = float("inf")
                    continue
                self._thresholds[label] = conformal_quantile(
                    self._conformity(p[mask], label), self.alpha
                )
        else:
            scores = np.where(
                y == 1, self._conformity(p, 1), self._conformity(p, 0)
            )
            shared = conformal_quantile(scores, self.alpha)
            self._thresholds = {0: shared, 1: shared}
        self._n_calibration = int(y.size)
        return self

    def predict_set(self, probability: float | np.ndarray) -> set[int]:
        """The set of labels that cannot be ruled out at this level."""
        if not self._thresholds:
            raise RuntimeError("calibrate() before requesting a prediction set")
        row = self._as_row(probability)
        return {
            label
            for label in (0, 1)
            if self._conformity(row, label)[0] <= self._thresholds[label]
        }

    def predict_sets(self, probabilities: np.ndarray) -> list[set[int]]:
        matrix = self._as_matrix(probabilities)
        return [self.predict_set(row) for row in matrix]

    def summarise(self, sets: list[set[int]]) -> dict[str, Any]:
        """What the sets say about the model's actual usable confidence.

        A high abstention rate is not a failure of conformal prediction; it is
        conformal prediction correctly reporting that the model does not
        separate the classes. A model whose sets are almost all ``{0, 1}`` has
        no usable edge whatever its AUC.
        """
        n = len(sets)
        if n == 0:
            return {"n": 0}
        singleton = sum(1 for s in sets if len(s) == 1)
        both = sum(1 for s in sets if len(s) == 2)
        empty = sum(1 for s in sets if not s)
        return {
            "n": n,
            "decisive_rate": singleton / n,
            "abstention_rate": both / n,
            "empty_rate": empty / n,
            "mean_set_size": float(np.mean([len(s) for s in sets])),
            "thresholds": dict(self._thresholds),
        }

    @property
    def n_calibration(self) -> int:
        return self._n_calibration
