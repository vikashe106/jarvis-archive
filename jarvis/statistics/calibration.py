"""Probability calibration.

A model that says "70% chance" should be right about 70% of the time. Most are
not: gradient boosting is typically over-confident, random forests
under-confident near the extremes, and both look fine on accuracy while their
probabilities are unusable.

That matters here more than accuracy does. Position sizing, expected-value
comparisons and the confidence engine all consume a probability as though it
means something. An uncalibrated 0.70 silently corrupts every one of them, and
the corruption is invisible in a classification report.

Calibration must be fitted on held-out data. Fitting it on the training set
produces a curve that describes memorisation.

References:
  Platt (1999), "Probabilistic Outputs for Support Vector Machines".
  Zadrozny & Elkan (2002), "Transforming Classifier Scores into Accurate
    Multiclass Probability Estimates", KDD.
  Niculescu-Mizil & Caruana (2005), "Predicting Good Probabilities with
    Supervised Learning", ICML.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

CalibrationMethod = Literal["platt", "isotonic", "none"]


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_frequency: float

    @property
    def gap(self) -> float:
        return self.observed_frequency - self.mean_predicted


@dataclass(frozen=True)
class CalibrationReport:
    """How trustworthy a model's probabilities are."""

    n_samples: int
    brier_score: float
    log_loss: float
    expected_calibration_error: float
    max_calibration_error: float
    calibration_intercept: float
    calibration_slope: float
    bins: tuple[ReliabilityBin, ...] = field(default_factory=tuple)
    method: str = "none"
    notes: list[str] = field(default_factory=list)

    @property
    def is_calibrated(self) -> bool:
        """Whether probabilities may be used as probabilities.

        Deliberately strict. A model failing this should have its output treated
        as a ranking score, not a probability, and the confidence engine should
        report UNCALIBRATED rather than invent precision.
        """
        return (
            self.expected_calibration_error <= 0.05
            and 0.8 <= self.calibration_slope <= 1.25
            and abs(self.calibration_intercept) <= 0.10
        )

    @property
    def direction(self) -> str:
        if self.calibration_slope < 0.8:
            return "over-confident: predictions are too extreme"
        if self.calibration_slope > 1.25:
            return "under-confident: predictions are too timid"
        return "well-scaled"

    def render(self) -> str:
        lines = [
            f"calibration ({self.method}, n={self.n_samples})",
            f"  Brier score        {self.brier_score:.4f}  (lower is better)",
            f"  log loss           {self.log_loss:.4f}",
            f"  expected cal error {self.expected_calibration_error:.4f}  "
            f"(needs <= 0.05)",
            f"  max cal error      {self.max_calibration_error:.4f}",
            f"  intercept          {self.calibration_intercept:+.4f}  (needs ~0)",
            f"  slope              {self.calibration_slope:.4f}  (needs ~1)",
            f"  verdict            "
            f"{'CALIBRATED' if self.is_calibrated else 'NOT CALIBRATED'} "
            f"({self.direction})",
        ]
        if self.bins:
            lines.append("  reliability:")
            for b in self.bins:
                if b.count == 0:
                    continue
                lines.append(
                    f"    [{b.lower:.2f},{b.upper:.2f})  n={b.count:>5}  "
                    f"predicted {b.mean_predicted:.3f}  "
                    f"observed {b.observed_frequency:.3f}  "
                    f"gap {b.gap:+.3f}"
                )
        lines.extend(f"  note  {n}" for n in self.notes)
        return "\n".join(lines)


def _clip(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error of probabilities. Proper scoring rule."""
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(y_prob, dtype="float64")
    return float(np.mean((p - y) ** 2))


def log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype="float64")
    p = _clip(np.asarray(y_prob, dtype="float64"))
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> list[ReliabilityBin]:
    """Group predictions and compare predicted against observed frequency."""
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(y_prob, dtype="float64")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[ReliabilityBin] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        count = int(mask.sum())
        bins.append(
            ReliabilityBin(
                lower=float(lo),
                upper=float(hi),
                count=count,
                mean_predicted=float(p[mask].mean()) if count else 0.0,
                observed_frequency=float(y[mask].mean()) if count else 0.0,
            )
        )
    return bins


def expected_calibration_error(bins: list[ReliabilityBin], total: int) -> float:
    """Weighted average gap between predicted and observed."""
    if total == 0:
        return float("nan")
    return float(
        sum(b.count / total * abs(b.gap) for b in bins if b.count > 0)
    )


def calibration_line(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Intercept and slope of observed-vs-predicted on the logit scale.

    Slope below 1 means predictions are too extreme (over-confident); above 1,
    too timid. Intercept away from 0 means a systematic bias in one direction.
    """
    y = np.asarray(y_true, dtype="float64")
    p = _clip(np.asarray(y_prob, dtype="float64"))
    logit = np.log(p / (1 - p))

    # Single-variable logistic regression of y on the model's own logit, by
    # Newton-Raphson. Kept dependency-free so calibration can be checked in the
    # live process without importing a training stack.
    beta = np.array([0.0, 1.0])
    design = np.column_stack([np.ones_like(logit), logit])

    def log_likelihood(b: np.ndarray) -> float:
        eta = np.clip(design @ b, -30.0, 30.0)
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    current = log_likelihood(beta)
    for _ in range(100):
        # Clipping eta keeps exp from overflowing on saturated inputs. Without
        # it, predictions already pushed to 0.01/0.99 produce infinities, the
        # Newton step diverges, and the "calibrated" output saturates to 0 or 1
        # -- making calibration dramatically worse than doing nothing, which is
        # exactly what happened before this guard.
        eta = np.clip(design @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        weights = np.maximum(mu * (1 - mu), 1e-9)
        gradient = design.T @ (y - mu)
        hessian = design.T @ (design * weights[:, None])
        hessian += np.eye(2) * 1e-8  # ridge, for near-singular designs
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break

        # Backtracking line search: accept only steps that improve the fit, so
        # a bad Newton direction cannot throw the parameters into a worse place
        # than where it started.
        scale = 1.0
        improved = False
        for _ in range(20):
            candidate = beta + scale * step
            value = log_likelihood(candidate)
            if np.isfinite(value) and value >= current:
                beta, current, improved = candidate, value, True
                break
            scale *= 0.5
        if not improved or float(np.max(np.abs(scale * step))) < 1e-9:
            break

    if not np.all(np.isfinite(beta)):
        return 0.0, 1.0
    return float(beta[0]), float(beta[1])


def assess(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
    method: str = "none",
) -> CalibrationReport:
    """Full calibration assessment on held-out predictions."""
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(y_prob, dtype="float64")
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    n = y.size

    notes: list[str] = []
    if n < 100:
        notes.append(
            f"only {n} held-out predictions; calibration estimates are noisy "
            "below roughly 100"
        )
    if n == 0:
        return CalibrationReport(
            n_samples=0,
            brier_score=float("nan"),
            log_loss=float("nan"),
            expected_calibration_error=float("nan"),
            max_calibration_error=float("nan"),
            calibration_intercept=float("nan"),
            calibration_slope=float("nan"),
            method=method,
            notes=["no usable predictions"],
        )
    if len(np.unique(y)) < 2:
        notes.append("only one outcome class present; calibration is undefined")

    bins = reliability_bins(y, p, n_bins)
    ece = expected_calibration_error(bins, n)
    mce = max((abs(b.gap) for b in bins if b.count > 0), default=float("nan"))
    intercept, slope = (
        calibration_line(y, p) if len(np.unique(y)) >= 2 else (float("nan"), float("nan"))
    )

    return CalibrationReport(
        n_samples=n,
        brier_score=brier_score(y, p),
        log_loss=log_loss(y, p),
        expected_calibration_error=ece,
        max_calibration_error=float(mce),
        calibration_intercept=intercept,
        calibration_slope=slope,
        bins=tuple(bins),
        method=method,
        notes=notes,
    )


# -- calibrators ------------------------------------------------------------


class PlattCalibrator:
    """Logistic (sigmoid) recalibration.

    Two parameters, so it works on small held-out sets where isotonic would
    overfit. Assumes the miscalibration is sigmoidal, which is usually true of
    boosted trees and SVMs.
    """

    def __init__(self) -> None:
        self.intercept_ = 0.0
        self.slope_ = 1.0
        self.fitted_ = False

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> PlattCalibrator:
        self.intercept_, self.slope_ = calibration_line(y_true, y_prob)
        self.fitted_ = True
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("calibrator must be fitted on held-out data first")
        p = _clip(np.asarray(y_prob, dtype="float64"))
        logit = np.log(p / (1 - p))
        return 1.0 / (1.0 + np.exp(-(self.intercept_ + self.slope_ * logit)))


class IsotonicCalibrator:
    """Monotone step-function recalibration (pool adjacent violators).

    Non-parametric, so it corrects arbitrary distortions -- and consequently
    needs far more held-out data than Platt. On a few hundred samples it will
    happily fit noise.
    """

    def __init__(self) -> None:
        self.x_: np.ndarray = np.array([])
        self.y_: np.ndarray = np.array([])
        self.fitted_ = False

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> IsotonicCalibrator:
        y = np.asarray(y_true, dtype="float64")
        p = np.asarray(y_prob, dtype="float64")
        order = np.argsort(p)
        x_sorted, y_sorted = p[order], y[order]

        # Pool adjacent violators.
        values = list(y_sorted)
        weights = [1.0] * len(values)
        i = 0
        while i < len(values) - 1:
            if values[i] <= values[i + 1]:
                i += 1
                continue
            total_weight = weights[i] + weights[i + 1]
            pooled = (values[i] * weights[i] + values[i + 1] * weights[i + 1]) / total_weight
            values[i : i + 2] = [pooled]
            weights[i : i + 2] = [total_weight]
            if i > 0:
                i -= 1

        expanded: list[float] = []
        for value, weight in zip(values, weights, strict=True):
            expanded.extend([value] * int(round(weight)))
        expanded = expanded[: x_sorted.size]

        self.x_ = x_sorted[: len(expanded)]
        self.y_ = np.asarray(expanded, dtype="float64")
        self.fitted_ = True
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        if not self.fitted_ or self.x_.size == 0:
            raise RuntimeError("calibrator must be fitted on held-out data first")
        p = np.asarray(y_prob, dtype="float64")
        return np.interp(p, self.x_, self.y_, left=self.y_[0], right=self.y_[-1])


def choose_calibrator(n_holdout: int) -> CalibrationMethod:
    """Pick by sample size, stated in advance.

    Isotonic needs room; below a few thousand held-out points Platt is the
    safer choice, and below a few hundred neither should be trusted.
    """
    if n_holdout < 200:
        return "none"
    if n_holdout < 2000:
        return "platt"
    return "isotonic"


def sharpness(y_prob: np.ndarray) -> float:
    """Spread of the predictions.

    A model that always predicts the base rate is perfectly calibrated and
    completely useless, so calibration must always be read alongside sharpness.
    """
    p = np.asarray(y_prob, dtype="float64")
    return float(np.std(p)) if p.size else 0.0
