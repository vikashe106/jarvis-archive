"""Predictive models and the harness that compares them honestly.

Random Forest is one candidate here, not the answer. It has to beat a naive
baseline, a logistic regression and a regularised linear model out of sample
after costs, and it frequently will not. Tree ensembles on financial features
are strong at fitting and weak at generalising, and the gap only shows up under
a validation scheme that does not leak.

Four rules govern every comparison in this module:

**Never random K-fold.** Financial observations are ordered and overlapping;
shuffling them lets the model see the future. Splits here are purged
walk-forward with an embargo, always.

**Accuracy is not the criterion.** A model predicting "up" on a market that
rose 70% of the time scores 70% and is worthless. What matters is calibration
and net trading expectancy conditional on the prediction.

**Feature importance is not evidence of anything on its own.** Impurity
importance is biased toward high-cardinality features; permutation importance
computed on training data measures memorisation. Both are computed out of
sample, and stability across folds is reported alongside the magnitude.

**A model is not adopted for winning by a nose.** The comparison reports
intervals, and a difference inside them is not a difference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from jarvis.statistics.calibration import CalibrationReport
from jarvis.statistics.calibration import assess as assess_calibration
from jarvis.statistics.significance import effective_sample_size


class Classifier(Protocol):
    """Minimal surface. Anything scikit-learn-shaped satisfies it."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Any: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


@dataclass
class FoldResult:
    """One walk-forward fold."""

    fold: int
    train_size: int
    test_size: int
    auc: float | None
    brier: float
    log_loss: float
    accuracy: float
    base_rate: float
    net_expectancy: float | None = None

    @property
    def beats_base_rate(self) -> bool:
        """Accuracy above the majority class. A low bar, and often not cleared."""
        return self.accuracy > max(self.base_rate, 1 - self.base_rate)


@dataclass
class ModelEvaluation:
    """How a model performed across every fold, out of sample."""

    name: str
    folds: list[FoldResult] = field(default_factory=list)
    calibration: CalibrationReport | None = None
    feature_importance: dict[str, float] = field(default_factory=dict)
    importance_stability: dict[str, float] = field(default_factory=dict)
    oos_predictions: np.ndarray = field(default_factory=lambda: np.array([]))
    oos_actuals: np.ndarray = field(default_factory=lambda: np.array([]))
    # Row positions the predictions came from, so a caller can join them back to
    # dates and prices. Without it the pooled predictions cannot be turned into
    # a tradable rule, and AUC is not money.
    oos_index: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    notes: list[str] = field(default_factory=list)

    def _mean(self, attr: str) -> float | None:
        values = [
            getattr(f, attr) for f in self.folds if getattr(f, attr) is not None
        ]
        return float(np.mean(values)) if values else None

    @property
    def mean_auc(self) -> float | None:
        return self._mean("auc")

    @property
    def mean_brier(self) -> float | None:
        return self._mean("brier")

    @property
    def mean_accuracy(self) -> float | None:
        return self._mean("accuracy")

    @property
    def mean_base_rate(self) -> float | None:
        return self._mean("base_rate")

    @property
    def auc_interval(self) -> tuple[float, float] | None:
        """Spread of AUC across folds.

        A model whose fold AUCs range 0.45 to 0.62 has not demonstrated an edge,
        whatever its average says.
        """
        values = [f.auc for f in self.folds if f.auc is not None]
        if len(values) < 2:
            return None
        return float(np.min(values)), float(np.max(values))

    @property
    def beats_chance(self) -> bool:
        """Every fold above 0.5, not merely the average.

        An average above chance driven by two strong folds out of eight is a
        model that works sometimes for unknown reasons.
        """
        values = [f.auc for f in self.folds if f.auc is not None]
        return bool(values) and all(v > 0.5 for v in values)

    @property
    def is_usable(self) -> bool:
        """Calibrated and better than chance in every fold."""
        if not self.beats_chance:
            return False
        return self.calibration is not None and self.calibration.is_calibrated

    def render(self) -> str:
        def fmt(v: float | None, spec: str = ".4f") -> str:
            return "n/a" if v is None else format(v, spec)

        interval = self.auc_interval
        lines = [
            f"{self.name}",
            f"  AUC          {fmt(self.mean_auc, '.3f')}"
            + (f"  range [{interval[0]:.3f}, {interval[1]:.3f}]" if interval else ""),
            f"  Brier        {fmt(self.mean_brier)}",
            f"  accuracy     {fmt(self.mean_accuracy, '.3f')}"
            + (
                f"  (base rate {self.mean_base_rate:.3f})"
                if self.mean_base_rate is not None
                else ""
            ),
            f"  beats chance in every fold  {self.beats_chance}",
        ]
        if self.calibration is not None:
            lines.append(
                f"  calibrated   {self.calibration.is_calibrated} "
                f"(ECE {self.calibration.expected_calibration_error:.4f}, "
                f"{self.calibration.direction})"
            )
        if self.feature_importance:
            lines.append("  permutation importance (out of sample):")
            ranked = sorted(
                self.feature_importance.items(), key=lambda kv: -abs(kv[1])
            )
            for feature, value in ranked[:8]:
                stability = self.importance_stability.get(feature)
                suffix = f"  stability {stability:.2f}" if stability is not None else ""
                lines.append(f"    {feature:<24} {value:+.5f}{suffix}")
        lines.extend(f"  note  {n}" for n in self.notes)
        return "\n".join(lines)


# -- metrics ----------------------------------------------------------------


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """AUC by rank, dependency-free.

    Implemented directly rather than imported so the evaluation harness has no
    hard scikit-learn dependency at import time.
    """
    y = np.asarray(y_true, dtype="float64")
    s = np.asarray(y_score, dtype="float64")
    positives, negatives = int((y == 1).sum()), int((y == 0).sum())
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype="float64")
    ranks[order] = np.arange(1, s.size + 1)
    # Average ranks within ties, or identical scores bias the statistic.
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sums = np.bincount(inverse, weights=ranks)
        ranks = (sums / counts)[inverse]
    rank_sum = float(ranks[y == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# -- walk-forward evaluation -------------------------------------------------


def walk_forward_splits(
    n_samples: int,
    *,
    times: np.ndarray | pd.Series | None = None,
    n_folds: int = 5,
    label_span: int = 20,
    embargo: int = 10,
    min_train: int = 250,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits with a purge gap between train and test.

    Train always precedes test in time. The gap of `label_span + embargo`
    removes rows whose label window reaches into the test period -- without it,
    a 20-day forward return computed daily hands the answer to the training set
    and every score is optimistic.

    `times` is what makes this correct on a *cross-sectional* panel. With 300
    symbols per date, a row-based gap of 30 covers a tenth of one session rather
    than 30 sessions, so training labels overlap the test window and the purge
    silently does nothing. Pass the per-row date and both the fold boundaries
    and the gap are measured in sessions, which is the unit the label is
    denominated in. Rows must already be sorted by `times`.

    `min_train` and the gap are in axis units: rows when `times` is None,
    distinct periods when it is not.
    """
    if times is None:
        axis = np.arange(n_samples)
        n_axis = n_samples
    else:
        keys = np.asarray(times)
        if keys.size != n_samples:
            raise ValueError(f"times has {keys.size} entries for {n_samples} rows")
        # Sorted input means the inverse mapping is non-decreasing, so period
        # ordinals are themselves a usable time axis.
        uniques, axis = np.unique(keys, return_inverse=True)
        if np.any(np.diff(axis) < 0):
            raise ValueError("rows must be sorted by time before splitting")
        n_axis = uniques.size

    if n_axis < min_train + n_folds * 2:
        return []

    usable = n_axis - min_train
    fold_size = usable // n_folds
    if fold_size <= 0:
        return []

    rows = np.arange(n_samples)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    gap = label_span + embargo
    for fold in range(n_folds):
        test_start = min_train + fold * fold_size
        test_end = n_axis if fold == n_folds - 1 else test_start + fold_size
        train_end = max(0, test_start - gap)
        if train_end < min_train // 2 or test_end <= test_start:
            continue
        train_idx = rows[axis < train_end]
        test_idx = rows[(axis >= test_start) & (axis < test_end)]
        if train_idx.size == 0 or test_idx.size == 0:
            continue
        splits.append((train_idx, test_idx))
    return splits


def permutation_importance(
    model: Classifier,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Out-of-sample permutation importance, measured in AUC loss.

    Computed on held-out data specifically. Permutation importance on training
    data measures how much the model memorised a feature, which is not the same
    question and usually gives a different answer.
    """
    rng = np.random.default_rng(seed)
    baseline = roc_auc(y, model.predict_proba(X)[:, 1])
    if baseline is None:
        return {}

    importance: dict[str, float] = {}
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            score = roc_auc(y, model.predict_proba(shuffled)[:, 1])
            if score is not None:
                drops.append(baseline - score)
        importance[name] = float(np.mean(drops)) if drops else 0.0
    return importance


def evaluate_model(
    name: str,
    build: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    times: np.ndarray | pd.Series | None = None,
    n_folds: int = 5,
    label_span: int = 20,
    embargo: int = 10,
    min_train: int = 250,
    compute_importance: bool = True,
    seed: int = 42,
) -> ModelEvaluation:
    """Fit and score a model across purged walk-forward folds.

    `build` is a zero-argument callable returning a fresh estimator, so each
    fold trains from scratch. Reusing a fitted model across folds would carry
    later information backwards.
    """
    features = list(X.columns)
    values = X.to_numpy(dtype="float64")
    labels = np.asarray(y, dtype="float64")

    evaluation = ModelEvaluation(name=name)
    splits = walk_forward_splits(
        len(labels),
        times=times,
        n_folds=n_folds,
        label_span=label_span,
        embargo=embargo,
        min_train=min_train,
    )
    if not splits:
        evaluation.notes.append(
            f"only {len(labels)} observations; not enough for {n_folds} purged folds"
        )
        return evaluation

    all_predictions: list[np.ndarray] = []
    all_actuals: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []
    fold_importances: list[dict[str, float]] = []

    for fold, (train_idx, test_idx) in enumerate(splits):
        X_train, y_train = values[train_idx], labels[train_idx]
        X_test, y_test = values[test_idx], labels[test_idx]
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        model = build()
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]

        evaluation.folds.append(
            FoldResult(
                fold=fold,
                train_size=len(train_idx),
                test_size=len(test_idx),
                auc=roc_auc(y_test, probabilities),
                brier=_brier(y_test, probabilities),
                log_loss=_log_loss(y_test, probabilities),
                accuracy=float(np.mean((probabilities >= 0.5) == (y_test == 1))),
                base_rate=float(np.mean(y_test)),
            )
        )
        all_predictions.append(probabilities)
        all_actuals.append(y_test)
        all_indices.append(test_idx)

        if compute_importance:
            fold_importances.append(
                permutation_importance(
                    model, X_test, y_test, features, seed=seed + fold
                )
            )

    if all_predictions:
        evaluation.oos_predictions = np.concatenate(all_predictions)
        evaluation.oos_actuals = np.concatenate(all_actuals)
        evaluation.oos_index = np.concatenate(all_indices)
        # Calibration is assessed on pooled out-of-fold predictions, which is the
        # only place it means anything.
        evaluation.calibration = assess_calibration(
            evaluation.oos_actuals, evaluation.oos_predictions, method=name
        )

    if fold_importances:
        for feature in features:
            per_fold = [imp.get(feature, 0.0) for imp in fold_importances]
            evaluation.feature_importance[feature] = float(np.mean(per_fold))
            # Stability: how often the feature helped in the same direction.
            # A feature important in two folds out of eight is noise.
            positive = sum(1 for v in per_fold if v > 0)
            evaluation.importance_stability[feature] = positive / len(per_fold)

    effective = effective_sample_size(labels)
    if effective < 100:
        evaluation.notes.append(
            f"effective sample size {effective:.0f} despite {len(labels)} rows; "
            "overlapping labels leave little independent information"
        )
    return evaluation


@dataclass
class ModelComparison:
    """Several models over the same folds, judged together."""

    evaluations: list[ModelEvaluation] = field(default_factory=list)

    @property
    def best(self) -> ModelEvaluation | None:
        usable = [e for e in self.evaluations if e.mean_auc is not None]
        return max(usable, key=lambda e: e.mean_auc) if usable else None

    @property
    def baseline(self) -> ModelEvaluation | None:
        for evaluation in self.evaluations:
            if "logistic" in evaluation.name.lower():
                return evaluation
        return self.evaluations[0] if self.evaluations else None

    def complexity_is_justified(self) -> tuple[bool, str]:
        """Whether the best model beats the simple baseline by more than noise.

        The fold-range comparison is deliberately crude and deliberately strict.
        A complex model whose advantage sits inside the spread of its own folds
        has not earned the extra failure modes it brings.
        """
        best, baseline = self.best, self.baseline
        if best is None or baseline is None:
            return False, "not enough evaluations to compare"
        if best.name == baseline.name:
            return False, "the simple baseline is the best model"

        interval = baseline.auc_interval
        if interval is None or best.mean_auc is None or baseline.mean_auc is None:
            return False, "insufficient folds to establish a difference"
        if best.mean_auc <= interval[1]:
            return False, (
                f"{best.name} AUC {best.mean_auc:.3f} sits inside the baseline's "
                f"fold range [{interval[0]:.3f}, {interval[1]:.3f}]; the "
                "difference is not distinguishable from fold noise"
            )
        return True, (
            f"{best.name} AUC {best.mean_auc:.3f} exceeds the baseline's fold "
            f"range upper bound {interval[1]:.3f}"
        )

    def render(self) -> str:
        lines = ["MODEL COMPARISON", "=" * 16]
        for evaluation in sorted(
            self.evaluations, key=lambda e: -(e.mean_auc or 0.0)
        ):
            lines.append(evaluation.render())
            lines.append("")
        justified, reason = self.complexity_is_justified()
        lines.append(f"complexity justified: {justified}")
        lines.append(f"  {reason}")
        return "\n".join(lines)


# -- the candidate set -------------------------------------------------------


class MajorityBaseline:
    """Always predicts the training base rate.

    The floor every model must clear. A model that cannot beat "the market went
    up 55% of the time" has found nothing, and it is remarkable how many do not.
    """

    def __init__(self) -> None:
        self.rate_ = 0.5

    def fit(self, X: np.ndarray, y: np.ndarray) -> MajorityBaseline:
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.full(len(X), self.rate_)
        return np.column_stack([1 - p, p])


def default_candidates(seed: int = 42) -> dict[str, Any]:
    """Baselines first, complexity last.

    Ordered deliberately: the simple models are not a formality to be skipped,
    they are the standard the rest must beat.
    """
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "majority baseline": lambda: MajorityBaseline(),
        "logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "logistic (L2, regularised)": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)
        ),
        # Constrained on purpose. An unconstrained forest on financial features
        # memorises the training period and the search space itself becomes a
        # multiple-testing problem.
        "random forest": lambda: RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=50,
            max_features="sqrt",
            random_state=seed,
            n_jobs=-1,
        ),
        "extra trees": lambda: ExtraTreesClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=50,
            max_features="sqrt",
            random_state=seed,
            n_jobs=-1,
        ),
        "gradient boosting": lambda: GradientBoostingClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=50,
            random_state=seed,
        ),
    }


def compare_models(
    X: pd.DataFrame,
    y: np.ndarray,
    candidates: dict[str, Any] | None = None,
    *,
    times: np.ndarray | pd.Series | None = None,
    n_folds: int = 5,
    label_span: int = 20,
    embargo: int = 10,
    min_train: int = 250,
    seed: int = 42,
) -> ModelComparison:
    """Evaluate every candidate over identical purged folds."""
    candidates = candidates or default_candidates(seed)
    comparison = ModelComparison()
    for name, build in candidates.items():
        comparison.evaluations.append(
            evaluate_model(
                name, build, X, y,
                times=times,
                n_folds=n_folds, label_span=label_span, embargo=embargo,
                min_train=min_train, seed=seed,
            )
        )
    return comparison


def build_labels(
    forward_returns: np.ndarray, benchmark_returns: np.ndarray | None = None
) -> np.ndarray:
    """Binary target: did this beat the alternative?

    Excess over the benchmark rather than raw direction. Predicting that a stock
    rose in a rising market is predicting the market, and a model rewarded for
    that will learn beta and be adopted for it.
    """
    forward = np.asarray(forward_returns, dtype="float64")
    if benchmark_returns is None:
        return (forward > 0).astype("float64")
    benchmark = np.asarray(benchmark_returns, dtype="float64")
    return (forward > benchmark).astype("float64")


def forward_return(
    closes: pd.Series, horizon: int, as_of_index: int | None = None
) -> np.ndarray:
    """Forward return over `horizon` bars, NaN where it is not yet observable.

    The trailing NaNs are the point: those rows have no label because the future
    has not happened, and dropping them silently would quietly shorten the
    sample without saying so.
    """
    values = closes.to_numpy(dtype="float64")
    out = np.full(values.size, np.nan)
    if horizon < 1 or values.size <= horizon:
        return out
    out[:-horizon] = values[horizon:] / values[:-horizon] - 1.0
    return out
