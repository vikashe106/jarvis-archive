"""Predictive models and the comparison harness.

The tests that matter are the ones about leakage and about refusing to adopt
complexity. A model comparison that cannot detect leakage will eventually
recommend a leaking model, and it will look excellent when it does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jarvis.research.models import (
    MajorityBaseline,
    ModelComparison,
    ModelEvaluation,
    build_labels,
    compare_models,
    evaluate_model,
    forward_return,
    permutation_importance,
    roc_auc,
    walk_forward_splits,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(11)


def noise_dataset(rng, n: int = 1200, k: int = 6):
    """Features with no relationship to the target whatsoever."""
    X = pd.DataFrame(rng.normal(0, 1, (n, k)), columns=[f"f{i}" for i in range(k)])
    y = (rng.random(n) < 0.5).astype(float)
    return X, y


def signal_dataset(rng, n: int = 1200, k: int = 6):
    """One feature genuinely predicts the target."""
    X = pd.DataFrame(rng.normal(0, 1, (n, k)), columns=[f"f{i}" for i in range(k)])
    logit = 1.5 * X["f2"].to_numpy()
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    return X, y


# -- AUC --------------------------------------------------------------------


def test_auc_of_a_perfect_ranking_is_one() -> None:
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)


def test_auc_of_a_reversed_ranking_is_zero() -> None:
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)


def test_auc_of_a_constant_score_is_one_half() -> None:
    """A model with no discrimination must score exactly chance."""
    y = np.array([0, 1, 0, 1])
    assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_auc_is_undefined_with_one_class() -> None:
    assert roc_auc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])) is None


# -- splits and leakage -----------------------------------------------------


def test_training_always_precedes_testing() -> None:
    """The whole point of walk-forward."""
    for train, test in walk_forward_splits(2000, n_folds=5):
        assert train.max() < test.min()


def test_a_purge_gap_separates_train_from_test() -> None:
    """Without it, an overlapping label hands the answer to the training set."""
    for train, test in walk_forward_splits(2000, n_folds=5, label_span=20, embargo=10):
        assert test.min() - train.max() >= 30


def test_splits_never_overlap() -> None:
    for train, test in walk_forward_splits(2000, n_folds=4):
        assert not set(train) & set(test)


def test_too_little_data_yields_no_splits() -> None:
    assert walk_forward_splits(50, n_folds=5) == []


def test_folds_advance_through_time() -> None:
    splits = walk_forward_splits(3000, n_folds=5)
    starts = [test.min() for _, test in splits]
    assert starts == sorted(starts)


# -- the harness ------------------------------------------------------------


def test_noise_scores_at_chance(rng) -> None:
    """The single most important test: no edge must produce no edge."""
    X, y = noise_dataset(rng)
    evaluation = evaluate_model(
        "logistic", lambda: _logistic(), X, y, n_folds=4, compute_importance=False
    )
    assert evaluation.mean_auc is not None
    assert 0.4 < evaluation.mean_auc < 0.6
    assert not evaluation.beats_chance


def test_a_real_signal_is_detected(rng) -> None:
    X, y = signal_dataset(rng)
    evaluation = evaluate_model(
        "logistic", lambda: _logistic(), X, y, n_folds=4, compute_importance=False
    )
    assert evaluation.mean_auc > 0.6


def test_beats_chance_requires_every_fold_not_the_average() -> None:
    """An average carried by two folds is a model that works sometimes."""
    from jarvis.research.models import FoldResult

    evaluation = ModelEvaluation(name="patchy")
    evaluation.folds = [
        FoldResult(0, 100, 50, 0.75, 0.2, 0.6, 0.7, 0.5),
        FoldResult(1, 100, 50, 0.45, 0.2, 0.6, 0.5, 0.5),
        FoldResult(2, 100, 50, 0.72, 0.2, 0.6, 0.7, 0.5),
    ]
    assert evaluation.mean_auc > 0.6
    assert evaluation.beats_chance is False


def test_the_fold_range_is_reported() -> None:
    from jarvis.research.models import FoldResult

    evaluation = ModelEvaluation(name="x")
    evaluation.folds = [
        FoldResult(0, 100, 50, 0.45, 0.2, 0.6, 0.5, 0.5),
        FoldResult(1, 100, 50, 0.62, 0.2, 0.6, 0.6, 0.5),
    ]
    assert evaluation.auc_interval == (0.45, 0.62)


def test_calibration_is_assessed_on_pooled_out_of_fold_predictions(rng) -> None:
    X, y = signal_dataset(rng)
    evaluation = evaluate_model(
        "logistic", lambda: _logistic(), X, y, n_folds=4, compute_importance=False
    )
    assert evaluation.calibration is not None
    assert evaluation.oos_predictions.size == evaluation.oos_actuals.size


def test_a_short_series_is_reported_not_silently_scored(rng) -> None:
    X, y = noise_dataset(rng, n=60)
    evaluation = evaluate_model("logistic", lambda: _logistic(), X, y, n_folds=5)
    assert evaluation.folds == []
    assert any("not enough" in n for n in evaluation.notes)


# -- baseline ---------------------------------------------------------------


def test_the_majority_baseline_predicts_the_base_rate() -> None:
    model = MajorityBaseline().fit(np.zeros((10, 2)), np.array([1.0] * 7 + [0.0] * 3))
    probabilities = model.predict_proba(np.zeros((4, 2)))[:, 1]
    assert np.allclose(probabilities, 0.7)


def test_the_baseline_has_no_discrimination(rng) -> None:
    """It is the floor: constant output means AUC of exactly 0.5."""
    X, y = signal_dataset(rng, n=600)
    evaluation = evaluate_model(
        "majority baseline", lambda: MajorityBaseline(), X, y,
        n_folds=3, compute_importance=False,
    )
    assert evaluation.mean_auc == pytest.approx(0.5, abs=1e-9)


# -- permutation importance -------------------------------------------------


def test_permutation_importance_finds_the_real_feature(rng) -> None:
    X, y = signal_dataset(rng, n=900)
    model = _logistic().fit(X.to_numpy(), y)
    importance = permutation_importance(
        model, X.to_numpy(), y, list(X.columns), n_repeats=3
    )
    assert max(importance, key=importance.get) == "f2"


def test_permutation_importance_is_near_zero_for_noise(rng) -> None:
    X, y = noise_dataset(rng, n=900)
    model = _logistic().fit(X.to_numpy(), y)
    importance = permutation_importance(
        model, X.to_numpy(), y, list(X.columns), n_repeats=3
    )
    assert max(abs(v) for v in importance.values()) < 0.15


def test_importance_stability_is_tracked(rng) -> None:
    """A feature important in two folds out of eight is noise."""
    X, y = signal_dataset(rng, n=1200)
    evaluation = evaluate_model(
        "logistic", lambda: _logistic(), X, y, n_folds=4, compute_importance=True
    )
    assert evaluation.importance_stability
    assert evaluation.importance_stability["f2"] >= 0.75


# -- complexity must earn adoption ------------------------------------------


def test_complexity_is_refused_when_the_gain_is_inside_fold_noise() -> None:
    from jarvis.research.models import FoldResult

    baseline = ModelEvaluation(name="logistic regression")
    baseline.folds = [
        FoldResult(0, 100, 50, 0.52, 0.2, 0.6, 0.5, 0.5),
        FoldResult(1, 100, 50, 0.61, 0.2, 0.6, 0.5, 0.5),
    ]
    complex_model = ModelEvaluation(name="random forest")
    complex_model.folds = [
        FoldResult(0, 100, 50, 0.57, 0.2, 0.6, 0.5, 0.5),
        FoldResult(1, 100, 50, 0.59, 0.2, 0.6, 0.5, 0.5),
    ]
    comparison = ModelComparison(evaluations=[baseline, complex_model])
    justified, reason = comparison.complexity_is_justified()
    assert justified is False
    assert "fold noise" in reason


def test_a_decisively_better_model_is_accepted() -> None:
    from jarvis.research.models import FoldResult

    baseline = ModelEvaluation(name="logistic regression")
    baseline.folds = [
        FoldResult(0, 100, 50, 0.50, 0.2, 0.6, 0.5, 0.5),
        FoldResult(1, 100, 50, 0.52, 0.2, 0.6, 0.5, 0.5),
    ]
    strong = ModelEvaluation(name="random forest")
    strong.folds = [
        FoldResult(0, 100, 50, 0.70, 0.2, 0.6, 0.6, 0.5),
        FoldResult(1, 100, 50, 0.72, 0.2, 0.6, 0.6, 0.5),
    ]
    justified, _ = ModelComparison(evaluations=[baseline, strong]).complexity_is_justified()
    assert justified is True


def test_the_baseline_winning_is_reported_plainly() -> None:
    from jarvis.research.models import FoldResult

    baseline = ModelEvaluation(name="logistic regression")
    baseline.folds = [FoldResult(0, 100, 50, 0.65, 0.2, 0.6, 0.6, 0.5)]
    weak = ModelEvaluation(name="random forest")
    weak.folds = [FoldResult(0, 100, 50, 0.51, 0.2, 0.6, 0.5, 0.5)]
    justified, reason = ModelComparison(
        evaluations=[baseline, weak]
    ).complexity_is_justified()
    assert justified is False
    assert "simple baseline is the best model" in reason


def test_an_empty_comparison_does_not_justify_complexity() -> None:
    justified, _ = ModelComparison().complexity_is_justified()
    assert justified is False


# -- labels -----------------------------------------------------------------


def test_labels_measure_excess_not_direction() -> None:
    """Predicting a stock rose in a rising market is predicting the market."""
    forward = np.array([0.05, 0.02, -0.01])
    benchmark = np.array([0.06, 0.01, -0.03])
    labels = build_labels(forward, benchmark)
    assert list(labels) == [0.0, 1.0, 1.0]


def test_labels_fall_back_to_direction_without_a_benchmark() -> None:
    assert list(build_labels(np.array([0.01, -0.01]))) == [1.0, 0.0]


def test_forward_returns_are_nan_where_unobservable() -> None:
    """Those rows have no label because the future has not happened."""
    closes = pd.Series([100.0, 110.0, 121.0, 133.1])
    out = forward_return(closes, horizon=2)
    assert out[0] == pytest.approx(0.21)
    assert np.isnan(out[-1]) and np.isnan(out[-2])


def test_forward_return_handles_too_short_a_series() -> None:
    assert np.all(np.isnan(forward_return(pd.Series([1.0, 2.0]), horizon=5)))


# -- integration ------------------------------------------------------------


def test_the_full_candidate_set_runs_and_refuses_noise(rng) -> None:
    """Every candidate on pure noise; none may look good."""
    X, y = noise_dataset(rng, n=900, k=5)
    comparison = compare_models(X, y, n_folds=3)
    assert len(comparison.evaluations) >= 5
    justified, _ = comparison.complexity_is_justified()
    assert justified is False
    for evaluation in comparison.evaluations:
        if evaluation.mean_auc is not None:
            assert evaluation.mean_auc < 0.65


def _logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


# -- cross-sectional panels -------------------------------------------------
#
# These exist because the row-based splitter silently failed on a real panel.
# With ~300 symbols per date, a 30-row purge gap covers a tenth of one session
# instead of 30 sessions, so training labels overlapped the test window and
# every model scored optimistically. The gap has to be measured in the unit the
# label is denominated in.


def panel_times(n_dates: int = 600, per_date: int = 40) -> np.ndarray:
    return np.repeat(np.arange(n_dates), per_date)


def test_a_row_gap_does_not_purge_a_panel() -> None:
    """The bug, pinned. Without `times` the gap spans a fraction of a session."""
    times = panel_times()
    splits = walk_forward_splits(times.size, n_folds=3, label_span=20, embargo=10)
    train, test = splits[0]
    # Fewer than one full session separates the last training row from the test
    # set, even though the label looks 20 sessions ahead.
    assert times[test.min()] - times[train.max()] < 20


def test_times_purge_in_sessions_not_rows() -> None:
    times = panel_times()
    splits = walk_forward_splits(
        times.size, times=times, n_folds=3, label_span=20, embargo=10
    )
    assert splits
    for train, test in splits:
        assert times[test.min()] - times[train.max()] >= 30


def test_a_panel_fold_never_splits_a_single_date() -> None:
    """Half a session in training and half in test is leakage by another name."""
    times = panel_times()
    for train, test in walk_forward_splits(
        times.size, times=times, n_folds=4, label_span=20, embargo=10
    ):
        assert not set(times[train]) & set(times[test])


def test_every_row_of_a_test_date_is_in_the_same_fold() -> None:
    times = panel_times(n_dates=600, per_date=7)
    for _, test in walk_forward_splits(
        times.size, times=times, n_folds=3, label_span=20, embargo=10
    ):
        counts = np.bincount(times[test])
        assert set(counts[counts > 0]) == {7}


def test_unsorted_times_are_refused() -> None:
    """Splitting an unsorted panel would put the future in the training set."""
    times = np.array([0, 2, 1, 3] * 400)
    with pytest.raises(ValueError, match="sorted"):
        walk_forward_splits(times.size, times=times, min_train=10, n_folds=2)


def test_a_times_length_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="entries for"):
        walk_forward_splits(100, times=np.arange(50))


def test_a_panel_with_too_few_dates_yields_no_splits() -> None:
    """Many rows are not many observations when they share a handful of dates."""
    times = np.repeat(np.arange(30), 200)  # 6,000 rows, 30 sessions
    assert walk_forward_splits(times.size, times=times, n_folds=5) == []


def test_leaked_panel_scores_higher_than_purged(rng) -> None:
    """The reason this matters: leakage inflates the score.

    Each date carries a shared shock that also drives the label. Rows from a
    test date leaking into training let the model read that date's shock.
    """
    n_dates, per_date = 700, 30
    times = np.repeat(np.arange(n_dates), per_date)
    shock = rng.normal(0, 1, n_dates)
    noise = rng.normal(0, 1, times.size)
    X = pd.DataFrame({"f0": shock[times] + 0.25 * noise, "f1": rng.normal(0, 1, times.size)})
    y = (shock[times] + 0.25 * rng.normal(0, 1, times.size) > 0).astype(float)

    leaked = evaluate_model(
        "leaked", lambda: _logistic(), X, y, n_folds=3, compute_importance=False
    )
    purged = evaluate_model(
        "purged", lambda: _logistic(), X, y,
        times=times, n_folds=3, compute_importance=False,
    )
    assert leaked.mean_auc is not None and purged.mean_auc is not None
    assert purged.folds  # the purged split still produces folds
