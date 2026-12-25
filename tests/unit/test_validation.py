"""Anti-overfitting validation.

The tests that matter are the discriminating ones: does the machinery reject
noise and accept genuine persistence. Several of these statistics are
high-variance by construction, so they are tested for the property they must
have rather than for a specific value.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.research.validation import (
    ValidationReport,
    block_bootstrap_ci,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    normal_cdf,
    normal_ppf,
    probability_of_backtest_overfitting,
    purged_kfold_indices,
    walk_forward_windows,
)

# -- normal distribution ----------------------------------------------------


@pytest.mark.parametrize(
    "x,expected",
    [(0.0, 0.5), (1.96, 0.975), (-1.96, 0.025), (1.645, 0.95)],
)
def test_normal_cdf_matches_known_values(x: float, expected: float) -> None:
    assert normal_cdf(x) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("p,expected", [(0.5, 0.0), (0.975, 1.96), (0.95, 1.6449)])
def test_normal_ppf_matches_known_values(p: float, expected: float) -> None:
    assert normal_ppf(p) == pytest.approx(expected, abs=1e-4)


def test_ppf_and_cdf_are_inverses() -> None:
    for p in (0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
        assert normal_cdf(normal_ppf(p)) == pytest.approx(p, abs=1e-6)


def test_ppf_rejects_values_outside_the_unit_interval() -> None:
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            normal_ppf(bad)


# -- expected maximum Sharpe ------------------------------------------------


def test_a_single_trial_needs_no_deflation() -> None:
    assert expected_max_sharpe(1, 0.01) == 0.0


def test_the_bar_rises_with_the_number_of_trials() -> None:
    """Try enough variations and something looks excellent by chance."""
    bars = [expected_max_sharpe(n, 0.01) for n in (2, 10, 100, 1000)]
    assert bars == sorted(bars)
    assert bars[-1] > bars[0]


# -- deflated Sharpe --------------------------------------------------------


def test_noise_is_rejected_however_it_is_dressed_up() -> None:
    rng = np.random.default_rng(7)
    noise = pd.Series(rng.normal(0.0005, 0.01, 1000))
    sharpe = noise.mean() / noise.std(ddof=1) * np.sqrt(252)
    for trials in (1, 50, 500):
        assert deflated_sharpe_ratio(sharpe, noise, trials) < 0.95


def test_more_trials_make_the_same_result_less_credible() -> None:
    """The core correction: twenty tries and one try are not equal evidence."""
    rng = np.random.default_rng(3)
    returns = pd.Series(rng.normal(0.0015, 0.01, 1000))
    sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
    one = deflated_sharpe_ratio(sharpe, returns, 1)
    many = deflated_sharpe_ratio(sharpe, returns, 200)
    assert many < one


def test_a_strong_persistent_edge_survives_deflation() -> None:
    rng = np.random.default_rng(5)
    strong = pd.Series(rng.normal(0.0025, 0.005, 1500))
    sharpe = strong.mean() / strong.std(ddof=1) * np.sqrt(252)
    assert deflated_sharpe_ratio(sharpe, strong, 10) > 0.95


def test_too_short_a_sample_returns_none_not_a_score() -> None:
    tiny = pd.Series([0.01, -0.005, 0.02])
    assert deflated_sharpe_ratio(1.5, tiny, 1) is None


# -- PBO --------------------------------------------------------------------


def test_a_genuinely_superior_config_gives_a_low_pbo() -> None:
    """The discriminating case: real persistence must be detected."""
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(rng.normal(0, 0.01, (400, 10)))
    frame[3] += 0.004
    assert probability_of_backtest_overfitting(frame) < 0.1


def test_pbo_needs_enough_configurations_to_mean_anything() -> None:
    frame = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (400, 1)))
    assert probability_of_backtest_overfitting(frame) is None


def test_pbo_needs_enough_periods() -> None:
    frame = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (5, 10)))
    assert probability_of_backtest_overfitting(frame) is None


def test_pbo_is_a_probability() -> None:
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(rng.normal(0, 0.01, (400, 12)))
    value = probability_of_backtest_overfitting(frame)
    assert 0.0 <= value <= 1.0


# -- bootstrap --------------------------------------------------------------


def test_noise_produces_an_interval_spanning_zero() -> None:
    rng = np.random.default_rng(13)
    noise = pd.Series(rng.normal(0.0, 0.01, 800))
    low, high = block_bootstrap_ci(noise, n_resamples=300)
    assert low < 0 < high


def test_a_real_edge_produces_an_interval_above_zero() -> None:
    rng = np.random.default_rng(17)
    edged = pd.Series(rng.normal(0.002, 0.005, 800))
    low, _ = block_bootstrap_ci(edged, n_resamples=300)
    assert low > 0


def test_bootstrap_is_deterministic_for_a_seed() -> None:
    """Two runs of the same validation must not disagree."""
    returns = pd.Series(np.random.default_rng(4).normal(0.001, 0.01, 500))
    assert block_bootstrap_ci(returns, n_resamples=200) == block_bootstrap_ci(
        returns, n_resamples=200
    )


def test_too_short_a_series_returns_none(  ) -> None:
    assert block_bootstrap_ci(pd.Series([0.01] * 10), block_size=20) is None


# -- walk-forward -----------------------------------------------------------


def test_windows_do_not_overlap_train_and_test() -> None:
    windows = walk_forward_windows(dt.date(2015, 1, 1), dt.date(2026, 1, 1))
    assert windows
    for window in windows:
        assert window.train_end <= window.test_start


def test_windows_advance_through_time() -> None:
    windows = walk_forward_windows(dt.date(2015, 1, 1), dt.date(2026, 1, 1))
    starts = [w.test_start for w in windows]
    assert starts == sorted(starts)
    assert len(set(starts)) == len(starts)


def test_anchored_windows_keep_the_same_training_start() -> None:
    windows = walk_forward_windows(
        dt.date(2015, 1, 1), dt.date(2026, 1, 1), anchored=True
    )
    assert len({w.train_start for w in windows}) == 1


def test_rolling_windows_move_the_training_start() -> None:
    windows = walk_forward_windows(dt.date(2015, 1, 1), dt.date(2026, 1, 1))
    assert len({w.train_start for w in windows}) > 1


def test_no_window_extends_past_the_end_date() -> None:
    end = dt.date(2026, 1, 1)
    for window in walk_forward_windows(dt.date(2015, 1, 1), end):
        assert window.test_end <= end


# -- purged cross-validation ------------------------------------------------


def test_train_and_test_never_share_an_index() -> None:
    for train, test in purged_kfold_indices(1000, 5, label_span=20):
        assert not set(train) & set(test)


def test_overlapping_labels_are_purged_from_training() -> None:
    """A 20-day label means a train row 5 days before the fold sees into it."""
    splits = purged_kfold_indices(1000, 5, label_span=20, embargo_pct=0.0)
    train, test = splits[2]
    before = train[train < test[0]]
    assert len(before) > 0
    # Nothing within label_span of the fold start survives.
    assert test[0] - before.max() > 20


def test_the_embargo_extends_the_gap_after_the_fold() -> None:
    no_embargo = purged_kfold_indices(1000, 5, label_span=20, embargo_pct=0.0)[2]
    with_embargo = purged_kfold_indices(1000, 5, label_span=20, embargo_pct=0.05)[2]
    assert len(with_embargo[0]) < len(no_embargo[0])


def test_at_least_two_folds_are_required() -> None:
    with pytest.raises(ValueError):
        purged_kfold_indices(100, 1)


# -- the report -------------------------------------------------------------


def test_a_complete_passing_report_passes() -> None:
    report = ValidationReport(
        n_trials=5,
        observed_sharpe=1.2,
        deflated_sharpe=0.97,
        pbo=0.2,
        ci_low=0.0004,
        ci_high=0.002,
        walk_forward_windows=8,
        walk_forward_positive=6,
    )
    assert report.passes is True


def test_a_missing_statistic_is_a_failure_not_a_pass() -> None:
    """Treating 'not computed' as acceptable is how unvalidated strategies ship."""
    for missing in ("deflated_sharpe", "pbo", "ci_low"):
        kwargs = dict(
            n_trials=5,
            deflated_sharpe=0.97,
            pbo=0.2,
            ci_low=0.0004,
            walk_forward_windows=8,
            walk_forward_positive=6,
        )
        kwargs[missing] = None
        assert ValidationReport(**kwargs).passes is False


def test_a_high_pbo_fails() -> None:
    report = ValidationReport(
        n_trials=5, deflated_sharpe=0.99, pbo=0.8, ci_low=0.001,
        walk_forward_windows=8, walk_forward_positive=8,
    )
    assert report.passes is False


def test_a_confidence_interval_touching_zero_fails() -> None:
    report = ValidationReport(
        n_trials=5, deflated_sharpe=0.99, pbo=0.1, ci_low=-0.0001,
        walk_forward_windows=8, walk_forward_positive=8,
    )
    assert report.ci_excludes_zero is False
    assert report.passes is False


def test_mostly_negative_walk_forward_windows_fail() -> None:
    report = ValidationReport(
        n_trials=5, deflated_sharpe=0.99, pbo=0.1, ci_low=0.001,
        walk_forward_windows=10, walk_forward_positive=3,
    )
    assert report.passes is False


def test_deflated_sharpe_does_not_count_repeated_outcomes_as_evidence():
    """Audit A96: copying each outcome twenty times must not manufacture skill."""
    base = np.array([-0.02, 0.03] * 20)
    repeated = np.repeat(base, 20)

    def sharpe(x):
        return x.mean() / x.std(ddof=1) * np.sqrt(252)

    original = deflated_sharpe_ratio(sharpe(base), pd.Series(base), 27)
    copied = deflated_sharpe_ratio(sharpe(repeated), pd.Series(repeated), 27)
    assert original < 0.5
    assert copied < 0.95  # the raw row count gave 0.9999
    # Known dependence can be stated directly: 40 independent outcomes.
    assert deflated_sharpe_ratio(sharpe(repeated), pd.Series(repeated), 27, effective_n=40) == pytest.approx(
        original, abs=0.02)
