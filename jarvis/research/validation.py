"""Anti-overfitting validation.

A backtest is a hypothesis test run by someone who wants a particular answer.
This module holds the corrections that make the answer trustworthy, and the
promotion criteria in `strategy.py` already refuse to advance a strategy without
them.

Four things live here.

**Walk-forward windows.** Fit on a past window, test on the window immediately
after, roll forward. Any parameter chosen by looking at the whole sample is
chosen with knowledge the strategy would not have had.

**Purging and embargo.** When labels overlap -- a 20-day forward return computed
daily -- a train row and a test row can share days, so the test set has already
seen part of its own answer. Purging drops train rows whose label window touches
the test set; the embargo drops a further margin after it, because serial
correlation leaks across the boundary even without overlap.

**Deflated Sharpe.** Testing twenty variations and keeping the best produces a
high Sharpe from noise alone. The deflated Sharpe asks whether the observed
figure exceeds what the *best of N tries* would be expected to produce by
chance, and it needs the true number of trials -- which is why the research
ledger counts them.

**Probability of backtest overfitting.** Splits performance into blocks, and
asks how often the configuration that looked best in-sample lands below median
out-of-sample. A PBO near 0.5 means the selection carried no information.

`scipy` is deliberately not a dependency here: the two normal functions needed
are implemented directly, so the validation layer stays importable in the live
process without pulling a research stack behind it.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

# Euler-Mascheroni constant, used in the expected-maximum-Sharpe term.
EULER_GAMMA = 0.5772156649015329


# -- normal distribution ----------------------------------------------------


def normal_cdf(x: float) -> float:
    """Standard normal CDF, exact via the error function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_ppf(p: float) -> float:
    """Standard normal inverse CDF (Acklam's rational approximation).

    Accurate to roughly 1e-9 over the usable range, which is far tighter than
    the uncertainty in any Sharpe ratio it will be applied to.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")

    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]

    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


# -- walk-forward -----------------------------------------------------------


@dataclass(frozen=True)
class Window:
    train_start: dt.date
    train_end: dt.date
    test_start: dt.date
    test_end: dt.date

    @property
    def train_days(self) -> int:
        return (self.train_end - self.train_start).days

    @property
    def test_days(self) -> int:
        return (self.test_end - self.test_start).days


def walk_forward_windows(
    start: dt.date,
    end: dt.date,
    *,
    train_months: int = 36,
    test_months: int = 6,
    step_months: int | None = None,
    anchored: bool = False,
) -> list[Window]:
    """Rolling (or anchored) train/test windows.

    `anchored=True` keeps the training start fixed and grows the window, which
    suits a strategy meant to learn from all available history. Rolling suits
    one that should adapt and forget. Neither is universally right; picking by
    which produced better results is itself overfitting.
    """
    step_months = step_months or test_months
    windows: list[Window] = []

    def add_months(date: dt.date, months: int) -> dt.date:
        month = date.month - 1 + months
        year = date.year + month // 12
        month = month % 12 + 1
        day = min(date.day, [31, 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28,
                             31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1])
        return dt.date(year, month, day)

    train_start = start
    while True:
        train_end = add_months(train_start, train_months)
        test_start = train_end
        test_end = add_months(test_start, test_months)
        if test_end > end:
            break
        windows.append(
            Window(
                train_start=start if anchored else train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        train_start = add_months(train_start, step_months)
    return windows


# -- purged cross-validation ------------------------------------------------


def purged_kfold_indices(
    n_samples: int,
    n_splits: int = 5,
    *,
    label_span: int = 1,
    embargo_pct: float = 0.01,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold splits with purging and an embargo.

    `label_span` is how many observations a single label spans -- for a 20-day
    forward return computed daily, 20. Train rows whose label window overlaps
    the test fold are dropped (purged), and a further `embargo_pct` of the
    sample immediately after the fold is dropped as well.

    Without this, overlapping labels leak the test answer into training and
    every cross-validated score is optimistic.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    indices = np.arange(n_samples)
    fold_size = n_samples // n_splits
    embargo = int(n_samples * embargo_pct)
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    for fold in range(n_splits):
        test_start = fold * fold_size
        test_end = n_samples if fold == n_splits - 1 else (fold + 1) * fold_size
        test_idx = indices[test_start:test_end]

        # Purge: a train row at t carries a label reaching t + label_span, so it
        # overlaps the test fold if it starts within label_span before it.
        purge_start = max(0, test_start - label_span)
        purge_end = min(n_samples, test_end + label_span + embargo)

        train_idx = np.concatenate(
            [indices[:purge_start], indices[purge_end:]]
        )
        if len(train_idx) and len(test_idx):
            splits.append((train_idx, test_idx))
    return splits


# -- deflated Sharpe --------------------------------------------------------


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum Sharpe from `n_trials` independent tries under the null.

    This is the bar a genuine result has to clear. Try enough variations and
    something will look excellent purely by chance; this quantifies how
    excellent "purely by chance" looks.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if n_trials == 1:
        return 0.0
    sd = math.sqrt(max(sharpe_variance, 0.0))
    term = (1 - EULER_GAMMA) * normal_ppf(1 - 1.0 / n_trials) + EULER_GAMMA * normal_ppf(
        1 - 1.0 / (n_trials * math.e)
    )
    return sd * term


def deflated_sharpe_ratio(
    observed_sharpe: float,
    returns: pd.Series,
    n_trials: int,
    *,
    periods_per_year: int = 252,
    effective_n: float | None = None,
) -> float | None:
    """Probability the observed Sharpe reflects skill rather than selection.

    Corrects for three things a raw Sharpe ignores: how many variations were
    tried, how non-normal the returns were (skew and fat tails inflate Sharpe),
    and how short the sample was.

    Returns a probability in [0, 1]. Below about 0.95 the result is not
    distinguishable from the best of N random tries.

    The sample length is the EFFECTIVE count, not the row count (audit A96):
    overlapping horizon returns or a repeated outcome add rows without adding
    independent evidence, and with the raw count, copying each outcome twenty
    times moved this probability from 0.21 to 0.9999. Pass `effective_n` when
    the dependence is known by construction; otherwise it is estimated from
    the series' own autocorrelation.
    """
    from jarvis.statistics.significance import effective_sample_size

    rows = len(returns)
    if rows < 20:
        return None
    n = float(effective_n) if effective_n is not None else effective_sample_size(
        np.asarray(returns, dtype="float64"))
    n = min(n, float(rows))
    if n < 20:
        return None

    sharpe_per_period = observed_sharpe / math.sqrt(periods_per_year)
    skew = float(returns.skew())
    kurt = float(returns.kurtosis()) + 3.0  # pandas gives excess kurtosis

    # Variance of the Sharpe estimator across trials, used for the null bar.
    sharpe_variance = (
        1 - skew * sharpe_per_period + (kurt - 1) / 4.0 * sharpe_per_period**2
    ) / (n - 1)
    if sharpe_variance <= 0:
        return None

    threshold = expected_max_sharpe(n_trials, sharpe_variance)
    numerator = (sharpe_per_period - threshold) * math.sqrt(n - 1)
    denominator = math.sqrt(
        1 - skew * sharpe_per_period + (kurt - 1) / 4.0 * sharpe_per_period**2
    )
    if denominator <= 0:
        return None
    return float(normal_cdf(numerator / denominator))


# -- probability of backtest overfitting ------------------------------------


def probability_of_backtest_overfitting(
    performance: pd.DataFrame, n_splits: int = 8
) -> float | None:
    """PBO via combinatorially symmetric cross-validation.

    `performance` has one column per configuration tried and one row per period.
    The sample is cut into `n_splits` blocks; for every way of choosing half the
    blocks as in-sample, the best in-sample configuration is found and its
    out-of-sample rank recorded. PBO is the fraction of those trials where the
    in-sample winner landed below the out-of-sample median.

    A PBO near 0.5 means selecting the best configuration told you nothing --
    the ranking did not survive the split.
    """
    n_periods, n_configs = performance.shape
    if n_configs < 2 or n_splits < 2 or n_periods < n_splits * 2:
        return None
    if n_splits % 2 != 0:
        n_splits -= 1

    block_size = n_periods // n_splits
    blocks = [
        performance.iloc[i * block_size : (i + 1) * block_size]
        for i in range(n_splits)
    ]

    below_median = 0
    total = 0
    half = n_splits // 2

    for in_sample_blocks in combinations(range(n_splits), half):
        out_blocks = [i for i in range(n_splits) if i not in in_sample_blocks]
        in_sample = pd.concat([blocks[i] for i in in_sample_blocks])
        out_sample = pd.concat([blocks[i] for i in out_blocks])

        in_perf = in_sample.mean()
        out_perf = out_sample.mean()
        if in_perf.isna().all() or out_perf.isna().all():
            continue

        best = in_perf.idxmax()
        # Rank of the in-sample winner among out-of-sample results.
        ranks = out_perf.rank(ascending=True, pct=True)
        if ranks[best] < 0.5:
            below_median += 1
        total += 1

    return None if total == 0 else below_median / total


# -- bootstrap --------------------------------------------------------------


def block_bootstrap_ci(
    returns: pd.Series,
    *,
    statistic: str = "mean",
    block_size: int = 20,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Confidence interval by moving-block bootstrap.

    Blocks rather than individual observations because daily returns are
    serially correlated: an iid bootstrap would resample away the autocorrelation
    and produce an interval far too narrow, which is the kind of error that makes
    a marginal strategy look decisively profitable.

    A lower bound above zero is what the promotion criteria require.
    """
    n = len(returns)
    if n < block_size * 2:
        return None

    values = returns.to_numpy()
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    stats = np.empty(n_resamples)

    for i in range(n_resamples):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([values[s : s + block_size] for s in starts])[:n]
        if statistic == "mean":
            stats[i] = sample.mean()
        elif statistic == "sharpe":
            sd = sample.std(ddof=1)
            stats[i] = sample.mean() / sd * math.sqrt(252) if sd > 0 else 0.0
        else:
            raise ValueError(f"unknown statistic {statistic!r}")

    alpha = (1 - confidence) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


@dataclass
class ValidationReport:
    """The evidence a strategy needs before it may be promoted."""

    n_trials: int
    observed_sharpe: float | None = None
    deflated_sharpe: float | None = None
    pbo: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    walk_forward_windows: int = 0
    walk_forward_positive: int = 0
    notes: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.notes is None:
            self.notes = []

    @property
    def ci_excludes_zero(self) -> bool | None:
        return None if self.ci_low is None else self.ci_low > 0

    @property
    def passes(self) -> bool:
        """Deliberately strict: every check must be present *and* pass.

        A missing statistic is a failure, not a pass. Treating "not computed"
        as acceptable is how an unvalidated strategy reaches capital.
        """
        if self.deflated_sharpe is None or self.deflated_sharpe < 0.95:
            return False
        if self.pbo is None or self.pbo > 0.5:
            return False
        if self.ci_excludes_zero is not True:
            return False
        if self.walk_forward_windows == 0:
            return False
        return self.walk_forward_positive / self.walk_forward_windows >= 0.5

    def render(self) -> str:
        def fmt(v: float | None, spec: str = ".3f") -> str:
            return "n/a" if v is None else format(v, spec)

        lines = [
            f"trials tested        {self.n_trials}",
            f"observed Sharpe      {fmt(self.observed_sharpe, '.2f')}",
            f"deflated Sharpe      {fmt(self.deflated_sharpe)}  "
            f"(needs > 0.95)",
            f"PBO                  {fmt(self.pbo)}  (needs < 0.50)",
            f"bootstrap 95% CI     [{fmt(self.ci_low, '.5f')}, "
            f"{fmt(self.ci_high, '.5f')}]  (low must exceed 0)",
            f"walk-forward         {self.walk_forward_positive}/"
            f"{self.walk_forward_windows} windows positive",
            f"VERDICT              {'PASS' if self.passes else 'FAIL'}",
        ]
        lines.extend(f"note  {n}" for n in self.notes)
        return "\n".join(lines)
