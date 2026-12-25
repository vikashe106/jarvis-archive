"""Does the fundamental panel predict anything, and is it worth money?

The same gauntlet the price-feature panel went through and failed: purged
time-aware walk-forward, every model against a majority baseline, conformal
abstention, net expectancy after costs, and regime conditioning. Running a new
feature set through a weaker test than the one that rejected the last set would
make the comparison meaningless.

Missing values are filled with the **cross-sectional median of that date**, never
with zero and never with a full-sample statistic. The cross-section on a date is
knowable on that date, so this leaks nothing; zero-filling would put the
companies we know least about in the middle of every sort, and a full-sample
median would use the future. The count of filled fields is kept as a feature,
because how much a filer does not report is itself information.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from jarvis.research.fundamental_features import FEATURE_NAMES
from jarvis.research.models import (
    build_labels,
    compare_models,
    default_candidates,
    evaluate_model,
)
from jarvis.statistics.bootstrap import bootstrap_statistic
from jarvis.statistics.conformal import ClassificationConformal
from jarvis.statistics.regime_conditional import (
    conditional_statistics,
    trailing_quantile_bins,
)
from jarvis.statistics.significance import effective_sample_size, mean_significance

ONE_WAY_COST_BPS = 5.0
TOP_FRACTION = 0.20
MIN_NAMES = 8


def prepare(panel: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Features, labels, and the surviving panel rows, aligned."""
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)

    features = panel[list(FEATURE_NAMES)].copy()
    missing_before = features.isna()
    # Per-date cross-sectional median: knowable on the date, so no leakage.
    features = features.groupby(panel["date"], group_keys=False).transform(
        lambda column: column.fillna(column.median())
    )
    # A date where nobody reported a field has no median; drop the field's
    # contribution rather than inventing one.
    features = features.fillna(0.0)
    features["n_missing"] = missing_before.sum(axis=1).to_numpy()

    labels = build_labels(
        panel["forward"].to_numpy(), panel["bench_forward"].to_numpy()
    )
    fill_rate = float(missing_before.to_numpy().mean())
    print(f"imputed {fill_rate:.1%} of feature cells with the per-date median")
    return features, labels, panel


def decile_returns(panel: pd.DataFrame, scores: np.ndarray, rows: np.ndarray):
    selected = panel.iloc[rows].copy()
    selected["score"] = scores
    cost = 2 * ONE_WAY_COST_BPS / 10_000.0
    records = []
    for date, group in selected.groupby("date", sort=True):
        if len(group) < MIN_NAMES:
            continue
        take = max(1, int(round(len(group) * TOP_FRACTION)))
        top = group.nlargest(take, "score")
        records.append(
            {
                "date": date,
                "n_held": take,
                "net": float(top["forward"].mean()) - cost,
                "benchmark": float(top["bench_forward"].iloc[0]),
                "universe": float(group["forward"].mean()),
            }
        )
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame["excess_vs_benchmark"] = frame["net"] - frame["benchmark"]
    frame["excess_vs_universe"] = frame["net"] - frame["universe"]
    return frame


def report_series(name: str, values: np.ndarray, *, periods_per_year: float = 12.0):
    if values.size < 20:
        return f"{name}: only {values.size} observations, not assessed"
    mean = float(np.mean(values))
    boot = bootstrap_statistic(
        values, np.mean, method="moving_block", confidence=0.95,
        interval="bca", seed=42,
    )
    significance = mean_significance(values)
    annual = (1 + mean) ** periods_per_year - 1 if mean > -1 else float("nan")
    # An interval entirely below zero excludes it just as much as one above.
    # Testing only the lower bound labelled a significantly NEGATIVE result
    # "spans zero", which reads as "no effect" when the finding is that the
    # effect is real and costs money.
    if boot.lower > 0:
        verdict = "excludes zero (positive)"
    elif boot.upper < 0:
        verdict = "excludes zero (NEGATIVE)"
    else:
        verdict = "spans zero"
    return (
        f"{name}\n"
        f"  mean per month    {mean:+.4%}  (annualised ~{annual:+.1%})\n"
        f"  95% block CI      [{boot.lower:+.4%}, {boot.upper:+.4%}]  {verdict}\n"
        f"  HAC t-statistic   {significance.t_statistic:+.2f}  p={significance.p_value:.4f}\n"
        f"  observations      {values.size} raw, "
        f"{effective_sample_size(values):.0f} effective\n"
        f"  hit rate          {float(np.mean(values > 0)):.1%}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default="data/panels/fundamental_panel.parquet")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-train", type=int, default=36)
    parser.add_argument("--model", default="random forest")
    args = parser.parse_args()

    panel = pd.read_parquet(args.panel)
    X, y, panel = prepare(panel)
    times = panel["date"].to_numpy()

    print(f"panel        {len(X):,} rows x {X.shape[1]} features")
    print(f"rebalances   {panel['date'].nunique()}")
    print(f"base rate    {y.mean():.1%} beat SPY over the next month")
    print(f"effective n  {effective_sample_size(panel['forward'].to_numpy()):,.0f}")
    print()

    comparison = compare_models(
        X, y, times=times, n_folds=args.folds,
        label_span=1, embargo=1, min_train=args.min_train,
    )
    print(comparison.render())

    print()
    print("=" * 72)
    print("ECONOMICS")
    print("=" * 72)
    candidates = default_candidates()
    evaluation = evaluate_model(
        args.model, candidates[args.model], X, y, times=times,
        n_folds=args.folds, label_span=1, embargo=1,
        min_train=args.min_train, compute_importance=False,
    )
    if evaluation.oos_index.size == 0:
        print("no out-of-sample predictions")
        return 1

    returns = decile_returns(panel, evaluation.oos_predictions, evaluation.oos_index)
    if returns.empty:
        print("no rebalance dates with enough names")
        return 1

    print(f"top {TOP_FRACTION:.0%} by {args.model} score, equal weight, monthly")
    print(f"{len(returns)} rebalances, {returns['date'].min()} .. {returns['date'].max()}")
    print()
    for label, column in (
        ("NET EXCESS vs SPY  <- the claim that matters", "excess_vs_benchmark"),
        ("NET EXCESS vs equal-weight universe", "excess_vs_universe"),
    ):
        print(report_series(label, returns[column].to_numpy()))
        print()

    order = np.argsort(evaluation.oos_index)
    probabilities = evaluation.oos_predictions[order]
    actuals = evaluation.oos_actuals[order]
    half = probabilities.size // 2
    print("CONFORMAL ABSTENTION")
    for level in (0.10, 0.20):
        conformal = ClassificationConformal(alpha=level).calibrate(
            probabilities[:half], actuals[:half]
        )
        sets = conformal.predict_sets(probabilities[half:])
        summary = conformal.summarise(sets)
        covered = float(
            np.mean([int(a) in s for s, a in zip(sets, actuals[half:], strict=True)])
        )
        print(
            f"  at {1 - level:.0%} coverage: decisive on "
            f"{summary['decisive_rate']:.1%}, abstains on "
            f"{summary['abstention_rate']:.1%}, realised {covered:.1%}"
        )

    print()
    print("=" * 72)
    print("REGIME CONDITIONING (trailing cross-sectional dispersion)")
    print("=" * 72)
    dispersion = panel.groupby("date")["forward"].std().shift(1)
    aligned = returns.merge(
        dispersion.rename("dispersion"), left_on="date", right_index=True, how="left"
    )
    labels = trailing_quantile_bins(
        aligned["dispersion"].to_numpy(), n_bins=3, min_history=24,
        labels=("low", "mid", "high"),
    )
    print(
        conditional_statistics(
            aligned["excess_vs_benchmark"].to_numpy(), labels,
            n_permutations=2000, seed=42,
        ).render()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
