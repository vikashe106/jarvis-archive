"""Does the model's ranking make money after costs?

AUC is not money. A classifier can rank correctly 56% of the time and still lose
after spreads and commissions, because being right on small moves and wrong on
large ones nets out negative. This script converts the pooled out-of-sample
predictions into an actual rule -- buy the top decile each date, equal weight,
hold to the horizon -- and asks the only question that matters: is the net
excess over the benchmark positive, and is it distinguishable from luck?

Everything here is out of sample by construction: predictions come from folds
whose training data ended at least `label_span + embargo` sessions earlier.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.research.models import (
    build_labels,
    default_candidates,
    evaluate_model,
)
from jarvis.statistics.bootstrap import bootstrap_statistic
from jarvis.statistics.conformal import ClassificationConformal
from jarvis.statistics.regime_conditional import (
    conditional_statistics,
    trailing_quantile_bins,
)
from jarvis.statistics.significance import (
    effective_sample_size,
    mean_significance,
)
from jarvis.storage.bars import BarRepository
from scripts.run_model_comparison import HORIZON, build_panel

# One-way cost in basis points: half-spread plus slippage on a liquid name.
# Applied twice, because a position is opened and closed.
ONE_WAY_COST_BPS = 5.0
TOP_FRACTION = 0.10
MIN_NAMES_PER_DATE = 5


def decile_returns(
    panel: pd.DataFrame,
    scores: np.ndarray,
    rows: np.ndarray,
    *,
    top_fraction: float = TOP_FRACTION,
) -> pd.DataFrame:
    """Per-date net excess return of the top-scoring slice.

    Equal weight across the selected names. The cost is charged on entry and
    exit, so a strategy that reshuffles every 20 sessions pays it every 20
    sessions -- which is the honest accounting for this holding period.
    """
    selected = panel.iloc[rows].copy()
    selected["score"] = scores
    cost = 2 * ONE_WAY_COST_BPS / 10_000.0

    records: list[dict[str, float]] = []
    for date, group in selected.groupby("date", sort=True):
        if len(group) < MIN_NAMES_PER_DATE:
            continue
        take = max(1, int(round(len(group) * top_fraction)))
        top = group.nlargest(take, "score")
        bottom = group.nsmallest(take, "score")
        records.append(
            {
                "date": date,
                "n_available": len(group),
                "n_held": take,
                "gross": float(top["forward"].mean()),
                "net": float(top["forward"].mean()) - cost,
                "benchmark": float(top["bench_forward"].iloc[0]),
                "universe": float(group["forward"].mean()),
                "bottom_net": float(bottom["forward"].mean()) - cost,
            }
        )

    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame["excess_vs_benchmark"] = frame["net"] - frame["benchmark"]
    frame["excess_vs_universe"] = frame["net"] - frame["universe"]
    frame["long_short"] = frame["net"] - frame["bottom_net"]
    return frame


def report_series(name: str, values: np.ndarray, *, seed: int = 42) -> str:
    """Mean, interval and both kinds of significance for one return series."""
    if values.size < 20:
        return f"{name}: only {values.size} observations, not assessed"

    mean = float(np.mean(values))
    # Moving block, because 20-session windows sampled every 5 sessions overlap
    # four deep and an i.i.d. resample would understate the interval fourfold.
    boot = bootstrap_statistic(
        values, np.mean, method="moving_block", confidence=0.95, interval="bca", seed=seed
    )
    lower, upper = boot.lower, boot.upper
    significance = mean_significance(values)
    ess = effective_sample_size(values)

    # Overlapping 20-session windows sampled every 5 sessions: roughly four
    # windows deep. Periods per year for annualising is the sampling rate.
    periods_per_year = 252 / 5
    annual = (1 + mean) ** periods_per_year - 1 if mean > -1 else float("nan")

    verdict = "excludes zero" if lower > 0 else "spans zero"
    return (
        f"{name}\n"
        f"  mean per period   {mean:+.4%}  (annualised ~{annual:+.1%})\n"
        f"  95% block CI      [{lower:+.4%}, {upper:+.4%}]  {verdict}\n"
        f"  HAC t-statistic   {significance.t_statistic:+.2f}  p={significance.p_value:.4f}\n"
        f"  observations      {values.size} raw, {ess:.0f} effective\n"
        f"  hit rate          {float(np.mean(values > 0)):.1%}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", type=int, default=300)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--min-train",
        type=int,
        default=250,
        help="training periods before the first test fold, in sampled dates",
    )
    parser.add_argument("--model", default="random forest")
    parser.add_argument("--start", default="2016-01-04")
    args = parser.parse_args()

    bars = BarRepository(Path("data/historical"))
    print("building panel...", flush=True)
    panel = build_panel(
        bars,
        dt.date.fromisoformat(args.start),
        dt.date(2026, 8, 31),
        max_symbols=args.symbols,
    )
    if panel.empty:
        print("no usable observations")
        return 1

    y = build_labels(panel["forward"].to_numpy(), panel["bench_forward"].to_numpy())
    X = panel.drop(
        columns=[
            "date", "symbol", "forward", "bench_forward", "_price", "_dollar_volume"
        ]
    )
    times = panel["date"].to_numpy()

    candidates = default_candidates()
    if args.model not in candidates:
        print(f"unknown model {args.model!r}; choose from {list(candidates)}")
        return 1

    print(f"scoring {args.model} out of sample...", flush=True)
    evaluation = evaluate_model(
        args.model,
        candidates[args.model],
        X,
        y,
        times=times,
        n_folds=args.folds,
        label_span=HORIZON,
        embargo=10,
        min_train=args.min_train,
        compute_importance=False,
    )
    if evaluation.oos_index.size == 0:
        print("no out-of-sample predictions")
        return 1

    print(f"  AUC {evaluation.mean_auc:.3f}  over {len(evaluation.folds)} folds")
    print()

    returns = decile_returns(panel, evaluation.oos_predictions, evaluation.oos_index)
    if returns.empty:
        print("no dates with enough names to form a decile")
        return 1

    print("=" * 72)
    print(
        f"TOP {TOP_FRACTION:.0%} BY MODEL SCORE, EQUAL WEIGHT, {HORIZON}-SESSION HOLD"
    )
    print(
        f"costs {ONE_WAY_COST_BPS:.0f} bps one way, charged on entry and exit"
    )
    print(
        f"{len(returns)} rebalance dates, "
        f"{returns['date'].min()} .. {returns['date'].max()}, "
        f"median {returns['n_held'].median():.0f} names held"
    )
    print("=" * 72)
    print()

    for label, column in (
        ("NET RETURN (absolute)", "net"),
        ("NET EXCESS vs benchmark  <- the claim that matters", "excess_vs_benchmark"),
        ("NET EXCESS vs equal-weight universe", "excess_vs_universe"),
        ("LONG TOP / SHORT BOTTOM (not tradable: long-only account)", "long_short"),
    ):
        print(report_series(label, returns[column].to_numpy()))
        print()

    print("-" * 72)
    print("BY CALENDAR YEAR (net excess vs benchmark)")
    print("-" * 72)
    by_year = returns.copy()
    by_year["year"] = [d.year for d in by_year["date"]]
    for year, group in by_year.groupby("year"):
        values = group["excess_vs_benchmark"].to_numpy()
        flag = "" if values.mean() > 0 else "   <-- negative"
        print(
            f"  {year}  {values.mean():+.3%} per period over {len(values):3d} "
            f"periods, hit rate {float(np.mean(values > 0)):5.1%}{flag}"
        )

    print()
    print("-" * 72)
    print("CONFORMAL PREDICTION SETS (how often does it actually know?)")
    print("-" * 72)
    # Calibrate on the earlier half of the out-of-sample predictions and report
    # sets on the later half. Both halves are already out of sample, and the
    # split is by time so calibration never sees the period it certifies.
    order = np.argsort(evaluation.oos_index)
    probabilities = evaluation.oos_predictions[order]
    actuals = evaluation.oos_actuals[order]
    half = probabilities.size // 2
    for level in (0.10, 0.20):
        conformal = ClassificationConformal(alpha=level).calibrate(
            probabilities[:half], actuals[:half]
        )
        sets = conformal.predict_sets(probabilities[half:])
        summary = conformal.summarise(sets)
        covered = float(
            np.mean(
                [
                    int(a) in s
                    for s, a in zip(sets, actuals[half:], strict=True)
                ]
            )
        )
        print(
            f"  at {1 - level:.0%} coverage:  decisive on {summary['decisive_rate']:.1%} "
            f"of rows, abstains on {summary['abstention_rate']:.1%}, "
            f"realised coverage {covered:.1%}"
        )

    print()
    print("=" * 72)
    print("REGIME CONDITIONING")
    print("=" * 72)
    # The hypothesis from the year breakdown: the edge shows up in
    # high-dispersion environments. Cross-sectional dispersion is measured from
    # TRAILING 20-session returns, which is knowable at the rebalance, rather
    # than from the forward returns being predicted.
    dispersion_by_date = (
        panel.groupby("date")["ret_20d"].std().rename("dispersion")
    )
    aligned = returns.merge(
        dispersion_by_date, left_on="date", right_index=True, how="left"
    )
    labels = trailing_quantile_bins(
        aligned["dispersion"].to_numpy(),
        n_bins=3,
        min_history=60,
        labels=("low_dispersion", "mid_dispersion", "high_dispersion"),
    )
    excess = aligned["excess_vs_benchmark"].to_numpy()
    report = conditional_statistics(excess, labels, n_permutations=2000, seed=42)
    print(report.render())

    print()
    print("-" * 72)
    print("VERDICT")
    print("-" * 72)
    excess = returns["excess_vs_benchmark"].to_numpy()
    lower = bootstrap_statistic(
        excess, np.mean, method="moving_block", confidence=0.95, interval="bca", seed=42
    ).lower
    years = by_year.groupby("year")["excess_vs_benchmark"].mean()
    positive_years = int((years > 0).sum())
    if lower > 0 and positive_years >= len(years) - 1:
        print("  Net excess CI excludes zero and the edge is not one-year.")
        print("  Warrants shadow trading. Not capital.")
    elif lower > 0:
        print(
            f"  Net excess CI excludes zero, but only {positive_years} of "
            f"{len(years)} years are positive."
        )
        print("  Concentrated in time. Needs regime analysis before shadow.")
    else:
        print("  Net excess CI spans zero after costs.")
        print("  The AUC is real and the money is not. No further work warranted")
        print("  on this feature set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
