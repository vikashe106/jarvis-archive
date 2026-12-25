"""Can the regime permission table be validated with the data we have?

`jarvis/intelligence/permissions.py` stamps every regime-to-strategy-family
mapping `PRIOR`. Momentum in trends, mean-reversion in chop: conventional,
plausible, and unmeasured. Promoting any of it to `VALIDATED` requires what the
research rules demand of every regime claim -- a difference surviving
multiple-testing correction, a block-permutation placebo that does not reproduce
it, and two regimes each holding enough data to compare.

This asks the prior question, which is cheaper and more often decisive: **is
there enough data to answer at all?** A study run on a sample containing one
market regime will produce a number, and the number will be meaningless, and
nothing about the output will say so unless someone checks first.

Regimes are defined by trailing quantile, never by full-sample quantile. Calling
a period "high volatility" using a threshold computed over the whole sample uses
the future to label the past: a strategy could not have known in April that the
volatility it was seeing would rank high against the rest of the year.

The honest outcomes here are three, and two of them are negative:

  - not enough data in two regimes: the mappings stay PRIOR, and no amount of
    analysis changes that before the calendar does;
  - enough data, no difference surviving correction and placebo: the mappings
    stay PRIOR and the conventional belief has failed its first real test here;
  - enough data and a surviving difference: a candidate, needing out-of-sample
    confirmation before it is anything more.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.statistics.regime_conditional import (
    MIN_CREDIBLE_OBSERVATIONS,
    conditional_statistics,
    trailing_quantile_bins,
)

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PANEL = REPO / "data/panels/swing_panel.parquet"
BENCHMARK_BARS = REPO / "data/historical"


def daily_ic(panel: pd.DataFrame, feature: str, label: str) -> pd.DataFrame:
    """Per-date cross-sectional IC -- the quantity a regime claim is about."""
    rows = []
    for date, group in panel.groupby("date", sort=True):
        pair = group[[feature, label]].dropna()
        if len(pair) < 20 or pair[feature].nunique() < 5:
            continue
        rho = stats.spearmanr(pair[feature], pair[label]).statistic
        if np.isfinite(rho):
            rows.append({"date": date, "ic": float(rho)})
    return pd.DataFrame(rows)


def market_context(dates: list) -> pd.DataFrame:
    """Trailing market return and volatility, for defining the regime."""
    from jarvis.storage.bars import BarRepository

    spy = BarRepository(BENCHMARK_BARS).read("SPY", adjustment="split")
    spy = spy[["date", "adj_close"]].copy()
    spy["ret"] = spy["adj_close"].pct_change()
    spy["trend_20d"] = spy["adj_close"] / spy["adj_close"].shift(20) - 1.0
    spy["vol_20d"] = spy["ret"].rolling(20).std()
    return spy[spy["date"].isin(set(dates))].reset_index(drop=True)


def report(name: str, ic: np.ndarray, labels: np.ndarray) -> bool:
    """Print a conditional analysis. Returns whether it was even assessable."""
    print(f"\n{'-' * 74}")
    print(f"CONDITIONING ON {name}")
    print("-" * 74)

    counts = pd.Series(labels).value_counts()
    usable = counts[counts.index != "insufficient_history"]
    credible = usable[usable >= MIN_CREDIBLE_OBSERVATIONS]

    for label, count in counts.items():
        flag = "" if count >= MIN_CREDIBLE_OBSERVATIONS else "  (below floor)"
        print(f"  {label!s:<24}{count:>6} dates{flag}")

    if len(credible) < 2:
        print(
            f"\n  NOT ASSESSABLE: {len(credible)} regime(s) clear the "
            f"{MIN_CREDIBLE_OBSERVATIONS}-observation floor. A comparison needs "
            "two.\n  No amount of analysis changes this before the calendar does."
        )
        return False

    result = conditional_statistics(ic, labels, correction="holm")
    print()
    print(f"  unconditional mean IC {result.unconditional.mean:+.4f} "
          f"over {result.unconditional.n_observations} dates")
    for label, stat in sorted(result.per_regime.items()):
        print(f"    {label:<22}{stat.mean:+.4f}  n={stat.n_observations:<5}"
              f"{'' if stat.is_credible else '  (below floor)'}")

    if result.comparisons:
        print("\n  pairwise differences (Holm-corrected):")
        for comparison in result.comparisons:
            mark = "SURVIVES" if getattr(comparison, "significant", False) else ""
            print(f"    {comparison.left:<14} vs {comparison.right:<14}"
                  f"{comparison.difference:+.4f}  p={comparison.p_value:.4f}  {mark}")

    placebo = result.placebo_p_value
    if placebo is not None:
        print(f"\n  block-permutation placebo p = {placebo:.4f}")
        if placebo > 0.05:
            print("    Randomly rotated labels separate the data about as well as")
            print("    the real ones, so the regime split has discovered nothing.")
    for note in result.notes:
        print(f"  note: {note}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", default="slope_ma_200")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--panel", default=str(DEFAULT_PANEL))
    args = parser.parse_args()

    label = f"excess_ret_{args.horizon}d"
    panel_path = Path(args.panel)
    # Column-selective: a ten-year panel is several gigabytes and this
    # reads a handful of columns from it.
    panel = pd.read_parquet(
        panel_path, columns=["date", "symbol", args.feature, label]
    )

    print("CAN THE REGIME PRIORS BE VALIDATED?")
    print("=" * 74)
    print(f"feature {args.feature}, label {label}")
    print("Regimes are trailing-quantile, never full-sample: labelling a period")
    print("'high volatility' with a whole-sample threshold uses the future to")
    print("describe the past.")

    frame = daily_ic(panel, args.feature, label)
    if frame.empty:
        print("\nno usable IC series")
        return 1

    context = market_context(frame["date"].tolist())
    merged = frame.merge(context, on="date", how="inner").dropna(
        subset=["trend_20d", "vol_20d"]
    )
    print(f"\n{len(merged)} dates with both an IC and market context")
    print(f"span {merged['date'].min()} to {merged['date'].max()}")

    ic = merged["ic"].to_numpy(dtype="float64")
    assessable = []
    for name, column, labels in (
        ("MARKET TREND (20d)", "trend_20d", ("downtrend", "flat", "uptrend")),
        ("MARKET VOLATILITY (20d)", "vol_20d", ("calm", "normal", "turbulent")),
    ):
        bins = trailing_quantile_bins(
            merged[column].to_numpy(dtype="float64"),
            n_bins=3,
            min_history=min(250, len(merged) // 3),
            labels=labels,
        )
        assessable.append(report(name, ic, bins))

    print("\n" + "=" * 74)
    if not any(assessable):
        print("NOT ASSESSABLE on either conditioning variable.")
        print()
        print("The permission table in jarvis/intelligence/permissions.py stays")
        print("stamped PRIOR, and the test asserting that is doing real work: no")
        print("strategy may be promoted on the strength of a regime interaction")
        print("that has only ever been assumed, and with this sample none of them")
        print("can be anything else. The constraint is the calendar. A 2.4-year")
        print("window that contains no bear market cannot say what a signal does")
        print("in one, and running the analysis anyway would produce a number")
        print("that looks like an answer.")
    else:
        print("At least one conditioning variable was assessable; read the")
        print("placebo line before believing any difference above it. A")
        print("monotonic ordering across three buckets is what noise looks like")
        print("when you sort it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
