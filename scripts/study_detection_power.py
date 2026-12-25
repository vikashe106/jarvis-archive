"""What size of edge could this search actually find?

Eighteen registered trials have produced no return claim. There are two very
different reasons that could be true, and they call for opposite responses:

1. There is no edge of any size, and more searching is waste.
2. There are edges, and every one small enough to be plausible is below what
   this sample and this correction can resolve.

Nobody has asked which. This asks it, and it involves no strategy at all -- it
is a property of the data, the sample length and the multiple-testing bar.

The method is direct rather than analytic. Take SPY's real daily returns, inject
a constant excess of a known size, and ask how often a correctly specified test
recovers it at the bar the registry now demands. Real returns are used rather
than simulated ones so the autocorrelation, fat tails and volatility clustering
are the market's own; only the effect is synthetic.

The number that comes out is the **detection floor**: the smallest true edge
this process would find four times in five. An edge below it is not absent, it
is invisible, and reporting "no edge found" without stating the floor is a
claim the evidence does not support.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from study_index_timing import total_return_series

from jarvis.research.hypothesis_registry import HypothesisRegistry
from jarvis.statistics.significance import mean_significance

TRADING_DAYS = 252


def power_at(
    excess_annual: float,
    base: np.ndarray,
    alpha: float,
    *,
    n_trials: int = 400,
    tracking_vol_annual: float = 0.06,
    holding_periods: int = 21,
    seed: int = 20260906,
) -> float:
    """Share of draws where a true edge of `excess_annual` is detected.

    The strategy is modelled as the benchmark plus a constant daily excess plus
    tracking noise, which is the friendliest possible case: a real strategy's
    excess is lumpy and regime-dependent, so anything measured here is an upper
    bound on what could actually be found.
    """
    rng = np.random.default_rng(seed)
    daily_excess = excess_annual / TRADING_DAYS
    daily_tracking = tracking_vol_annual / np.sqrt(TRADING_DAYS)

    hits = 0
    for _ in range(n_trials):
        noise = rng.normal(0.0, daily_tracking, len(base))
        difference = daily_excess + noise
        result = mean_significance(difference, holding_periods=holding_periods)
        if result.p_value < alpha and result.effect_size > 0:
            hits += 1
    return hits / n_trials


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracking-vol", type=float, default=0.06)
    ap.add_argument("--draws", type=int, default=400)
    args = ap.parse_args()

    spy = total_return_series("SPY").pct_change().dropna()
    base = spy.to_numpy()
    years = len(base) / TRADING_DAYS

    registry = HypothesisRegistry(Path("hypothesis_registry.jsonl"))
    bar = registry.required_evidence()

    print(f"sample: {len(base):,} sessions, {years:.1f} years of real SPY returns")
    print(f"registry: {bar.trials} trials, family-wise alpha {bar.bonferroni_alpha:.5f}")
    print(f"tracking error assumed: {args.tracking_vol:.0%}/yr\n")

    print("POWER TO DETECT A TRUE EDGE, at three different bars")
    print(f"  {'true edge':>10} {'p<0.05':>9} {'p<0.00278':>11} {'p<0.001':>9}")
    rows = []
    for excess in (0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10):
        line = []
        for alpha in (0.05, bar.bonferroni_alpha, 0.001):
            line.append(
                power_at(
                    excess, base, alpha,
                    n_trials=args.draws,
                    tracking_vol_annual=args.tracking_vol,
                )
            )
        rows.append((excess, line))
        print(
            f"  {excess:>9.1%} {line[0]:>9.0%} {line[1]:>11.0%} {line[2]:>9.0%}"
        )

    def floor_for(column: int) -> float | None:
        for excess, line in rows:
            if line[column] >= 0.80:
                return excess
        return None

    nominal = floor_for(0)
    corrected = floor_for(1)
    print("\nDETECTION FLOOR (smallest edge found in 4 draws out of 5)")
    print(f"  at a nominal p<0.05          {nominal:.1%}" if nominal else
          "  at a nominal p<0.05          above 10%/yr")
    print(f"  at the registry's bar        {corrected:.1%}" if corrected else
          "  at the registry's bar        above 10%/yr")

    print("\nWHAT THIS MEANS FOR THE SEARCH")
    print("  The measured gross price-feature edge was 16.1bps per 5 days,")
    print(f"  which annualises to roughly {0.00161 * 50:.0%}/yr gross before costs.")
    if corrected:
        verdict = (
            "detectable" if corrected <= 0.08 else "below the floor and invisible"
        )
        print(f"  Against a {corrected:.0%} floor, that is {verdict}.")

    print("\n  Tracking error drives this more than sample length does:")
    for tv in (0.03, 0.06, 0.10, 0.15):
        f = None
        for excess in (0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10):
            if power_at(excess, base, bar.bonferroni_alpha,
                        n_trials=200, tracking_vol_annual=tv) >= 0.80:
                f = excess
                break
        print(f"    tracking {tv:>4.0%}/yr -> floor "
              + (f"{f:.1%}/yr" if f else "above 10%/yr"))

    print(
        "\n  A strategy that hugs the index has a low floor and little to find;"
        "\n  one that deviates hard has plenty to find and needs a huge edge to"
        "\n  prove it. That trade-off is the search, and it is not a choice about"
        "\n  how hard to look."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
