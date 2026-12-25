"""Three overlays, pre-registered, tested against the full ladder.

Extends the one rule that survived the timing study and tries two mechanisms
that are not trend filters at all.

**SMA200 with a bond leg.** The surviving rule parks in cash when it exits, and
cash earned 2.5%/yr. Parking in intermediate treasuries instead might give it a
return claim to sit beside its drawdown claim. Runs from 2002 because that is
IEF's inception, which costs the dot-com bust -- a real limitation, stated
rather than hidden, and the reason the cash version remains the primary result.

**Volatility targeting.** Scale exposure by target over trailing realised
volatility, capped at 1.0 because this account cannot borrow. That cap removes
the leverage doing the work in Moreira and Muir (2017), so this is a weaker
rule than the published one by construction.

**The election cycle.** The operator's own hypothesis. Eight congressional
cycles is eight effective observations however many daily bars they contain,
and the pre-registered prediction says so before the numbers arrive.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.research.benchmarks import (
    DEFAULT_ROUND_TRIP_BPS,
    apply_costs,
    block_permutation_drawdown,
    evaluate,
    max_drawdown,
)
from jarvis.research.hypothesis_registry import HypothesisRegistry
from jarvis.statistics.significance import mean_significance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_index_timing import (
    cash_daily_returns,
    month_end_mask,
    total_return_series,
)


def sma200_weights(spy: pd.Series, decide: pd.Series) -> pd.Series:
    """1.0 when SPY closed above its 200-day average at the last month end."""
    sma = spy.rolling(200).mean()
    return (spy > sma).astype("float64").where(decide).ffill().shift(1)


def report(name: str, weights: pd.DataFrame, returns: pd.DataFrame,
           bench: dict[str, pd.Series], cost_bps: float,
           risky_col: str = "SPY", defensive_col: str = "CASH") -> dict:
    weights = weights.dropna(how="any")
    idx = weights.index
    net, turnover, drag = apply_costs(
        weights, returns.loc[idx], round_trip_bps=cost_bps
    )
    # Exposure to the *risky* asset, not to everything that is not cash. For a
    # rule that switches between equities and bonds the total is always 1.0, and
    # the drawdown placebo is documented as meaningless on a constant weight --
    # it would compare return orderings rather than isolate timing.
    exposure = weights[risky_col]
    result = evaluate(
        name, net, {k: v.loc[idx] for k, v in bench.items()},
        time_in_market=float(exposure.mean()),
        turnover_per_year=turnover, cost_drag_annual=drag,
        holding_periods=21,
    )
    print(result.render())

    _, placebo_dd, dd_pct = block_permutation_drawdown(
        exposure, returns.loc[idx, risky_col], returns.loc[idx, defensive_col]
    )
    spy_dd = max_drawdown(returns.loc[idx, "SPY"])
    improvement = 1 - result.max_drawdown / spy_dd if spy_dd else 0.0
    print(
        f"    drawdown {result.max_drawdown:>7.2%} vs SPY {spy_dd:>7.2%}"
        f"  improvement {improvement:>6.1%}"
        f"  placebo median {placebo_dd:>7.2%} -> actual at p{dd_pct:.0%}"
    )
    cmp = result.comparison("SPY")
    return {
        "annual": result.annual_return, "sharpe": result.sharpe,
        "max_dd": result.max_drawdown, "dd_improvement": improvement,
        "dd_placebo_percentile": dd_pct, "turnover": turnover,
        "cost_drag": drag, "excess_vs_spy": cmp.excess_annual if cmp else None,
        "p": cmp.p_value if cmp else None, "years": result.n_years,
        "start": str(idx.min().date()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cost-bps", type=float, default=DEFAULT_ROUND_TRIP_BPS)
    ap.add_argument("--target-vol", type=float, default=0.12)
    args = ap.parse_args()

    prices = {t: total_return_series(t) for t in ("SPY", "IEF")}
    index = prices["SPY"].index
    spy = prices["SPY"]
    returns = pd.DataFrame({"SPY": spy.pct_change()}, index=index)
    returns["IEF"] = prices["IEF"].reindex(index).pct_change()
    returns["CASH"] = cash_daily_returns(index)
    returns = returns.fillna(0.0)
    decide = month_end_mask(index)

    bench = {"SPY": returns["SPY"], "cash": returns["CASH"],
             "60/40": 0.6 * returns["SPY"] + 0.4 * returns["IEF"]}
    outcomes: dict[str, dict] = {}

    # -- 1. SMA200 with a bond leg ---------------------------------------
    print("=" * 74)
    print("1. SMA200 WITH A DEFENSIVE LEG")
    print("=" * 74)
    w = sma200_weights(spy, decide)
    bond_start = prices["IEF"].dropna().index.min()

    cash_version = pd.DataFrame({"SPY": w, "CASH": 1.0 - w}, index=index)
    common = index[index >= bond_start]
    print("baseline, cash leg, restricted to the bond sample for comparability:")
    outcomes["SMA200_cash_2002"] = report(
        "SMA200 + cash", cash_version.loc[common], returns, bench, args.cost_bps
    )

    print("\nwith IEF as the defensive leg:")
    bond_version = pd.DataFrame({"SPY": w, "IEF": 1.0 - w, "CASH": 0.0}, index=index)
    outcomes["SMA200_bonds"] = report(
        "SMA200 + IEF", bond_version.loc[common], returns, bench, args.cost_bps,
        defensive_col="IEF",
    )

    # -- 2. volatility targeting -------------------------------------------
    print("\n" + "=" * 74)
    print(f"2. VOLATILITY TARGETING (target {args.target_vol:.0%}, capped at 1.0)")
    print("=" * 74)
    realised = returns["SPY"].rolling(60).std() * np.sqrt(252)
    scaled = (args.target_vol / realised).clip(upper=1.0)
    vw = scaled.where(decide).ffill().shift(1)
    vol_version = pd.DataFrame({"SPY": vw, "CASH": 1.0 - vw}, index=index)
    outcomes["VolTarget"] = report(
        "VolTarget", vol_version, returns, bench, args.cost_bps
    )

    print("\ncombined with the trend filter:")
    both = (vw * w).clip(0.0, 1.0)
    combo = pd.DataFrame({"SPY": both, "CASH": 1.0 - both}, index=index)
    outcomes["SMA200_x_VolTarget"] = report(
        "SMA200 x VolTarget", combo, returns, bench, args.cost_bps
    )

    # -- 3. the election cycle ---------------------------------------------
    print("\n" + "=" * 74)
    print("3. CONGRESSIONAL ELECTION CYCLE")
    print("=" * 74)
    years = pd.Series(index, index=index).dt.year
    # US congressional elections: even years, first Tuesday after the first
    # Monday in November. Month granularity is enough for a seasonal claim.
    is_midterm_year = (years % 4 == 2)
    is_election_year = (years % 2 == 0)
    month = pd.Series(index, index=index).dt.month

    buckets = {
        "12m before midterm": is_midterm_year & (month <= 10),
        "12m after midterm": (
            (is_midterm_year & (month >= 11))
            | ((years % 4 == 3) & (month <= 10))
        ),
        "presidential election yr": is_election_year & ~is_midterm_year,
        "all other": ~is_election_year,
    }
    daily = returns["SPY"]
    print(f"  {'window':<26} {'ann. return':>12} {'t':>7} {'days':>7} {'cycles':>7}")
    cycle_stats = {}
    for label, mask in buckets.items():
        sub = daily[mask]
        if len(sub) < 100:
            continue
        res = mean_significance(sub.to_numpy(), holding_periods=1)
        annual = (1 + sub.mean()) ** 252 - 1
        cycles = len(set(years[mask] // 2))
        cycle_stats[label] = {"annual": annual, "t": res.t_statistic,
                              "p": res.p_value, "days": len(sub), "cycles": cycles}
        print(
            f"  {label:<26} {annual:>11.2%} {res.t_statistic:>7.2f}"
            f" {len(sub):>7,} {cycles:>7}"
        )
    print(
        "\n  The days column is not the sample size. Eight cycles is eight"
        "\n  effective observations, which is why no p-value here can clear"
        "\n  the corrected bar."
    )
    outcomes["election_cycle"] = cycle_stats

    # -- verdict ------------------------------------------------------------
    registry = HypothesisRegistry(Path("hypothesis_registry.jsonl"))
    bar = registry.required_evidence()
    print("\n" + "=" * 74)
    print("VERDICT")
    print("=" * 74)
    print(bar.render())
    print()
    for name in ("SMA200_cash_2002", "SMA200_bonds", "VolTarget", "SMA200_x_VolTarget"):
        o = outcomes[name]
        beats = (o["excess_vs_spy"] or 0) > 0
        sig = (o["p"] or 1) < bar.bonferroni_alpha
        dd_ok = o["dd_improvement"] >= 0.20 and o["dd_placebo_percentile"] >= 0.95
        verdict = ("PASSES" if beats and sig else
                   "risk-adjusted case survives" if dd_ok else
                   "beats SPY but not significantly" if beats else "FAILS")
        print(
            f"  {name:<20} excess {o['excess_vs_spy']:>+7.2%}  p={o['p']:.4f}"
            f"  ddImp {o['dd_improvement']:>6.1%}  ddPlacebo p{o['dd_placebo_percentile']:.0%}"
            f"  -> {verdict}"
        )

    Path("data/panels/overlay_results.json").write_text(
        json.dumps(outcomes, indent=2, default=str), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
