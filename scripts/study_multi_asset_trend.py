"""Multi-asset trend, and the benchmark question it forces.

The last genuinely different construction available with data on hand. Every
previous test held equities and decided when; this holds several uncorrelated
assets and decides which. Faber's Global Tactical Asset Allocation: apply the
same 200-day filter to each of a handful of asset classes, hold equal weight
among those trending up, and sit in cash for the rest.

The power analysis is what makes this worth doing carefully rather than
enthusiastically. A detection floor of 4%/yr at 6% tracking error means a
strategy holding bonds and gold -- which deviates from SPY by far more than
that -- cannot prove a return claim against SPY at any plausible effect size.
So the return comparison is reported and is not the test. The test is whether
it beats a *balanced* benchmark on risk-adjusted terms, because 60/40 is what
an investor holding bonds and gold is actually choosing between.

Registered before running, with the prediction written down.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from study_index_timing import (
    cash_daily_returns,
    month_end_mask,
    total_return_series,
)

from jarvis.research.benchmarks import (
    DEFAULT_ROUND_TRIP_BPS,
    apply_costs,
    block_permutation_drawdown,
    evaluate,
    max_drawdown,
)
from jarvis.research.hypothesis_registry import HypothesisRegistry

ASSETS = ("SPY", "QQQ", "IWM", "IEF", "TLT", "GLD")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cost-bps", type=float, default=DEFAULT_ROUND_TRIP_BPS)
    args = ap.parse_args()

    prices = {t: total_return_series(t) for t in ASSETS}
    # The common window: every asset must exist, so GLD's 2004 inception sets it.
    start = max(p.dropna().index.min() for p in prices.values())
    index = prices["SPY"].index
    index = index[index >= start]
    for t in ASSETS:
        prices[t] = prices[t].reindex(index)

    returns = pd.DataFrame({t: prices[t].pct_change() for t in ASSETS}, index=index)
    returns["CASH"] = cash_daily_returns(index)
    returns = returns.fillna(0.0)
    decide = month_end_mask(index)

    print(f"{len(index):,} sessions, {index.min().date()} to {index.max().date()}")
    print(f"assets: {', '.join(ASSETS)}\n")

    # -- the rule -----------------------------------------------------------
    # Each asset above its own 200-day average gets an equal share of the book;
    # the rest of the book sits in cash. Nothing is levered and nothing is
    # shorted, so a month with no asset trending is a month fully in cash.
    signals = {}
    for t in ASSETS:
        sma = prices[t].rolling(200).mean()
        signals[t] = (prices[t] > sma).astype("float64")
    signal_frame = pd.DataFrame(signals, index=index).where(decide).ffill()

    share = 1.0 / len(ASSETS)
    weights = (signal_frame * share).shift(1)
    weights["CASH"] = 1.0 - weights[list(ASSETS)].sum(axis=1)
    weights = weights.dropna()

    idx = weights.index
    net, turnover, drag = apply_costs(weights, returns.loc[idx], round_trip_bps=args.cost_bps)

    equal_weight_hold = returns.loc[idx, list(ASSETS)].mean(axis=1)
    bench = {
        "SPY": returns.loc[idx, "SPY"],
        "60/40": 0.6 * returns.loc[idx, "SPY"] + 0.4 * returns.loc[idx, "IEF"],
        "equal-wt hold": equal_weight_hold,
        "cash": returns.loc[idx, "CASH"],
    }

    exposure = weights[list(ASSETS)].sum(axis=1)
    result = evaluate(
        "GTAA (6-asset trend)", net, bench,
        time_in_market=float(exposure.mean()),
        turnover_per_year=turnover, cost_drag_annual=drag,
        holding_periods=21,
    )
    print("=" * 74)
    print(result.render())

    _, placebo_dd, dd_pct = block_permutation_drawdown(
        exposure, equal_weight_hold, returns.loc[idx, "CASH"]
    )
    spy_dd = max_drawdown(returns.loc[idx, "SPY"])
    bal_dd = max_drawdown(bench["60/40"])
    print(
        f"    drawdown {result.max_drawdown:>7.2%}"
        f"  vs SPY {spy_dd:>7.2%}  vs 60/40 {bal_dd:>7.2%}"
    )
    print(
        f"    exposure-matched placebo: median {placebo_dd:>7.2%},"
        f" actual at p{dd_pct:.0%}"
    )

    # Tracking error, because the power analysis makes it the deciding number.
    te = float((net - bench["SPY"]).std(ddof=1) * np.sqrt(252))
    te_bal = float((net - bench["60/40"]).std(ddof=1) * np.sqrt(252))
    print(f"\n    tracking error vs SPY   {te:>6.2%}/yr")
    print(f"    tracking error vs 60/40 {te_bal:>6.2%}/yr")
    print(
        "    At a 4%/yr floor for 6% tracking error, the floor scales roughly"
        f"\n    linearly: a return claim here would need about {0.04 * te / 0.06:.0%}/yr"
        " against SPY"
        f"\n    and about {0.04 * te_bal / 0.06:.0%}/yr against 60/40 to be provable."
    )

    print("\n" + "=" * 74)
    print("BENCHMARKS OVER THE SAME WINDOW")
    print("=" * 74)
    for name, series in bench.items():
        sub = evaluate(name, series, {}, holding_periods=21)
        print(
            f"  {name:<16} return {sub.annual_return:>7.2%}  vol {sub.annual_volatility:>6.2%}"
            f"  Sharpe {sub.sharpe:>5.2f}  maxDD {sub.max_drawdown:>7.2%}"
        )

    registry = HypothesisRegistry(Path("hypothesis_registry.jsonl"))
    bar = registry.required_evidence()
    print("\n" + "=" * 74)
    print("VERDICT")
    print("=" * 74)
    print(bar.render())
    out = {}
    for name in ("SPY", "60/40", "equal-wt hold"):
        c = result.comparison(name)
        if c:
            out[name] = {"excess": c.excess_annual, "t": c.t_statistic, "p": c.p_value}
            print(
                f"  vs {name:<16} {c.excess_annual:>+7.2%}/yr  t={c.t_statistic:>6.2f}"
                f"  p={c.p_value:.4f}  {'clears' if c.p_value < bar.bonferroni_alpha else 'does not clear'}"
            )
    print(
        f"\n  drawdown vs SPY improvement "
        f"{1 - result.max_drawdown / spy_dd:>6.1%}, placebo p{dd_pct:.0%}"
    )

    Path("data/panels/gtaa_results.json").write_text(
        json.dumps(
            {
                "annual": result.annual_return, "sharpe": result.sharpe,
                "max_dd": result.max_drawdown, "spy_dd": spy_dd, "balanced_dd": bal_dd,
                "placebo_percentile": dd_pct, "turnover": turnover,
                "cost_drag": drag, "tracking_error_spy": te,
                "tracking_error_balanced": te_bal, "comparisons": out,
                "start": str(idx.min().date()), "years": result.n_years,
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
