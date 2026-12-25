"""Three published index-timing rules, tested against the full ladder.

Pre-registered in `hypothesis_registry.jsonl` before any of them was run, with
the predictions written down. All three are published rules with parameters
fixed by their authors, not parameters I chose after looking:

- **SMA200** (Faber 2007): hold SPY while its close is above its 200-day
  average, otherwise hold cash.
- **Absolute momentum** (Moskowitz, Ooi and Pedersen 2012): hold SPY while its
  trailing twelve-month return is positive, otherwise cash.
- **Dual momentum** (Antonacci 2014): hold whichever of SPY or QQQ has the
  higher trailing twelve-month return, but only while that return is positive,
  otherwise the defensive leg.

Why this family at all. Every previous rejection was a cross-sectional stock
picker, and an equal-weight long-only book of that kind gives up about 6%/yr to
a cap-weighted index before any signal fires -- measured, ledger entry 40. A
timing rule holds the index rather than fighting it, and trades a handful of
times a year rather than fifty, which matters because the same 21.6bps round
trip costs 10.8%/yr at a five-day holding period and 2.7%/yr at twenty days.

Three things this does that a naive backtest does not:

**Cash earns the T-bill.** A rule sitting out of the market in 1995 earned about
5%, and scoring that as zero would penalise every timing rule for the entire
first decade. FRED's DTB3 supplies the real rate.

**Decisions are month-end and positions are lagged.** The signal uses data
through the close of day t and the position is held from day t+1, so no rule
trades on information it did not have.

**The placebo keeps the trading pattern and destroys the timing.** Block
permutation shuffles the return history while preserving the weight path, so a
rule that does as well on shuffled data is not timing anything.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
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
    block_permutation_placebo,
    evaluate,
    max_drawdown,
)
from jarvis.research.hypothesis_registry import HypothesisRegistry
from jarvis.storage.bars import total_return_adjust

BARS = Path("data/historical/index_long")
CASH_CACHE = Path("data/reference/tbill_3m.json")


def total_return_series(ticker: str) -> pd.Series:
    frame = pd.read_parquet(BARS / f"{ticker}.parquet").sort_values("date")
    adjusted = total_return_adjust(frame)
    adjusted.index = pd.to_datetime(frame["date"]).to_numpy()
    adjusted = adjusted.replace([np.inf, -np.inf], np.nan).dropna()
    return adjusted


def cash_daily_returns(index: pd.DatetimeIndex) -> pd.Series:
    """Daily return on 3-month T-bills, from FRED, cached."""
    if CASH_CACHE.exists():
        raw = json.loads(CASH_CACHE.read_text(encoding="utf-8"))
    else:
        from jarvis.config import get_settings
        from jarvis.providers.clients import FredClient

        async def go() -> list[tuple[str, float]]:
            client = FredClient(get_settings())
            try:
                rows = await client.get_observations("DTB3", start=dt.date(1990, 1, 1))
            finally:
                await client.aclose()
            return [(d.isoformat(), float(v)) for d, v in rows if v is not None]

        raw = asyncio.run(go())
        CASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        CASH_CACHE.write_text(json.dumps(raw), encoding="utf-8")

    series = pd.Series(
        {pd.Timestamp(d): v for d, v in raw}, dtype="float64"
    ).sort_index()
    # DTB3 is an annualised percentage on a 360-day discount basis. Daily
    # accrual over 252 trading days is close enough for a cost-scale comparison
    # and is vastly closer than assuming zero.
    daily = (series / 100.0) / 252.0
    return daily.reindex(index).ffill().fillna(0.0)


def month_end_mask(index: pd.DatetimeIndex) -> pd.Series:
    """True on the last trading day of each month."""
    month = pd.Series(index, index=index).dt.to_period("M")
    return month != month.shift(-1)


def hold_monthly(signal: pd.Series, decide: pd.Series) -> pd.Series:
    """Sample a daily signal at month ends and hold it until the next one."""
    sampled = signal.where(decide)
    return sampled.ffill()


def build_rules(prices: dict[str, pd.Series]) -> dict[str, pd.DataFrame]:
    """Weight frames, one column per asset, indexed by date.

    Every rule is lagged by one day at the end, so the position held on day t
    was decided using information available at the close of day t-1.
    """
    spy = prices["SPY"]
    index = spy.index
    decide = month_end_mask(index)
    rules: dict[str, pd.DataFrame] = {}

    # -- Faber 200-day moving average -----------------------------------
    sma = spy.rolling(200).mean()
    in_market = (spy > sma).astype("float64")
    weight = hold_monthly(in_market, decide)
    rules["SMA200"] = pd.DataFrame(
        {"SPY": weight, "CASH": 1.0 - weight}, index=index
    ).shift(1)

    # -- absolute twelve-month momentum ---------------------------------
    mom_spy = spy / spy.shift(252) - 1.0
    in_market = (mom_spy > 0).astype("float64")
    weight = hold_monthly(in_market, decide)
    rules["AbsMom12"] = pd.DataFrame(
        {"SPY": weight, "CASH": 1.0 - weight}, index=index
    ).shift(1)

    # -- dual momentum ----------------------------------------------------
    qqq = prices["QQQ"].reindex(index)
    mom_qqq = qqq / qqq.shift(252) - 1.0
    pick_qqq = (mom_qqq > mom_spy) & (mom_qqq > 0)
    pick_spy = (~pick_qqq) & (mom_spy > 0)
    frame = pd.DataFrame(
        {
            "SPY": pick_spy.astype("float64"),
            "QQQ": pick_qqq.astype("float64"),
        },
        index=index,
    )
    frame["CASH"] = 1.0 - frame[["SPY", "QQQ"]].sum(axis=1)
    sampled = frame.where(decide, other=np.nan).ffill()
    rules["DualMom"] = sampled.shift(1)

    return rules


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="1993-01-29")
    ap.add_argument("--cost-bps", type=float, default=DEFAULT_ROUND_TRIP_BPS)
    args = ap.parse_args()

    tickers = ["SPY", "QQQ", "IEF"]
    prices = {t: total_return_series(t) for t in tickers}
    index = prices["SPY"].index
    index = index[index >= pd.Timestamp(args.start)]
    for t in tickers:
        prices[t] = prices[t].reindex(index)

    returns = pd.DataFrame({t: prices[t].pct_change() for t in tickers}, index=index)
    returns["CASH"] = cash_daily_returns(index)
    returns = returns.fillna(0.0)

    print(f"{len(index):,} sessions, {index.min().date()} to {index.max().date()}")
    print(f"cash: 3-month T-bill, mean {returns['CASH'].mean() * 252:.2%}/yr")
    print(f"costs: {args.cost_bps}bps round trip on turnover\n")

    # -- the ladder -----------------------------------------------------
    bench_returns = {
        "SPY": returns["SPY"],
        "QQQ": returns["QQQ"],
        "cash": returns["CASH"],
        "60/40": 0.6 * returns["SPY"] + 0.4 * returns["IEF"],
    }

    print("=" * 74)
    print("BENCHMARKS (what the account can hold without any rule)")
    print("=" * 74)
    for name, series in bench_returns.items():
        others = {k: v for k, v in bench_returns.items() if k != name}
        result = evaluate(
            name, series, others, time_in_market=1.0, holding_periods=21
        )
        print(result.render())
        print()

    rules = build_rules(prices)
    registry = HypothesisRegistry(Path("hypothesis_registry.jsonl"))
    bar = registry.required_evidence()

    print("=" * 74)
    print("TIMING RULES")
    print("=" * 74)
    outcomes: dict[str, dict] = {}
    for name, weights in rules.items():
        weights = weights.reindex(index).dropna(how="all").fillna(0.0)
        usable = weights.index[weights.abs().sum(axis=1) > 0]
        if len(usable) < 500:
            continue
        weights = weights.loc[usable]
        net, turnover, drag = apply_costs(
            weights, returns.loc[usable], round_trip_bps=args.cost_bps
        )
        invested = float(
            weights.drop(columns=["CASH"], errors="ignore").sum(axis=1).mean()
        )
        result = evaluate(
            name,
            net,
            {k: v.loc[usable] for k, v in bench_returns.items()},
            time_in_market=invested,
            turnover_per_year=turnover,
            cost_drag_annual=drag,
            holding_periods=21,
        )
        print(result.render())

        risky = weights.drop(columns=["CASH"], errors="ignore").sum(axis=1)
        placebo_mean, percentile = block_permutation_placebo(
            risky, returns.loc[usable, "SPY"]
        )
        print(
            f"    placebo: shuffled history returns {placebo_mean:>+7.2%}/yr; "
            f"actual sits at the {percentile:.0%} percentile"
        )

        # The claim that survives is about drawdown, so the placebo has to be
        # about drawdown too. Being out of the market reduces it mechanically.
        actual_dd, placebo_dd, dd_pct = block_permutation_drawdown(
            risky, returns.loc[usable, "SPY"], returns.loc[usable, "CASH"]
        )
        print(
            f"    drawdown placebo: random timing with the same exposure gives "
            f"{placebo_dd:>7.2%}; actual {actual_dd:>7.2%} at the {dd_pct:.0%} percentile"
        )

        spy_cmp = result.comparison("SPY")
        spy_dd = max_drawdown(returns.loc[usable, "SPY"])
        print(
            f"    drawdown: rule {result.max_drawdown:>7.2%} vs SPY {spy_dd:>7.2%}"
            f"   improvement {1 - result.max_drawdown / spy_dd:>6.1%}"
        )
        print()
        outcomes[name] = {
            "annual": result.annual_return,
            "sharpe": result.sharpe,
            "max_dd": result.max_drawdown,
            "spy_dd": spy_dd,
            "dd_improvement": 1 - result.max_drawdown / spy_dd,
            "excess_vs_spy": spy_cmp.excess_annual if spy_cmp else None,
            "t": spy_cmp.t_statistic if spy_cmp else None,
            "p": spy_cmp.p_value if spy_cmp else None,
            "turnover": turnover,
            "cost_drag": drag,
            "time_in_market": invested,
            "placebo_percentile": percentile,
            "drawdown_placebo_percentile": dd_pct,
            "drawdown_placebo_median": placebo_dd,
            "start": str(usable.min().date()),
        }

    # -- split-half -------------------------------------------------------
    print("=" * 74)
    print("SPLIT-HALF (excess over SPY, annualised, in each half)")
    print("=" * 74)
    midpoint = index[len(index) // 2]
    for name, weights in rules.items():
        weights = weights.reindex(index).fillna(0.0)
        row = []
        for label, mask in (
            (f"to {midpoint.date()}", index <= midpoint),
            (f"from {midpoint.date()}", index > midpoint),
        ):
            sub = weights.loc[mask]
            if sub.abs().sum(axis=1).sum() == 0:
                row.append(f"{label}:      n/a")
                continue
            net, _, _ = apply_costs(
                sub, returns.loc[mask], round_trip_bps=args.cost_bps
            )
            res = evaluate(name, net, {"SPY": returns.loc[mask, "SPY"]},
                           holding_periods=21)
            cmp = res.comparison("SPY")
            row.append(f"{label}: {cmp.excess_annual:>+7.2%}" if cmp else f"{label}: n/a")
        print(f"  {name:<10} " + "   ".join(row))

    print("\n" + "=" * 74)
    print("VERDICT AGAINST THE PRE-REGISTERED BAR")
    print("=" * 74)
    print(bar.render())
    print()
    for name, o in outcomes.items():
        beats_return = (o["excess_vs_spy"] or 0) > 0
        significant = (o["p"] or 1.0) < bar.bonferroni_alpha
        dd_ok = o["dd_improvement"] >= 0.20
        placebo_ok = o["placebo_percentile"] >= 0.95
        dd_placebo_ok = o["drawdown_placebo_percentile"] >= 0.95
        verdict = (
            "PASSES" if (beats_return and significant and placebo_ok)
            else "risk-adjusted case SURVIVES placebo" if (dd_ok and dd_placebo_ok)
            else "drawdown gain is mechanical, not timing" if dd_ok
            else "FAILS"
        )
        print(
            f"  {name:<10} excess {o['excess_vs_spy']:>+7.2%}  p={o['p']:.4f} "
            f"(needs <{bar.bonferroni_alpha:.5f})  ddImp {o['dd_improvement']:>6.1%} "
            f" ddPlacebo p{o['drawdown_placebo_percentile']:.0%}   -> {verdict}"
        )

    Path("data/panels").mkdir(parents=True, exist_ok=True)
    Path("data/panels/index_timing_results.json").write_text(
        json.dumps(outcomes, indent=2, default=str), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
