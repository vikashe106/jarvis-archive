"""Is the slow-trend result alpha, or is it momentum wearing a new label?

`evaluate_swing_features.py` found that the slow-trend features -- the 150, 200
and 300-day slope, ATR-distance and persistence -- rank the cross-section with a
positive information coefficient that survives Benjamini-Hochberg, and that a
long-only top decile keeps a positive edge after 21.6bps of measured costs. The
best cell is `slope_ma_200` at a 20-day horizon: +1.25% net, t = 2.36.

That is exactly the result this project has learned to distrust. The features
encode "this stock is in a long uptrend" and the sample is a 2.4-year period in
which the market rose. Momentum has already been replicated here, produced a
factor beta of 0.91-1.32, and delivered no alpha whatsoever. The excess-return
labels remove SPY, which is not the same as removing beta: a high-beta name
beats SPY in a rising market by construction.

So the portfolio is rebuilt as a daily return series and regressed on Fama-French
five factors plus momentum with Newey-West errors. If the alpha's confidence
interval spans zero, the ranking is exposure and not skill, and the correct
outcome is a rejection recorded in the ledger.

**On the cohort arithmetic.** A 20-day holding period rebalanced daily means
twenty overlapping cohorts are live at once. Their returns are *averaged*, not
summed. Summing them is a real bug this project has already shipped once, in the
momentum replication, where three overlapping cohorts produced an apparent
market beta of 2.85 -- which is what a 3x levered portfolio would have, and
nobody had levered anything.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.research.factor_model import FactorSet, attribute
from jarvis.statistics.significance import newey_west_variance

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PANEL = REPO / "data/panels/swing_panel.parquet"
FACTORS = REPO / "data/reference/fama_french_daily.parquet"
COST_PER_SIDE = 0.001087


def daily_returns(
    panel: pd.DataFrame, feature: str, horizon: int, decile: float, cost: bool
) -> tuple[list[dt.date], np.ndarray, dict[str, float]]:
    """Daily returns of a top-decile portfolio held `horizon` days.

    Rebalanced daily, so `horizon` cohorts are live at once and each holds
    1/horizon of the book. Cohort returns are AVERAGED. Summing them would
    report the returns of a `horizon`-times levered portfolio; that mistake once
    produced a market beta of 2.85 in this repository.

    Costs are charged to the cohort that traded, on the day it traded, at
    10.87bps per side -- so a 20-day holding pays entry and exit once each
    rather than every day.
    """
    panel = panel.sort_values("date")
    dates = sorted(panel["date"].unique())

    # Close-to-close return realised ON each date, from the panel's own close
    # column so the adjustment convention matches the features exactly.
    #
    # The alignment here is the whole ballgame. An earlier version recorded
    # P[i+1]/P[i] under date i, which regresses tomorrow's portfolio return on
    # today's factor return. It produced a market beta of -0.07 and an
    # R-squared of 0.010 for a long-only equity book -- impossible, and the
    # giveaway that the timing was wrong rather than the strategy remarkable.
    prices = panel.pivot_table(index="date", columns="symbol", values="close")
    realised = prices / prices.shift(1) - 1.0

    ranks = panel.pivot_table(index="date", columns="symbol", values=feature)

    holdings: list[tuple[int, pd.Index]] = []  # (days held, symbols)
    pending: pd.Index | None = None
    out_dates, out_returns = [], []
    turnover_days = 0

    for date in dates:
        # 1. Realise today's return on positions already held.
        if holdings and date in realised.index:
            today = realised.loc[date]
            per_cohort = [
                float(today.reindex(symbols).dropna().mean())
                for _, symbols in holdings
            ]
            per_cohort = [r for r in per_cohort if np.isfinite(r)]
            if per_cohort:
                out_dates.append(date)
                out_returns.append(float(np.mean(per_cohort)))

        # 2. Age the cohorts and retire the matured ones.
        holdings = [(age + 1, s) for age, s in holdings if age + 1 < horizon]

        # 3. Promote yesterday's selection. It first earns tomorrow, which is
        #    the one-session implementation lag the labels also assume: a signal
        #    formed at a close cannot be acted on at that close.
        if pending is not None:
            holdings.append((0, pending))
            pending = None

        # 4. Rank on today's close; this becomes a position tomorrow.
        if date in ranks.index:
            row = ranks.loc[date].dropna()
            if len(row) >= 50:
                k = max(int(len(row) * decile), 5)
                pending = row.sort_values(ascending=False).head(k).index
                turnover_days += 1

    returns = np.asarray(out_returns, dtype="float64")
    if cost and horizon > 0:
        # One cohort of the `horizon` live cohorts turns over each day, and it
        # pays both sides across its life, so the daily drag is 2c/horizon.
        returns = returns - (2.0 * COST_PER_SIDE / horizon)

    stats = {
        "days": float(len(returns)),
        "rebalances": float(turnover_days),
        "mean_daily": float(returns.mean()) if len(returns) else float("nan"),
    }
    return out_dates, returns, stats


def summarise(name: str, dates: list[dt.date], returns: np.ndarray) -> None:
    if len(returns) < 30:
        print(f"  {name}: too few days ({len(returns)})")
        return
    variance, _ = newey_west_variance(returns)
    se = float(np.sqrt(variance))
    mean = float(returns.mean())
    t = mean / se if se > 0 else float("nan")
    annual = mean * 252
    print(
        f"  {name:<28}{annual * 100:>8.2f}%/yr  daily t={t:>5.2f}  "
        f"days={len(returns)}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", default="slope_ma_200")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--decile", type=float, default=0.10)
    args = parser.parse_args()
    panel_path = Path(args.panel)

    # Column-selective: a ten-year panel is several gigabytes and this
    # reads a handful of columns from it.
    panel = pd.read_parquet(
        panel_path, columns=["date", "symbol", "close", args.feature]
    )
    factors = pd.read_parquet(FACTORS)
    factor_set = FactorSet(factors.set_index("date"))

    print(f"FACTOR ATTRIBUTION: {args.feature}, top {args.decile:.0%}, "
          f"{args.horizon}-day hold")
    print("=" * 78)

    dates, gross, stats = daily_returns(
        panel, args.feature, args.horizon, args.decile, cost=False
    )
    _, net, _ = daily_returns(
        panel, args.feature, args.horizon, args.decile, cost=True
    )
    print(f"\n{int(stats['rebalances'])} rebalances, {int(stats['days'])} return days\n")
    summarise("gross", dates, gross)
    summarise("net of 10.87bps/side", dates, net)

    for label, series in (("GROSS", gross), ("NET OF COSTS", net)):
        print("\n" + "-" * 78)
        print(f"{label}")
        print("-" * 78)
        result = attribute(series, dates, factor_set)
        print(result.render())

    print("\n" + "=" * 78)
    print("The question this answers is not 'did it make money'. It is whether")
    print("what it made is explained by exposures anyone can buy for a few basis")
    print("points in an index fund. If the alpha interval spans zero, the answer")
    print("is yes, and the ranking is beta with extra steps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
