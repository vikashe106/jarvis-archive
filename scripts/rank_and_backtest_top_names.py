"""Rank the universe by the trend composite, and show what that rank was worth.

The operator asked for a ranked list with scores and an explanation of why the
top names have high upside. The first half is a computation and is produced
here. The second half cannot be written honestly, so it is replaced by the
question it should have been: what happened, historically, to the names this
score ranked at the top?

That is answerable from the ten-year panel and it is a better answer than a
narrative, because a narrative about why a stock will rise can be written for
any stock and costs nothing to be wrong about.

Two things the score is, precisely:

- `dist_ma_N_atr` is how far the price sits above its N-day average, measured in
  units of its own volatility. A high value means the name has *already* moved.
- `slope_ma_N` and `ma_stack` describe whether those averages are rising and
  correctly ordered.

So the composite measures how extended and how cleanly trending a name is right
now. It is a description of the past. Whether that predicts the future is an
empirical question, and it has been measured: -4.3bps per five days, t=-0.65,
with all six features individually negative at that horizon.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.risk.beta import beta_store
from jarvis.statistics.significance import mean_significance

FEATURES = (
    "dist_ma_20_atr", "dist_ma_50_atr", "dist_ma_100_atr",
    "slope_ma_20", "slope_ma_50", "ma_stack",
)
HORIZONS = ("fwd_ret_5d", "fwd_ret_10d", "fwd_ret_20d")


def zscore_by_date(frame: pd.DataFrame) -> pd.Series:
    parts = []
    for f in FEATURES:
        g = frame.groupby("date")[f]
        sd = g.transform("std")
        parts.append(((frame[f] - g.transform("mean")) / sd.where(sd > 0)).astype("float32"))
    return pd.concat(parts, axis=1).mean(axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    cols = ["symbol", "date", *FEATURES, *HORIZONS]
    panel = pd.read_parquet("data/panels/swing_panel_10y.parquet", columns=cols)
    panel = panel.dropna(subset=list(FEATURES))

    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    uni = pd.read_parquet(snapshots[-1])
    universe = {str(s).strip().upper() for s in uni.loc[uni["passed"], "symbol"].dropna()}
    panel = panel[panel["symbol"].isin(universe)]

    panel["score"] = zscore_by_date(panel)
    panel = panel.dropna(subset=["score"])
    panel["rank"] = panel.groupby("date")["score"].rank(ascending=False, method="first")

    # -- the list that was asked for -------------------------------------
    latest_date = panel["date"].max()
    latest = panel[panel["date"] == latest_date].nlargest(args.top, "score")
    betas = beta_store()

    print("=" * 78)
    print(f"RANKED BY TREND COMPOSITE, as of {latest_date}")
    print("=" * 78)
    print(f"  {'#':>3} {'sym':<7}{'score':>7}{'beta':>7}  {'what drives the score':<44}")
    for i, r in enumerate(latest.itertuples(index=False), 1):
        est = betas.get(r.symbol)
        b = f"{est.beta:.2f}" if est else "n/a"
        # Which features contribute most, in plain terms.
        drivers = []
        if r.dist_ma_20_atr > 2:
            drivers.append(f"{r.dist_ma_20_atr:.1f} ATR above its 20d")
        elif r.dist_ma_20_atr > 0:
            drivers.append(f"{r.dist_ma_20_atr:.1f} ATR above 20d")
        if r.ma_stack >= 1:
            drivers.append("averages stacked")
        if r.slope_ma_50 > 0:
            drivers.append("50d rising")
        print(
            f"  {i:>3} {r.symbol:<7}{r.score:>7.2f}{b:>7}  "
            f"{', '.join(drivers)[:44]:<44}"
        )

    print(
        "\n  Every one of those descriptions is about the past. 'Extended above"
        "\n  its moving average' is what the score measures, not a forecast."
    )

    # -- what that rank was historically worth ----------------------------
    print("\n" + "=" * 78)
    print(f"WHAT HAPPENED TO TOP-{args.top} NAMES, TEN YEARS OF HISTORY")
    print("=" * 78)
    top_hist = panel[panel["rank"] <= args.top]
    print(f"  {len(top_hist):,} name-days where this score ranked a name in the top "
          f"{args.top}\n")

    print(f"  {'horizon':>8}{'mean':>9}{'median':>9}{'p10':>9}{'p90':>9}"
          f"{'% up':>8}{'vs universe':>13}{'t':>7}")
    for h in HORIZONS:
        sub = top_hist.dropna(subset=[h])
        allnames = panel.dropna(subset=[h])
        if len(sub) < 500:
            continue
        by_day_top = sub.groupby("date")[h].mean()
        by_day_all = allnames.groupby("date")[h].mean()
        diff = (by_day_top - by_day_all).dropna()
        hp = int(h.split("_")[-1].rstrip("d"))
        res = mean_significance(diff.to_numpy(), holding_periods=hp)
        print(
            f"  {h.replace('fwd_ret_',''):>8}"
            f"{sub[h].mean()*100:>8.2f}%{sub[h].median()*100:>8.2f}%"
            f"{np.percentile(sub[h],10)*100:>8.2f}%{np.percentile(sub[h],90)*100:>8.2f}%"
            f"{(sub[h]>0).mean()*100:>7.1f}%"
            f"{diff.mean()*100:>12.2f}%{res.t_statistic:>7.2f}"
        )

    print(
        "\n  The 'vs universe' column is the one that matters: it is what the"
        "\n  ranking added over picking at random from the same universe on the"
        "\n  same day. The p10 and p90 columns are the actual spread of outcomes."
    )

    # -- the thing that looks like upside ---------------------------------
    print("\n" + "=" * 78)
    print("WHERE THE APPEARANCE OF UPSIDE COMES FROM")
    print("=" * 78)
    sub = top_hist.dropna(subset=["fwd_ret_20d"])
    allnames = panel.dropna(subset=["fwd_ret_20d"])
    print(f"  top-{args.top} names, 20 sessions:")
    print(f"    best 1% of outcomes:  {np.percentile(sub['fwd_ret_20d'],99)*100:>7.1f}%")
    print(f"    worst 1% of outcomes: {np.percentile(sub['fwd_ret_20d'],1)*100:>7.1f}%")
    print(f"    standard deviation:   {sub['fwd_ret_20d'].std()*100:>7.1f}%")
    print("  the whole universe, same horizon:")
    print(f"    best 1%:              {np.percentile(allnames['fwd_ret_20d'],99)*100:>7.1f}%")
    print(f"    worst 1%:             {np.percentile(allnames['fwd_ret_20d'],1)*100:>7.1f}%")
    print(f"    standard deviation:   {allnames['fwd_ret_20d'].std()*100:>7.1f}%")
    print(
        "\n  A wider distribution is not a higher expectation. If the top names"
        "\n  swing harder in both directions, the big winners are visible and"
        "\n  memorable and the mean is unchanged. That is what 'high upside'"
        "\n  usually describes."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
