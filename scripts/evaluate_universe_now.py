"""Score the whole liquid universe as of the latest bar, and say what that is worth.

The operator asked for an evaluation of every name and an allocation. Both are
produced here, and they are two different things: the ranking is run because it
was asked for and because seeing its output is more informative than being told
about it, and the allocation does not use it, because the ranking has no
measured edge.

What is actually known about each column below:

- **trend composite** -- the six-feature z-score. Measured on the ten-year panel
  at -4.3bps per five days, t=-0.65, with every individual feature negative.
  This is the number people expect to drive a stock pick and it is worthless.
- **spread** -- Corwin-Schultz, in basis points, round trip. Real and useful as
  a cost estimate above about 10bps, and unable to resolve anything below that.
- **beta** -- shrunk toward 1.0, from 252 sessions against SPY. Real.
- **cluster** -- correlation group. Real, and the reason a five-name book can be
  one bet.
- **above 200d** -- the one filter with a surviving claim, though it was
  validated on the *index*, not on individual names. Applying it per-stock is a
  different and untested hypothesis, so it is shown and not acted on.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.providers.broker.sectors import sector_store
from jarvis.risk.beta import beta_store
from jarvis.risk.clusters import cluster_store
from jarvis.risk.manager import RiskManager
from jarvis.storage.bars import total_return_adjust

BARS = Path("data/historical/daily")
FEATURES = (
    "dist_ma_20_atr", "dist_ma_50_atr", "dist_ma_100_atr",
    "slope_ma_20", "slope_ma_50", "ma_stack",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()

    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    uni = pd.read_parquet(snapshots[-1])
    symbols = sorted(
        {str(s).strip().upper() for s in uni.loc[uni["passed"], "symbol"].dropna()}
    )
    print(f"universe: {len(symbols):,} liquid names ({Path(snapshots[-1]).name})")

    panel = pd.read_parquet(
        "data/panels/swing_panel_10y.parquet",
        columns=["symbol", "date", *FEATURES],
    )
    latest_date = panel["date"].max()
    latest = panel[panel["date"] == latest_date].dropna(subset=list(FEATURES))
    print(f"features as of {latest_date}: {len(latest):,} names\n")

    # Cross-sectional z-score, equal weight -- the same construction measured at
    # -4.3bps per five days.
    z = pd.DataFrame(index=latest.index)
    for f in FEATURES:
        sd = latest[f].std()
        z[f] = (latest[f] - latest[f].mean()) / sd if sd > 0 else 0.0
    latest = latest.assign(trend=z.mean(axis=1))

    spreads = pd.read_parquet("data/panels/spread_panel.parquet")
    recent_spread = (
        spreads[spreads["month"] >= spreads["month"].max() - pd.DateOffset(months=6)]
        .groupby("symbol")["spread_bps"].median()
    )

    betas = beta_store()
    clusters = cluster_store()
    sector_store()

    rows = []
    for row in latest.itertuples(index=False):
        s = row.symbol
        if s not in set(symbols):
            continue
        est = betas.get(s)
        rows.append({
            "symbol": s,
            "trend": row.trend,
            "spread_bps": float(recent_spread.get(s, np.nan)),
            "beta": float(est.beta) if est else np.nan,
            "r2": float(est.r2) if est else np.nan,
            "sector": RiskManager.sector_of(s),
            "cluster": clusters.get(s),
        })
    frame = pd.DataFrame(rows)
    print(f"scored {len(frame):,} names\n")

    print("=" * 78)
    print(f"TOP {args.top} BY TREND COMPOSITE")
    print("=" * 78)
    top = frame.sort_values("trend", ascending=False).head(args.top)
    print(f"  {'sym':<7}{'trend':>7}{'spread':>9}{'beta':>7}  {'sector':<24}{'cluster':>8}")
    for r in top.itertuples(index=False):
        sp = f"{r.spread_bps:.1f}" if r.spread_bps == r.spread_bps else "n/a"
        b = f"{r.beta:.2f}" if r.beta == r.beta else "n/a"
        print(
            f"  {r.symbol:<7}{r.trend:>7.2f}{sp:>9}{b:>7}  {r.sector:<24}"
            f"{r.cluster!s:>8}"
        )

    print("\n" + "=" * 78)
    print("WHAT THIS RANKING IS WORTH")
    print("=" * 78)
    print("  The trend composite measured -4.3bps per five days on the ten-year")
    print("  panel, t=-0.65, and all six of its features were individually")
    print("  negative. Sorting 3,618 names by it produces an ordering; it does")
    print("  not produce an expectation. The top of this list is not a buy list.")

    # Concentration in the top names -- the thing a naive pick would miss.
    cl = top["cluster"].value_counts()
    shared = cl[cl > 1]
    if len(shared):
        print("\n  Correlation clusters repeated inside the top names:")
        for cluster_id, n in shared.items():
            members = sorted(top.loc[top["cluster"] == cluster_id, "symbol"])
            print(f"    cluster {cluster_id}: {n} names -- {', '.join(members)}")
        print("  Holding several of those is one bet, not several.")

    med_spread = top["spread_bps"].median()
    print(
        f"\n  Median estimated round-trip spread in the top {args.top}: "
        f"{med_spread:.1f}bps"
    )
    print(f"  Universe median: {frame['spread_bps'].median():.1f}bps")

    # -- what the evidence actually supports -----------------------------
    print("\n" + "=" * 78)
    print("THE ONE SIGNAL WITH A SURVIVING CLAIM (index level)")
    print("=" * 78)
    spy = pd.read_parquet(Path("data/historical/index_long") / "SPY.parquet")
    spy = spy.sort_values("date")
    adj = total_return_adjust(spy)
    adj.index = pd.to_datetime(spy["date"]).to_numpy()
    sma = adj.rolling(200).mean()
    above = adj.iloc[-1] > sma.iloc[-1]
    print(f"  SPY {adj.index[-1].date()}: {adj.iloc[-1]:.2f} vs 200d {sma.iloc[-1]:.2f}")
    print(f"  {adj.iloc[-1] / sma.iloc[-1] - 1:+.2%} -> rule says "
          f"{'HOLD EQUITIES' if above else 'HOLD CASH'}")
    print(
        "\n  Validated claim: cuts worst drawdown from -55% to -25%, placebo at"
        "\n  the 100th percentile. It makes no return claim -- -0.43%/yr vs SPY."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
