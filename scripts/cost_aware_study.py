"""Where does the edge live -- in cheap names or expensive ones?

The price-derived programme closed on a single number. The gross edge is
+16.1bps per five days at p=0.0007, real and about as statistically certain as
anything in this project, and the round trip costs 21.6bps. The signal is not
absent. It is smaller than the spread.

That makes the cost the binding constraint, and every study so far has treated
cost as a single flat number applied to every name. It is not. Within the liquid
universe the estimated spread runs from near zero to the 100bps screen limit,
and dollar volume spans an order of magnitude. A name at $500m a day is far
cheaper to trade than one at $5m, and the flat 21.6bps -- measured from this
account's own fills, which happened to be in liquid names -- is applied to both.

So the question this asks is not "is there an edge" but "where is it, and what
does it cost *there*". Three outcomes, all worth knowing:

  the edge is uniform across cost buckets
        then restricting to cheap names keeps the signal and cuts the cost, and
        the flat-cost rejections were too pessimistic;

  the edge is concentrated in expensive names
        then it is an illiquidity premium being measured gross, the flat-cost
        rejections were too optimistic, and there is nothing to salvage;

  the edge is concentrated in cheap names
        then it has been diluted all along by names that could never pay for
        themselves.

The second is the most likely. Cross-sectional equity anomalies are famously
concentrated in small, illiquid, expensive names, which is the usual explanation
for why they survive in published research and not in accounts. Measuring it
here is the difference between believing that and knowing it.

**Buckets are formed on dollar volume, not on the spread estimate.** The first
version bucketed on the Corwin-Schultz cost and produced a degenerate split:
that estimate has a median absolute error of about 27bps and reads exactly zero
for roughly 45% of liquid names, so once floored at the measured 21.6bps round
trip its 10th percentile, median and 90th percentile were 22, 22 and 42 basis
points. `qcut` collapsed four tiers into two and the expensive tier held 840 of
2,599 dates. Any conclusion from that split would have been about the estimator.

Dollar volume is measured rather than inferred, spans two orders of magnitude
inside the liquid universe, and is the variable that actually drives cost at
size. The spread estimate is still reported per bucket, as a description of
what the buckets contain rather than as the thing being split on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.statistics.significance import (
    newey_west_variance,
    overlapping_effective_size,
)
from jarvis.storage.liquid_universe import LiquidUniverseRepository

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PANEL = REPO / "data/panels/swing_panel_10y.parquet"
SNAPSHOTS = REPO / "data/reference/liquid_universe"

# Measured on this account's own fills. Used as a FLOOR rather than an estimate:
# no model here has earned the right to claim a name trades cheaper than the
# cheapest thing actually observed.
MEASURED_ROUND_TRIP = 0.00216


def name_costs() -> pd.DataFrame:
    """Estimated round-trip cost per symbol per snapshot window.

    Built from the spread the liquid-universe screen already estimated, so it
    costs nothing extra and uses exactly the number the screen used. The
    estimate is noisy -- median absolute error about 27bps at the 63-day window,
    and about 45% of liquid names estimate to exactly zero -- which is why it is
    used to BUCKET names rather than to price any individual trade.
    """
    store = LiquidUniverseRepository(SNAPSHOTS)
    frames = []
    for date in store.dates():
        snap = store.read(date)
        if "spread_bps" not in snap.columns:
            continue
        snap = snap[snap["passed"]][["symbol", "spread_bps", "dollar_volume"]]
        snap = snap.assign(snapshot=date)
        frames.append(snap)
    if not frames:
        raise SystemExit("no snapshots carry spread estimates")
    costs = pd.concat(frames, ignore_index=True)
    # Round trip is two crossings of the spread, floored at what was measured.
    costs["cost"] = np.maximum(
        costs["spread_bps"].fillna(0.0) / 10_000.0, MEASURED_ROUND_TRIP
    )
    return costs


def attach_costs(panel: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    """Join each row to the cost estimate in force on its date.

    As-of by snapshot, never the nearest: a row in August must use the June
    screen's estimate, which is what was knowable then.
    """
    snapshots = sorted(costs["snapshot"].unique())
    panel = panel.sort_values("date").reset_index(drop=True)
    edges = np.searchsorted(np.array(snapshots), panel["date"].to_numpy(), side="right") - 1
    panel["snapshot"] = [snapshots[i] if i >= 0 else pd.NaT for i in edges]
    merged = panel.merge(
        costs[["symbol", "snapshot", "cost", "dollar_volume"]],
        on=["symbol", "snapshot"],
        how="left",
    )
    return merged


def bucket_edges(
    panel: pd.DataFrame, feature: str, label: str, horizon: int, buckets: int
) -> pd.DataFrame:
    """Top-decile edge computed separately inside each liquidity bucket.

    Buckets are formed per date on dollar volume, so "liquid" means liquid
    relative to what was available that day rather than relative to the whole
    decade -- the market's overall liquidity trends up over ten years and a
    whole-sample split would mostly sort by calendar.

    Tier 0 is the LEAST liquid, so the tiers read left to right from expensive
    to cheap.
    """
    rows = []
    for date, group in panel.groupby("date", sort=True):
        usable = group[[feature, label, "cost", "dollar_volume"]].dropna()
        if len(usable) < buckets * 50:
            continue
        try:
            tier = pd.qcut(
                usable["dollar_volume"], buckets, labels=False, duplicates="drop"
            )
        except ValueError:
            continue
        for tier_id, tier_rows in usable.groupby(tier, observed=True):
            if len(tier_rows) < 30:
                continue
            k = max(len(tier_rows) // 10, 3)
            top = tier_rows.sort_values(feature, ascending=False).head(k)
            rows.append(
                {
                    "date": date,
                    "tier": int(tier_id),
                    "gross": top[label].mean() - tier_rows[label].mean(),
                    "cost": float(top["cost"].mean()),
                    "dollar_volume": float(top["dollar_volume"].median()),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    out = []
    for tier_id, tier_rows in frame.groupby("tier"):
        edge = tier_rows["gross"].to_numpy(dtype="float64")
        variance, _ = newey_west_variance(edge, lags=horizon)
        se = float(np.sqrt(variance))
        t = float(edge.mean()) / se if se > 0 else float("nan")
        eff = overlapping_effective_size(edge.size, horizon)
        p = (
            2 * (1 - stats.t.cdf(abs(t), df=max(eff - 1, 1)))
            if np.isfinite(t)
            else np.nan
        )
        mean_cost = float(tier_rows["cost"].mean())
        out.append(
            {
                "tier": tier_id,
                "median_dollar_volume": float(tier_rows["dollar_volume"].median()),
                "mean_cost_bps": mean_cost * 10_000,
                "gross_pct": float(edge.mean()) * 100,
                "net_pct": (float(edge.mean()) - mean_cost) * 100,
                "t": t,
                "p": p,
                "dates": edge.size,
            }
        )
    return pd.DataFrame(out).sort_values("tier")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(DEFAULT_PANEL))
    parser.add_argument("--feature", default="slope_ma_200")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--buckets", type=int, default=5)
    args = parser.parse_args()

    label = f"excess_ret_{args.horizon}d"
    available = set(pq.ParquetFile(args.panel).schema.names)
    if args.feature not in available:
        raise SystemExit(f"{args.feature} is not in the panel")

    panel = pd.read_parquet(
        args.panel, columns=["date", "symbol", args.feature, label]
    ).dropna(subset=[label])

    print("WHERE DOES THE EDGE LIVE, AND WHAT DOES IT COST THERE?")
    print("=" * 78)
    print(f"feature {args.feature}, horizon {args.horizon}d, {args.buckets} liquidity tiers")
    print("Tiers are formed per date on measured dollar volume. Cost per name is")
    print("the Corwin-Schultz estimate from the snapshots, floored at the")
    print(f"measured {MEASURED_ROUND_TRIP * 10000:.1f}bps round trip, and is")
    print("reported to describe the buckets rather than to split them.\n")

    costs = name_costs()
    print(f"{len(costs):,} symbol-snapshot cost estimates over "
          f"{costs['snapshot'].nunique()} snapshots")
    print(f"  cost distribution (bps): "
          f"p10 {costs['cost'].quantile(.1) * 10000:.0f}  "
          f"median {costs['cost'].median() * 10000:.0f}  "
          f"p90 {costs['cost'].quantile(.9) * 10000:.0f}")

    merged = attach_costs(panel, costs)
    covered = merged["cost"].notna().mean()
    print(f"  cost attached to {covered:.1%} of panel rows\n")

    table = bucket_edges(
        merged.dropna(subset=["cost"]), args.feature, label, args.horizon, args.buckets
    )
    if table.empty:
        print("no usable buckets")
        return 0

    top_tier = table["tier"].max()
    print(f"  {'liquidity':>11}{'median $vol':>13}{'est cost':>10}"
          f"{'gross edge':>12}{'net edge':>11}{'t':>7}{'p':>9}{'dates':>8}")
    for row in table.itertuples():
        if row.tier == 0:
            name = "thinnest"
        elif row.tier == top_tier:
            name = "deepest"
        else:
            name = f"tier {row.tier}"
        print(f"  {name:>11}{row.median_dollar_volume / 1e6:>12.0f}m"
              f"{row.mean_cost_bps:>9.0f}b{row.gross_pct:>11.3f}%"
              f"{row.net_pct:>10.3f}%{row.t:>7.2f}{row.p:>9.4f}{row.dates:>8,}")

    # tier 0 is the thinnest and therefore the most expensive to trade.
    dear, cheap = table.iloc[0], table.iloc[-1]
    print()
    print("=" * 78)
    if dear.gross_pct > cheap.gross_pct * 1.5:
        print("The edge is concentrated in the EXPENSIVE names. That is the usual")
        print("explanation for cross-sectional anomalies surviving in published")
        print("research and dying in accounts: it is an illiquidity premium, and")
        print("measuring it gross of the illiquidity is measuring nothing. There")
        print("is no cheaper subset to retreat to.")
    elif cheap.gross_pct > dear.gross_pct * 1.5:
        print("The edge is concentrated in the CHEAP names, which is the")
        print("surprising outcome and the only one worth pursuing: the flat-cost")
        print("tests have been diluting a real signal with names that could")
        print("never pay for themselves. Next step is a cost-aware portfolio")
        print("rather than a top decile.")
    else:
        print("The edge is roughly uniform across cost tiers. Restricting to")
        print("cheap names would keep the signal and cut the cost, so the")
        print("flat-cost rejections were slightly pessimistic -- though the gap")
        print("to close is still the whole difference between gross and net.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
