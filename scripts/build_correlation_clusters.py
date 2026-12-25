"""Correlation clusters for the concentration limit sector limits miss.

`max_correlation_cluster_pct: 0.40` and `correlation_cluster_threshold: 0.75`
have been in risk_policy.yaml since the first commit with nothing reading
either. They answer a question `max_sector_pct` cannot: five positions can sit
in five different sectors and still be one bet. A semiconductor name, a
semiconductor-equipment name, a hyperscaler, a power utility selling into data
centres and a 2x fund on any of them are filed under four sectors and move
together.

Method:

**Complete linkage, not single.** Single linkage chains -- A correlates 0.76
with B and B 0.76 with C, so A and C join a cluster while correlating 0.5 with
each other. Complete linkage guarantees every pair inside a cluster clears the
threshold, which is the only reading of "correlation cluster" that supports a
concentration limit.

**The threshold is the policy field.** Distance is `1 - correlation` and the
tree is cut at `1 - correlation_cluster_threshold`, so changing the policy
number changes the clustering rather than merely being compared against
something. The two fields are enforced together or not at all.

**252 sessions of total-return daily returns**, the same basis as the beta map,
so the two risk views cannot disagree about what a symbol did.

Symbols are clustered once, offline, and the assignment is read from disk at
decision time -- the same shape as the sector map. A limit that needed a
3,618-square correlation matrix at decision time would fail whenever the data
did.

Run:

    .\\.venv\\Scripts\\python.exe scripts\\build_correlation_clusters.py
    .\\.venv\\Scripts\\python.exe scripts\\build_correlation_clusters.py --threshold 0.8
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.risk.policy import RiskPolicy
from jarvis.storage.bars import daily_total_returns

OUT = Path("data/reference/correlation_clusters.json")


def main() -> int:
    policy = RiskPolicy.load().portfolio
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window", type=int, default=252)
    ap.add_argument("--min-obs", type=int, default=120)
    ap.add_argument(
        "--threshold",
        type=float,
        default=float(policy.correlation_cluster_threshold),
        help="pairwise correlation at which two symbols count as one bet",
    )
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    if not snapshots:
        raise SystemExit("no liquid universe snapshot")
    frame = pd.read_parquet(snapshots[-1])
    symbols = sorted(
        {str(s).strip().upper() for s in frame.loc[frame["passed"], "symbol"].dropna()}
    )
    if args.limit:
        symbols = symbols[: args.limit]
    print(f"universe: {len(symbols)} symbols from {Path(snapshots[-1]).name}")
    print(f"threshold: {args.threshold} (from risk_policy.yaml)")

    series: dict[str, pd.Series] = {}
    for symbol in symbols:
        r = daily_total_returns(symbol)
        if r is not None:
            series[symbol] = r.tail(args.window * 2)
    print(f"loaded returns for {len(series)}")

    panel = pd.DataFrame(series).dropna(how="all").tail(args.window)
    # A symbol needs enough overlap with the panel to have a meaningful
    # correlation; below that it is left unclustered rather than assigned on
    # noise.
    usable = panel.columns[panel.notna().sum() >= args.min_obs]
    panel = panel[usable]
    print(f"panel: {panel.shape[0]} sessions x {panel.shape[1]} symbols")

    corr = panel.corr(min_periods=args.min_obs).to_numpy(dtype="float64")
    # Pairs with too little overlap come back NaN. Treating them as uncorrelated
    # is the conservative choice here: it keeps them out of a cluster rather
    # than inventing a link that would loosen nothing but could hide one.
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip((corr + corr.T) / 2.0, -1.0, 1.0)

    distance = np.clip(1.0 - corr, 0.0, 2.0)
    np.fill_diagonal(distance, 0.0)
    print("clustering...")
    tree = linkage(squareform(distance, checks=False), method="complete")
    labels = fcluster(tree, t=1.0 - args.threshold, criterion="distance")

    names = list(panel.columns)
    assignment = {str(s): int(c) for s, c in zip(names, labels, strict=True)}

    sizes = Counter(assignment.values())
    multi = {c: n for c, n in sizes.items() if n > 1}
    print(
        f"\n{len(sizes)} clusters over {len(assignment)} symbols; "
        f"{len(multi)} contain more than one name"
    )
    print(f"largest cluster: {max(sizes.values())} symbols")
    print(f"singletons: {sum(1 for n in sizes.values() if n == 1)}")

    print("\nlargest clusters:")
    inverted: dict[int, list[str]] = {}
    for symbol, cluster in assignment.items():
        inverted.setdefault(cluster, []).append(symbol)
    for cluster, _n in sizes.most_common(6):
        members = sorted(inverted[cluster])
        shown = ", ".join(members[:12])
        more = f" (+{len(members) - 12} more)" if len(members) > 12 else ""
        print(f"  [{len(members):>3}] {shown}{more}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "as_of": str(panel.index[-1].date()),
                "threshold": args.threshold,
                "window": args.window,
                "min_obs": args.min_obs,
                "linkage": "complete",
                "method": "1 - pearson on total-return daily returns",
                "clusters": dict(sorted(assignment.items())),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
