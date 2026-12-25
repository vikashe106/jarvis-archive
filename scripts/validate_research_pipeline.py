"""Controls on the research machinery itself.

Five feature families have now been tested here and five rejected. That record
is only worth something if the machinery producing it can detect an edge when
one exists. A pipeline with a subtle bug -- a misaligned label, a broken rank, a
silently-dropped date -- rejects everything, looks rigorous doing it, and is
worthless.

So this plants signals of known strength and checks they are found, and plants
noise and checks it is not. Both directions are necessary. A test that only
confirms noise produces nothing cannot distinguish a careful pipeline from a
broken one, because a broken one passes it too.

**Positive control: a leaked label.** Use the forward return itself as a
feature. The information coefficient must be essentially 1.0 and the portfolio
return enormous. If this does not fire, the ranking, the join, or the label
alignment is broken and no rejection this project has recorded means anything.

**Graded positive control.** Blend the true forward return with noise at
decreasing strength. This measures the machinery's actual sensitivity: the
weakest planted signal it still detects is the size of the smallest real edge it
could ever have found. A pipeline that only detects a leak is not much of a
pipeline.

**Negative control: shuffled labels.** Permute the forward returns *within each
date*, which destroys the cross-sectional relationship while leaving every
marginal distribution, the market's daily moves and the panel's shape untouched.
The IC must collapse to zero. If a shuffled label still shows an edge, the test
statistic is picking up structure that has nothing to do with prediction.

**Negative control: a random feature.** Rank by noise. Same expectation, but it
catches a different fault -- one in the feature pipeline rather than the label
one.

Together these bracket the machinery: the graded control says how small an edge
it could see, and the shuffles say how often it invents one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.statistics.significance import (
    newey_west_variance,
    overlapping_effective_size,
)

REPO = Path(__file__).resolve().parent.parent
PANEL = REPO / "data/panels/swing_panel.parquet"


def ic_stats(panel: pd.DataFrame, feature: str, label: str, horizon: int) -> dict:
    """The same IC computation the real evaluation uses, on a planted signal."""
    ics = []
    for _, group in panel.groupby("date", sort=True):
        pair = group[[feature, label]].dropna()
        if len(pair) < 20 or pair[feature].nunique() < 5:
            continue
        rho = stats.spearmanr(pair[feature], pair[label]).statistic
        if np.isfinite(rho):
            ics.append(rho)
    ics = np.asarray(ics, dtype="float64")
    if len(ics) < 30:
        return {"mean_ic": np.nan, "t": np.nan, "p": np.nan, "dates": len(ics)}

    variance, _ = newey_west_variance(ics, lags=horizon)
    se = float(np.sqrt(variance)) if variance > 0 else float("nan")
    t = float(ics.mean()) / se if se and se > 0 else float("nan")
    eff = overlapping_effective_size(len(ics), horizon)
    p = (
        2 * (1 - stats.t.cdf(abs(t), df=max(eff - 1, 1)))
        if np.isfinite(t)
        else float("nan")
    )
    return {"mean_ic": float(ics.mean()), "t": t, "p": p, "dates": len(ics)}


def decile_edge(panel: pd.DataFrame, feature: str, label: str) -> float:
    """Top-decile minus universe mean, the quantity the real test reports."""
    edges = []
    for _, group in panel.groupby("date", sort=True):
        pair = group[[feature, label]].dropna()
        if len(pair) < 50:
            continue
        k = max(len(pair) // 10, 5)
        top = pair.sort_values(feature, ascending=False).head(k)
        edges.append(top[label].mean() - pair[label].mean())
    return float(np.mean(edges)) if edges else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    label = f"excess_ret_{args.horizon}d"
    panel = pd.read_parquet(PANEL)[["date", "symbol", label]].dropna()
    rng = np.random.default_rng(args.seed)

    print(f"CONTROLS ON THE RESEARCH PIPELINE  ({label})")
    print("=" * 78)
    print(f"panel: {len(panel):,} rows, {panel['date'].nunique():,} dates, "
          f"{panel['symbol'].nunique():,} symbols\n")

    truth = panel[label].to_numpy(dtype="float64")
    spread = float(np.nanstd(truth))
    results = []

    # -- positive controls, graded ---------------------------------------
    for strength in (1.0, 0.30, 0.10, 0.05, 0.02, 0.01):
        noise = rng.normal(0, spread, len(panel))
        panel["planted"] = strength * truth + (1 - strength) * noise
        stats_row = ic_stats(panel, "planted", label, args.horizon)
        edge = decile_edge(panel, "planted", label)
        results.append(
            {"control": f"planted signal, weight {strength:.2f}",
             "kind": "positive", "edge_pct": edge * 100, **stats_row}
        )

    # -- negative control: labels shuffled within each date ---------------
    shuffled = panel.copy()
    shuffled[label] = shuffled.groupby("date")[label].transform(
        lambda s: rng.permutation(s.to_numpy())
    )
    # Rank by a genuine-looking planted feature against destroyed labels.
    shuffled["planted"] = 0.30 * truth + 0.70 * rng.normal(0, spread, len(panel))
    stats_row = ic_stats(shuffled, "planted", label, args.horizon)
    results.append(
        {"control": "labels shuffled within date", "kind": "negative",
         "edge_pct": decile_edge(shuffled, "planted", label) * 100, **stats_row}
    )

    # -- negative control: a random feature -------------------------------
    panel["noise"] = rng.normal(0, 1, len(panel))
    stats_row = ic_stats(panel, "noise", label, args.horizon)
    results.append(
        {"control": "random feature", "kind": "negative",
         "edge_pct": decile_edge(panel, "noise", label) * 100, **stats_row}
    )

    frame = pd.DataFrame(results)
    print(f"  {'control':<32}{'kind':>9}{'mean IC':>10}{'t':>10}{'p':>9}{'edge':>9}")
    for row in frame.itertuples():
        # A leaked label gives a t in the billions and would run into the
        # next column; capped for display only.
        t_text = f"{row.t:>10.2f}" if abs(row.t) < 1e6 else f"{'>1e6':>10}"
        print(f"  {row.control:<32}{row.kind:>9}{row.mean_ic:>10.4f}{t_text}"
              f"{row.p:>9.4f}{row.edge_pct:>8.3f}%")

    print("\n" + "=" * 78)
    positives = frame[frame["kind"] == "positive"]
    negatives = frame[frame["kind"] == "negative"]

    leak = positives.iloc[0]
    ok_leak = leak["mean_ic"] > 0.9
    print(f"leaked label detected: {ok_leak}  (IC {leak['mean_ic']:.3f}, "
          f"expected ~1.0)")

    detected = positives[positives["p"] < 0.05]
    if len(detected):
        weakest = detected.iloc[-1]
        print(f"weakest planted signal still detected: {weakest['control']}, "
              f"IC {weakest['mean_ic']:.4f}, edge {weakest['edge_pct']:.3f}%")
        print("  -- this is the smallest real edge the machinery could ever have")
        print("     found. Any true effect below it would have been rejected")
        print("     regardless of whether it was there.")

    clean = bool((negatives["p"] > 0.05).all())
    print(f"\nnegative controls silent: {clean}")
    for row in negatives.itertuples():
        print(f"  {row.control:<32}IC {row.mean_ic:>8.4f}  p={row.p:.4f}")

    print()
    if ok_leak and clean:
        print("The machinery detects planted signal and stays quiet on noise.")
        print("The five recorded rejections are therefore statements about the")
        print("market rather than about the code.")
    else:
        print("A CONTROL FAILED. Until it is explained, every rejection this")
        print("project has recorded is unsafe to rely on -- a pipeline that")
        print("cannot see a planted signal rejects everything and looks rigorous")
        print("doing it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
