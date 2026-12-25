"""Does any swing feature predict the 2-20 day forward return, net of costs?

The first real test of the swing feature family. Four feature families have
already been tested in this project and rejected -- price-derived ML,
fundamentals, price-action patterns, and momentum -- so the prior on a fifth is
not favourable, and a positive result deserves more suspicion than a negative
one.

How the test is built, and why each part is there.

**Cross-sectional information coefficient.** For each date, rank every name in
the universe by a feature and correlate that ranking with the forward excess
return. This measures what a cross-sectional strategy actually consumes -- the
ordering -- and is unaffected by the market's direction on that day, which a raw
return correlation would mostly pick up.

**Overlapping observations are not independent observations.** A 20-day forward
return computed daily shares 19 of its 20 days with the next one. Treating 500
such dates as 500 observations overstates precision by roughly the square root
of the horizon, which is a factor of four to five at the long end. The t-statistic
uses Newey-West with lags set to the horizon, and the effective sample size is
reported beside the raw one.

**Long-only changes what counts as an edge.** Shorting is unavailable on this
account. A feature with a strongly negative IC is a fine predictor and an
untradeable one, so the portfolio test is the top decile against the universe
average, not a long-short spread. A long-short number here would be a
description of a strategy that cannot be run.

**Costs come out before anything is called an edge.** Measured implementation
shortfall on this account is 10.87bps per side, 21.6bps round trip, and a
decile portfolio rebalanced every h days pays it every h days.

**Testing 28 features across 6 horizons is 168 hypotheses.** At alpha 0.05 that
is eight expected false positives from pure noise, which is more than any
plausible number of real ones. Benjamini-Hochberg is applied across the whole
grid, chosen in advance because the purpose is screening for candidates rather
than confirming one pre-registered claim.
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

from jarvis.research.swing_features import FeatureConfig, feature_columns
from jarvis.statistics.multiple_testing import benjamini_hochberg
from jarvis.statistics.significance import (
    newey_west_variance,
    overlapping_effective_size,
)

REPO = Path(__file__).resolve().parent.parent
PANEL = REPO / "data/panels/swing_panel.parquet"

# Measured, not assumed. scripts/measure_shortfall.py on this account.
ROUND_TRIP_COST = 0.00216

# Excluded because they are price *levels*, not features. Ranking a universe by
# `ma_50` ranks it by share price -- a name whose 50-day average is $400 against
# one at $8 -- and the resulting |t| of 5 to 6 describes the price-level effect,
# not any swing signal. The same applies to absolute ATR and dollar volume: the
# features are their normalised counterparts, `dist_ma_*_atr`, `atr_pct` and
# `volume_ratio`, which is the entire reason those exist.
LEVELS = {"close", "atr", "dollar_volume"} | {
    f"ma_{w}" for w in FeatureConfig().ma_windows
}
SKIP = LEVELS


def ic_series(
    panel: pd.DataFrame, feature: str, label: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per-date Spearman IC between a feature and a forward return.

    Dates with fewer than 20 usable names are dropped: a rank correlation over
    eight names is mostly noise and would enter the average with the same weight
    as one over eight hundred.
    """
    ics, counts = [], []
    for _, group in panel.groupby("date", sort=True):
        pair = group[[feature, label]].dropna()
        if len(pair) < 20:
            continue
        if pair[feature].nunique() < 5:
            continue
        rho = stats.spearmanr(pair[feature], pair[label]).statistic
        if np.isfinite(rho):
            ics.append(rho)
            counts.append(len(pair))
    return np.asarray(ics, dtype="float64"), np.asarray(counts, dtype="float64")


def evaluate(ics: np.ndarray, horizon: int) -> dict[str, float]:
    """Mean IC with a t-statistic that respects the overlap."""
    n = len(ics)
    if n < 30:
        return {"n": n, "mean_ic": np.nan, "t": np.nan, "p": np.nan, "eff_n": np.nan}

    mean = float(ics.mean())
    variance, _ = newey_west_variance(ics, lags=horizon)
    se = float(np.sqrt(variance)) if variance > 0 else float("nan")
    t = mean / se if se and np.isfinite(se) and se > 0 else float("nan")
    eff_n = overlapping_effective_size(n, horizon)
    p = (
        2 * (1 - stats.t.cdf(abs(t), df=max(eff_n - 1, 1)))
        if np.isfinite(t)
        else float("nan")
    )
    return {"n": n, "mean_ic": mean, "t": t, "p": p, "eff_n": eff_n}


def decile_test(
    panel: pd.DataFrame, feature: str, label: str, horizon: int, top: bool
) -> dict[str, float]:
    """Top (or bottom) decile against the universe average, net of costs.

    Long-only: shorting is unavailable here, so the tradeable claim is that the
    selected decile beats the average name, not that it beats the other tail.
    """
    rows = []
    for date, group in panel.groupby("date", sort=True):
        pair = group[[feature, label]].dropna()
        if len(pair) < 50:
            continue
        k = max(len(pair) // 10, 5)
        ranked = pair.sort_values(feature, ascending=not top)
        rows.append(
            {
                "date": date,
                "decile": ranked[label].head(k).mean(),
                "universe": pair[label].mean(),
            }
        )
    if len(rows) < 30:
        return {"edge_gross": np.nan, "edge_net": np.nan, "t": np.nan, "p": np.nan}

    frame = pd.DataFrame(rows)
    edge = (frame["decile"] - frame["universe"]).to_numpy(dtype="float64")
    variance, _ = newey_west_variance(edge, lags=horizon)
    se = float(np.sqrt(variance)) if variance > 0 else float("nan")
    net_mean = float(edge.mean()) - ROUND_TRIP_COST
    t = net_mean / se if se and se > 0 else float("nan")
    eff_n = overlapping_effective_size(len(edge), horizon)
    p = (
        2 * (1 - stats.t.cdf(abs(t), df=max(eff_n - 1, 1)))
        if np.isfinite(t)
        else float("nan")
    )
    return {
        "edge_gross": float(edge.mean()),
        "edge_net": net_mean,
        "t": t,
        "p": p,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(PANEL))
    parser.add_argument("--horizons", nargs="*", type=int, default=None)
    args = parser.parse_args()

    horizons = args.horizons or list(FeatureConfig().ma_windows and (2, 3, 5, 10, 15, 20))

    # Read only what is used. A ten-year panel is several gigabytes and the
    # evaluation touches four columns at a time, so loading all sixty-one to
    # rank on one of them is the difference between running and not.
    available = set(pq.ParquetFile(args.panel).schema.names)
    extra = [c for c in ("pct_of_52w_high", "idio_vol_60d") if c in available]
    features = [c for c in feature_columns() if c not in SKIP and c in available]
    features += extra
    labels = [f"excess_ret_{h}d" for h in horizons if f"excess_ret_{h}d" in available]
    panel = pd.read_parquet(
        args.panel, columns=["date", "symbol", "close", *features, *labels]
    )

    print(f"panel: {len(panel):,} rows, {panel['symbol'].nunique():,} symbols, "
          f"{panel['date'].nunique():,} dates")
    print(f"features {len(features)} x horizons {len(horizons)} = "
          f"{len(features) * len(horizons)} hypotheses")
    print(f"round-trip cost {ROUND_TRIP_COST * 10000:.1f}bps (measured)\n")

    results = []
    for horizon in horizons:
        label = f"excess_ret_{horizon}d"
        if label not in panel.columns:
            continue
        subset = panel[["date", "symbol", label, *features]]
        for feature in features:
            ics, _ = ic_series(subset, feature, label)
            row = {"feature": feature, "horizon": horizon, **evaluate(ics, horizon)}
            results.append(row)
        print(f"  horizon {horizon}d done", flush=True)

    frame = pd.DataFrame(results).dropna(subset=["p"])
    if frame.empty:
        print("no evaluable hypotheses")
        return 0

    correction = benjamini_hochberg(
        frame["p"].tolist(),
        alpha=0.05,
        labels=[f"{r.feature}@{r.horizon}d" for r in frame.itertuples()],
    )
    frame["survives_bh"] = correction.rejected

    frame = frame.reindex(
        frame["t"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)

    print("\n" + "=" * 78)
    print("CROSS-SECTIONAL IC, strongest 20 by |t|")
    print("=" * 78)
    print(f"  {'feature':<24}{'h':>4}{'mean IC':>10}{'t':>8}{'p':>9}"
          f"{'dates':>7}{'eff n':>8}  BH")
    for row in frame.head(20).itertuples():
        flag = "PASS" if row.survives_bh else ""
        print(f"  {row.feature:<24}{row.horizon:>4}{row.mean_ic:>10.4f}"
              f"{row.t:>8.2f}{row.p:>9.4f}{row.n:>7.0f}{row.eff_n:>8.0f}  {flag}")

    survivors = frame[frame["survives_bh"]]
    print(f"\n{len(survivors)} of {len(frame)} survive Benjamini-Hochberg at 0.05")

    if survivors.empty:
        print("\nNo feature's cross-sectional ranking survives correction.")
        print("This is the fifth feature family tested in this project and the")
        print("fifth to produce nothing tradeable. That is the expected outcome")
        print("and not a failure of the test.")
        return 0

    print("\n" + "=" * 78)
    print("LONG-ONLY DECILE TEST for survivors -- net of costs")
    print("=" * 78)
    print("  Shorting is unavailable on this account, so the claim under test is")
    print("  that the selected decile beats the average name, not the other tail.\n")
    print(f"  {'feature':<24}{'h':>4}{'side':>7}{'gross':>9}{'net':>9}{'t':>8}{'p':>9}")

    tradeable = 0
    for row in survivors.itertuples():
        top = row.mean_ic > 0
        label = f"excess_ret_{row.horizon}d"
        result = decile_test(panel, row.feature, label, row.horizon, top)
        side = "top" if top else "bottom"
        print(f"  {row.feature:<24}{row.horizon:>4}{side:>7}"
              f"{result['edge_gross'] * 100:>8.3f}%{result['edge_net'] * 100:>8.3f}%"
              f"{result['t']:>8.2f}{result['p']:>9.4f}")
        if result["edge_net"] > 0 and result["p"] < 0.05:
            tradeable += 1

    print(f"\n{tradeable} of {len(survivors)} have positive net means and nominal p < 0.05.")
    print("Exploratory post-selection tests. These are not estimates of investable factor alpha.")
    if tradeable == 0:
        print("An IC that survives correction and dies against 21.6bps of cost is")
        print("a real statistical association and not a trade.")
    else:
        print("\nNOT a green light. Anything above still needs factor attribution")
        print("(jarvis/research/factor_model.py), a placebo, and out-of-sample")
        print("confirmation before it is more than a candidate. Momentum passed")
        print("tests like these and then showed a factor beta of 0.91-1.32 with")
        print("no alpha at all.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
