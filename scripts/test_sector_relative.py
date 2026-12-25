"""Sector-relative strength: the last price-derived idea that is not momentum.

Pre-registered as H-b773e036c2 before anything here was computed.

The slow moving-average family was rejected because it turned out to be the
momentum factor measured with averages. Raw trend largely captures whether a
stock is in a sector that has been going up. Subtracting the sector's own mean
return removes that, and what is left -- if anything -- is specific to the name.
That is the claim, and it is the last price-derived idea on the Wave 2 list that
is not a restatement of momentum.

Two things make this test different from the ones before it.

**The sector mean is computed cross-sectionally, from the panel itself.** No new
data is needed and none is fetched: on each date the equal-weight mean trailing
return of every name sharing a sector is the benchmark. That is available in
real time -- it uses only trailing returns of names already in the universe --
so a live system could compute the identical number.

**UNKNOWN is excluded from being a sector, not from the test.** A name whose
sector is unknown has no sector benchmark, so its relative strength is undefined
and it is skipped for this feature. That is different from the concentration
limit, where UNKNOWN is treated as its own bucket precisely because unclassified
names must not escape a cap. Here, pooling every unclassified name into one
pseudo-sector would invent a benchmark out of unrelated companies.

**A momentum-neutralised variant is part of the pre-registered criteria, not an
afterthought.** The entire claim is independence from momentum. If the edge
disappears when momentum is held constant, the feature is momentum again and the
result is a rejection however good the raw version looks.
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

from jarvis.research.factor_model import FactorSet, attribute
from jarvis.risk.manager import RiskManager
from jarvis.statistics.multiple_testing import benjamini_hochberg
from jarvis.statistics.significance import (
    newey_west_variance,
    overlapping_effective_size,
)

REPO = Path(__file__).resolve().parent.parent
PANEL = REPO / "data/panels/swing_panel.parquet"
FACTORS = REPO / "data/reference/fama_french_daily.parquet"
SECTORS = REPO / "data/reference/sectors.json"
COST_PER_SIDE = 0.001087
ROUND_TRIP = 0.00216
WINDOWS = (5, 10, 20, 60)
HORIZONS = (2, 3, 5, 10, 15, 20)


def refresh_sectors(panel: pd.DataFrame) -> pd.DataFrame:
    """Re-map sectors onto the panel using the current classification.

    The panel was built when only 1,500 symbols had been classified and before
    funds were handled by mandate; re-mapping is cheaper than rebuilding and
    uses exactly the classification the risk manager would use live.
    """
    import json

    raw = json.loads(SECTORS.read_text(encoding="utf-8"))
    declared = {k: v.get("sector") for k, v in raw.items() if isinstance(v, dict)}
    panel = panel.copy()
    panel["sector"] = [
        RiskManager.sector_of(sym, declared.get(sym))
        for sym in panel["symbol"].to_numpy()
    ]
    return panel


def add_relative_strength(panel: pd.DataFrame) -> pd.DataFrame:
    """Trailing return minus the sector's equal-weight mean, per date.

    Undefined for a name with no sector, and for a sector with too few members
    on a date to have a meaningful mean -- a "sector average" over two names is
    a comparison with one other company.
    """
    panel = panel.copy()
    usable = panel["sector"].notna() & (panel["sector"] != "UNKNOWN")
    for window in WINDOWS:
        source = f"ret_{window}d"
        if source not in panel.columns:
            continue
        grouped = panel.loc[usable].groupby(["date", "sector"])[source]
        sector_mean = grouped.transform("mean")
        sector_count = grouped.transform("count")
        relative = panel.loc[usable, source] - sector_mean
        relative = relative.where(sector_count >= 5)
        panel[f"rel_{window}d"] = np.nan
        panel.loc[usable, f"rel_{window}d"] = relative
    return panel


def ic_stats(panel: pd.DataFrame, feature: str, label: str, horizon: int) -> dict:
    ics = []
    for _, group in panel.groupby("date", sort=True):
        pair = group[[feature, label]].dropna()
        if len(pair) < 20 or pair[feature].nunique() < 5:
            continue
        rho = stats.spearmanr(pair[feature], pair[label]).statistic
        if np.isfinite(rho):
            ics.append(rho)
    arr = np.asarray(ics, dtype="float64")
    if arr.size < 30:
        return {"mean_ic": np.nan, "t": np.nan, "p": np.nan, "dates": arr.size}
    variance, _ = newey_west_variance(arr, lags=horizon)
    se = float(np.sqrt(variance))
    t = float(arr.mean()) / se if se > 0 else float("nan")
    eff = overlapping_effective_size(arr.size, horizon)
    p = 2 * (1 - stats.t.cdf(abs(t), df=max(eff - 1, 1))) if np.isfinite(t) else np.nan
    return {"mean_ic": float(arr.mean()), "t": t, "p": p, "dates": arr.size}


def decile_edge(panel: pd.DataFrame, feature: str, label: str, horizon: int) -> dict:
    rows = []
    for _, group in panel.groupby("date", sort=True):
        pair = group[[feature, label]].dropna()
        if len(pair) < 50:
            continue
        k = max(len(pair) // 10, 5)
        top = pair.sort_values(feature, ascending=False).head(k)
        rows.append(top[label].mean() - pair[label].mean())
    if len(rows) < 30:
        return {"gross": np.nan, "net": np.nan, "t": np.nan, "p": np.nan}
    edge = np.asarray(rows, dtype="float64")
    variance, _ = newey_west_variance(edge, lags=horizon)
    se = float(np.sqrt(variance))
    t = float(edge.mean()) / se if se > 0 else float("nan")
    eff = overlapping_effective_size(edge.size, horizon)
    p = 2 * (1 - stats.t.cdf(abs(t), df=max(eff - 1, 1))) if np.isfinite(t) else np.nan
    return {
        "gross": float(edge.mean()),
        "net": float(edge.mean()) - ROUND_TRIP,
        "t": t,
        "p": p,
    }


def portfolio_returns(
    panel: pd.DataFrame, feature: str, horizon: int, *, momentum_neutral: bool
) -> tuple[list, np.ndarray]:
    """Daily returns, one-session lag, cohorts averaged not summed."""
    dates = sorted(panel["date"].unique())
    prices = panel.pivot_table(index="date", columns="symbol", values="close")
    realised = prices / prices.shift(1) - 1.0
    by_date = dict(list(panel.groupby("date")))

    holdings: list[tuple[int, pd.Index]] = []
    pending = None
    out_dates, out_returns = [], []

    for date in dates:
        if holdings and date in realised.index:
            today = realised.loc[date]
            per_cohort = [
                float(today.reindex(s).dropna().mean()) for _, s in holdings
            ]
            per_cohort = [r for r in per_cohort if np.isfinite(r)]
            if per_cohort:
                out_dates.append(date)
                out_returns.append(float(np.mean(per_cohort)))

        holdings = [(age + 1, s) for age, s in holdings if age + 1 < horizon]
        if pending is not None and len(pending):
            holdings.append((0, pending))
        pending = None

        group = by_date.get(date)
        if group is None:
            continue
        cols = ["symbol", feature] + (["ret_60d"] if momentum_neutral else [])
        frame = group[cols].dropna()
        if len(frame) < 50:
            continue
        if momentum_neutral:
            try:
                buckets = pd.qcut(frame["ret_60d"], 5, labels=False, duplicates="drop")
            except ValueError:
                continue
            chosen = []
            for _, bucket in frame.groupby(buckets, observed=True):
                if len(bucket) < 5:
                    continue
                k = max(int(len(bucket) * 0.20), 1)
                chosen.append(
                    bucket.sort_values(feature, ascending=False).head(k)["symbol"]
                )
            pending = pd.Index(pd.concat(chosen)) if chosen else None
        else:
            k = max(int(len(frame) * 0.10), 5)
            pending = pd.Index(
                frame.sort_values(feature, ascending=False).head(k)["symbol"]
            )

    returns = np.asarray(out_returns, dtype="float64") - 2.0 * COST_PER_SIDE / horizon
    return out_dates, returns


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args()

    # Column-selective: a ten-year panel is several gigabytes and this
    # reads a handful of columns from it.
    needed = ["date", "symbol", "close", "sector"]
    needed += [f"ret_{w}d" for w in WINDOWS]
    needed += [f"excess_ret_{h}d" for h in HORIZONS]
    available = set(pq.ParquetFile(PANEL).schema.names)
    panel = refresh_sectors(
        pd.read_parquet(PANEL, columns=[c for c in needed if c in available])
    )
    known = (panel["sector"] != "UNKNOWN").mean()
    print("SECTOR-RELATIVE STRENGTH   (pre-registered H-b773e036c2)")
    print("=" * 76)
    print(f"panel {len(panel):,} rows; sector known for {known:.1%} of them")
    print("family-wise alpha is now 0.005; a p of 0.05 is not evidence\n")

    panel = add_relative_strength(panel)
    features = [f"rel_{w}d" for w in WINDOWS if f"rel_{w}d" in panel.columns]
    for feature in features:
        print(f"  {feature:<10} defined on {panel[feature].notna().mean():>6.1%} of rows")

    rows = []
    for horizon in HORIZONS:
        label = f"excess_ret_{horizon}d"
        for feature in features:
            rows.append(
                {"feature": feature, "horizon": horizon,
                 **ic_stats(panel, feature, label, horizon)}
            )
    frame = pd.DataFrame(rows).dropna(subset=["p"])
    correction = benjamini_hochberg(frame["p"].tolist(), alpha=0.05)
    frame["bh"] = correction.rejected
    frame = frame.reindex(frame["t"].abs().sort_values(ascending=False).index)

    print(f"\n{'-' * 76}")
    print("CROSS-SECTIONAL IC")
    print("-" * 76)
    print(f"  {'feature':<12}{'h':>4}{'mean IC':>10}{'t':>8}{'p':>9}{'dates':>7}  BH  FW")
    for row in frame.head(12).itertuples():
        bh = "PASS" if row.bh else ""
        fw = "PASS" if row.p < 0.005 else ""
        print(f"  {row.feature:<12}{row.horizon:>4}{row.mean_ic:>10.4f}{row.t:>8.2f}"
              f"{row.p:>9.4f}{row.dates:>7}  {bh:<4}{fw}")

    survivors = frame[frame["bh"]]
    print(f"\n  {len(survivors)} of {len(frame)} survive Benjamini-Hochberg")
    if survivors.empty:
        print("\n  Nothing survives correction. Rejected at the first criterion.")
        return 0

    print(f"\n{'-' * 76}")
    print("LONG-ONLY TOP DECILE, net of the measured 21.6bps round trip")
    print("-" * 76)
    print(f"  {'feature':<12}{'h':>4}{'gross':>9}{'net':>9}{'t':>8}{'p':>9}")
    tradeable = []
    for row in survivors.itertuples():
        result = decile_edge(panel, row.feature, f"excess_ret_{row.horizon}d", row.horizon)
        print(f"  {row.feature:<12}{row.horizon:>4}{result['gross'] * 100:>8.3f}%"
              f"{result['net'] * 100:>8.3f}%{result['t']:>8.2f}{result['p']:>9.4f}")
        if result["net"] > 0 and result["p"] < 0.05:
            tradeable.append((row.feature, row.horizon, result["net"]))

    if not tradeable:
        print("\n  No survivor keeps a positive edge after costs. Rejected at the")
        print("  second criterion: an IC that survives correction and dies against")
        print("  21.6bps is a statistical association, not a trade.")
        return 0

    best = max(tradeable, key=lambda x: x[2])
    print(f"\n{'-' * 76}")
    print(f"FACTOR ATTRIBUTION and MOMENTUM NEUTRALISATION for {best[0]} @ {best[1]}d")
    print("-" * 76)
    factor_set = FactorSet(pd.read_parquet(FACTORS).set_index("date"))
    for name, neutral in (("raw top decile", False), ("momentum-neutral", True)):
        dates, returns = portfolio_returns(
            panel, best[0], best[1], momentum_neutral=neutral
        )
        if len(returns) < 60:
            print(f"  {name}: too few days")
            continue
        result = attribute(returns, dates, factor_set)
        print(f"\n  {name}: {float(returns.mean()) * 252 * 100:+.2f}%/yr")
        print(f"    alpha {result.annualised_alpha * 100:+.2f}%/yr  "
              f"t={result.alpha_t:+.2f}  p={result.alpha_p:.4f}  R2={result.r_squared:.3f}")
        print(f"    beta  mkt {result.betas.get('Mkt-RF', float('nan')):+.2f}  "
              f"mom {result.betas.get('Mom', float('nan')):+.2f}  "
              f"smb {result.betas.get('SMB', float('nan')):+.2f}")
        print(f"    {result.verdict()[:150]}")

    print("\n  The pre-registered criteria require alpha with a CI excluding zero")
    print("  AND survival of momentum neutralisation. The whole claim was")
    print("  independence from momentum, so losing the edge there is a rejection")
    print("  however good the raw version looks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
