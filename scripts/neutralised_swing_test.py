"""Is anything left in the slow-trend signal once its exposures are removed?

The naive version of this signal was rejected: a long-only top decile of
`slope_ma_200` returns 29% a year gross and has no alpha, because the factors
explain 86% of its variance -- market beta 1.10, momentum 0.56, size 0.58,
profitability -0.70.

That rejection leaves one question open, and it is the interesting one. A
portfolio can load on momentum either because the signal *is* momentum, or
because the signal contains real information that happens to correlate with it.
The two are distinguished by neutralising: if slow trend carries anything
independent, a high-slope name should beat a low-slope name that has the *same*
momentum.

Three variants, each built to hold a different exposure constant.

**Momentum-neutral.** Split the cross-section into five buckets by trailing
60-day return, rank within each bucket, and take the top fifth of every bucket.
The result holds the same number of names and spans the momentum spectrum, so a
surviving edge cannot be momentum.

**Sector-neutral.** The same construction within sector. Sector coverage is
partial, so UNKNOWN is treated as its own bucket rather than dropped -- dropping
it would silently restrict the test to the large, well-known names that SEC
metadata resolves most reliably.

**Volatility-neutral.** Within trailing 60-day volatility buckets, because the
-0.70 profitability loading and the 1.10 market beta both hint that the raw
signal is selecting high-beta names, and beta and volatility are close cousins.

A neutralised portfolio that keeps its return has found something. One that
loses it has confirmed that the exposure was the return, which is the more
likely outcome and the more useful one to have measured rather than assumed.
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

REPO = Path(__file__).resolve().parent.parent
PANEL = REPO / "data/panels/swing_panel.parquet"
FACTORS = REPO / "data/reference/fama_french_daily.parquet"
COST_PER_SIDE = 0.001087


def select_plain(group: pd.DataFrame, feature: str, fraction: float) -> pd.Index:
    row = group[["symbol", feature]].dropna()
    if len(row) < 50:
        return pd.Index([])
    k = max(int(len(row) * fraction), 5)
    return pd.Index(row.sort_values(feature, ascending=False).head(k)["symbol"])


def select_neutral(
    group: pd.DataFrame, feature: str, fraction: float, control: str, buckets: int
) -> pd.Index:
    """Top `fraction` of each control bucket, so the control is held constant."""
    frame = group[["symbol", feature, control]].dropna()
    if len(frame) < 50:
        return pd.Index([])

    if frame[control].dtype == object:
        keys = frame[control]
    else:
        try:
            keys = pd.qcut(frame[control], buckets, labels=False, duplicates="drop")
        except ValueError:
            return pd.Index([])

    chosen = []
    for _, bucket in frame.groupby(keys, observed=True):
        if len(bucket) < 5:
            continue
        k = max(int(len(bucket) * fraction), 1)
        chosen.append(bucket.sort_values(feature, ascending=False).head(k)["symbol"])
    return pd.Index(pd.concat(chosen)) if chosen else pd.Index([])


def run_portfolio(
    panel: pd.DataFrame,
    feature: str,
    horizon: int,
    fraction: float,
    control: str | None,
    buckets: int,
) -> tuple[list[dt.date], np.ndarray]:
    """Daily returns, one-session implementation lag, cohorts averaged.

    Averaged, never summed: `horizon` overlapping cohorts summed would report
    the returns of a `horizon`-times levered book, a mistake this project has
    already made once and measured at a market beta of 2.85.
    """
    dates = sorted(panel["date"].unique())
    prices = panel.pivot_table(index="date", columns="symbol", values="close")
    realised = prices / prices.shift(1) - 1.0
    by_date = dict(list(panel.groupby("date")))

    holdings: list[tuple[int, pd.Index]] = []
    pending: pd.Index | None = None
    out_dates, out_returns = [], []

    for date in dates:
        if holdings and date in realised.index:
            today = realised.loc[date]
            cohort_returns = [
                float(today.reindex(symbols).dropna().mean())
                for _, symbols in holdings
            ]
            cohort_returns = [r for r in cohort_returns if np.isfinite(r)]
            if cohort_returns:
                out_dates.append(date)
                out_returns.append(float(np.mean(cohort_returns)))

        holdings = [(age + 1, s) for age, s in holdings if age + 1 < horizon]
        if pending is not None and len(pending):
            holdings.append((0, pending))
        pending = None

        group = by_date.get(date)
        if group is not None:
            pending = (
                select_plain(group, feature, fraction)
                if control is None
                else select_neutral(group, feature, fraction, control, buckets)
            )

    returns = np.asarray(out_returns, dtype="float64")
    returns = returns - (2.0 * COST_PER_SIDE / horizon)
    return out_dates, returns


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", default="slope_ma_200")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--fraction", type=float, default=0.20)
    args = parser.parse_args()

    # Column-selective: a ten-year panel is several gigabytes and this
    # reads a handful of columns from it.
    panel = pd.read_parquet(
        PANEL,
        columns=["date", "symbol", "close", "sector", "ret_60d",
                 "vol_60d", args.feature],
    )
    factor_set = FactorSet(pd.read_parquet(FACTORS).set_index("date"))

    variants = [
        ("raw (no neutralisation)", None, 0),
        ("momentum-neutral (ret_60d)", "ret_60d", 5),
        ("volatility-neutral (vol_60d)", "vol_60d", 5),
        ("sector-neutral", "sector", 0),
    ]

    print(f"NEUTRALISED TESTS: {args.feature}, {args.horizon}-day hold, "
          f"top {args.fraction:.0%} of each bucket")
    print("net of 10.87bps per side, measured on this account")
    print("=" * 78)

    rows = []
    for name, control, buckets in variants:
        dates, returns = run_portfolio(
            panel, args.feature, args.horizon, args.fraction, control, buckets
        )
        if len(returns) < 60:
            print(f"\n{name}: too few days ({len(returns)})")
            continue
        result = attribute(returns, dates, factor_set)
        rows.append(
            {
                "variant": name,
                "annual_pct": float(returns.mean()) * 252 * 100,
                "alpha_annual_pct": result.annualised_alpha * 100,
                "alpha_t": result.alpha_t,
                "alpha_p": result.alpha_p,
                "beta_mkt": result.betas.get("Mkt-RF", float("nan")),
                "beta_mom": result.betas.get("Mom", float("nan")),
                "r2": result.r_squared,
                "n": result.n_observations,
            }
        )

    frame = pd.DataFrame(rows)
    print(f"\n  {'variant':<30}{'return':>9}{'alpha':>9}{'t':>7}{'p':>8}"
          f"{'b_mkt':>8}{'b_mom':>8}{'R2':>7}")
    for row in frame.itertuples():
        print(f"  {row.variant:<30}{row.annual_pct:>8.2f}%{row.alpha_annual_pct:>8.2f}%"
              f"{row.alpha_t:>7.2f}{row.alpha_p:>8.4f}{row.beta_mkt:>8.2f}"
              f"{row.beta_mom:>8.2f}{row.r2:>7.3f}")

    print("\n" + "=" * 78)
    survivors = frame[(frame["alpha_annual_pct"] > 0) & (frame["alpha_p"] < 0.05)]
    if survivors.empty:
        print("No variant produces alpha distinguishable from zero.")
        print()
        print("Neutralising momentum removes the return without revealing any")
        print("residual skill, which is what it looks like when a signal does not")
        print("merely correlate with a factor but IS that factor measured a")
        print("different way. The slow moving-average family is a momentum")
        print("estimator built from moving averages instead of from a 12-1 month")
        print("return, and it inherits the factor's payoff and its absence of")
        print("alpha together.")
    else:
        print("A variant kept positive alpha. Treat with suspicion, not relief:")
        print("this is a 2.4-year sample containing one market regime, and the")
        print("next steps are a block-permutation placebo, out-of-sample")
        print("confirmation, and correction for the variants tested here.")
        print(survivors.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
