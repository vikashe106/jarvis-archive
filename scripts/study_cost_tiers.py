"""Is there a subset of the universe where the edge clears its own cost?

The standing conclusion is a single sentence: a +16.1bps gross edge per five
days against a 21.6bps round trip, a gap of 5.5bps. Both halves of that
comparison are averages, and the cost half is worse than an average -- it is one
number, measured on 29 fills in 17 names, applied to 3,618.

Earlier work established that the *edge* is flat across dollar-volume tiers, so
it is not an illiquidity premium. That is not the same finding as cost being
flat, and nobody has asked the second question. If edge is roughly constant
while cost varies from a few basis points to a few hundred, then net edge is not
constant either, and the cheapest names may clear a hurdle the average name
cannot.

This asks it directly, with the signal declared before the answer is seen.

**The signal is fixed in advance and is not searched.** An equal-weight
cross-sectional z-score of six trend features, the family the earlier work
identified, at the five-day horizon it used. Searching for the signal that
works best within each cost tier would find one, and it would mean nothing.

**Two cost assumptions, both reported.** Corwin-Schultz already returns the
*round-trip* proportional spread, so the spread-only column uses it directly
rather than doubling it -- the universe mean of 21.5bps against this account's
measured 21.6bps round trip is the check that the scale is right. That column is
still optimistic, because it counts no slippage and no impact. The calibrated
column adds the fixed residual implied by the account's own fills: realized
round trip minus the estimated spread of the names it actually traded, treated
as a constant. Neither is exact, and reporting one alone would be a choice about
the answer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.statistics.significance import mean_significance

PANEL = Path("data/panels/swing_panel_10y.parquet")
SPREADS = Path("data/panels/spread_panel.parquet")

# Declared before the answer is seen. The trend family the earlier work found,
# equal weight, no tuning.
SIGNAL_FEATURES = (
    "dist_ma_20_atr",
    "dist_ma_50_atr",
    "dist_ma_100_atr",
    "slope_ma_20",
    "slope_ma_50",
    "ma_stack",
)
HORIZON = "fwd_ret_5d"
ACCOUNT_ROUND_TRIP_BPS = 21.6
ACCOUNT_SYMBOLS = [
    "VOO", "DASH", "S", "XLV", "XLE", "MRVL", "AAOI", "COHR", "AAPL",
    "PLTR", "SOXS", "SOXL", "NBIX", "MU", "FTNT", "LRCX", "UPST",
]


def load() -> pd.DataFrame:
    columns = ["symbol", "date", HORIZON, "dollar_volume", *SIGNAL_FEATURES]
    panel = pd.read_parquet(PANEL, columns=columns)
    panel = panel.dropna(subset=[HORIZON, *SIGNAL_FEATURES])
    for column in (HORIZON, "dollar_volume", *SIGNAL_FEATURES):
        panel[column] = panel[column].astype("float32")
    panel["month"] = panel["date"].values.astype("datetime64[M]")

    spreads = pd.read_parquet(SPREADS)[["symbol", "month", "spread_bps"]]
    merged = panel.merge(spreads, on=["symbol", "month"], how="inner")
    return merged


def add_signal(frame: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight cross-sectional z-score, vectorised.

    `groupby(...).apply` over 6.9M rows takes minutes; `transform` on each
    feature is the same arithmetic in seconds.
    """
    parts = []
    for feature in SIGNAL_FEATURES:
        grouped = frame.groupby("date")[feature]
        sd = grouped.transform("std")
        z = (frame[feature] - grouped.transform("mean")) / sd.where(sd > 0)
        parts.append(z.astype("float32"))
    frame["signal"] = pd.concat(parts, axis=1).mean(axis=1)
    return frame


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tiers", type=int, default=5)
    ap.add_argument("--top-decile", type=float, default=0.10)
    ap.add_argument("--min-per-day", type=int, default=100)
    args = ap.parse_args()

    frame = load()
    print(f"{len(frame):,} symbol-days with a signal, a forward return and a spread")
    print(
        f"symbols {frame['symbol'].nunique():,}  "
        f"{frame['date'].min()} to {frame['date'].max()}"
    )

    counts = frame.groupby("date")["symbol"].transform("size")
    frame = frame[counts >= args.min_per_day].copy()

    # The account's own names, to anchor the fixed cost component.
    #
    # Per name over the last year, then the median across names -- not the
    # median over pooled symbol-days. Pooling gives every month equal weight,
    # so a decade of AAPL and VOO history swamps the wider names the account
    # traded recently and puts the anchor at 2.1bps instead of 9.2bps. The
    # first version of this made that mistake and understated the account's
    # spread by a factor of four.
    recent = frame[frame["month"] >= frame["month"].max() - pd.DateOffset(years=1)]
    account = recent[recent["symbol"].isin(ACCOUNT_SYMBOLS)]
    per_name = account.groupby("symbol")["spread_bps"].median()
    account_spread = float(per_name.median()) if len(per_name) else np.nan
    # Corwin-Schultz is already a round trip, so the residual is a single
    # subtraction rather than a doubled one.
    fixed_bps = ACCOUNT_ROUND_TRIP_BPS - account_spread
    print(
        f"\nAccount anchor: {account['symbol'].nunique()} of the 17 traded names "
        f"present, median estimated spread {account_spread:.1f}bps"
    )
    print(
        f"  realized round trip {ACCOUNT_ROUND_TRIP_BPS}bps - spread "
        f"= {fixed_bps:.1f}bps of slippage, impact and fees"
    )

    print("\nranking...")
    frame = add_signal(frame).dropna(subset=["signal"])
    frame["signal_rank"] = frame.groupby("date")["signal"].rank(pct=True)
    # Rank-based tiering rather than qcut: the same buckets, and qcut inside a
    # per-date transform on this many rows is far slower.
    spread_rank = frame.groupby("date")["spread_bps"].rank(pct=True, method="first")
    frame["spread_tier"] = (
        np.ceil(spread_rank * args.tiers).clip(1, args.tiers) - 1
    ).astype("int8")

    cutoff = 1.0 - args.top_decile
    picked = frame[frame["signal_rank"] >= cutoff]

    print(f"\nSPREAD TIERS (tier 1 = cheapest), top {args.top_decile:.0%} by signal")
    print(
        f"  {'tier':>5} {'spread':>8} {'gross':>8} {'t':>6} "
        f"{'net spread-only':>16} {'net calibrated':>15} {'n/day':>7}"
    )

    rows = []
    for tier in range(args.tiers):
        sub = picked[picked["spread_tier"] == tier]
        if sub.empty:
            continue
        universe_tier = frame[frame["spread_tier"] == tier]

        # Edge against the tier's own average name, then the daily series so
        # overlapping five-day windows are handled by the HAC estimator.
        daily_top = sub.groupby("date")[HORIZON].mean()
        daily_all = universe_tier.groupby("date")[HORIZON].mean()
        edge = (daily_top - daily_all).dropna()
        if len(edge) < 60:
            continue

        result = mean_significance(edge.to_numpy(), holding_periods=5)
        gross_bps = edge.mean() * 10000
        spread = float(sub["spread_bps"].median())
        net_spread_only = gross_bps - spread
        net_calibrated = gross_bps - (spread + fixed_bps)
        rows.append((tier, spread, gross_bps, result, net_spread_only, net_calibrated))
        print(
            f"  {tier + 1:>5} {spread:>8.1f} {gross_bps:>8.1f} "
            f"{result.t_statistic:>6.2f} {net_spread_only:>16.1f} "
            f"{net_calibrated:>15.1f} {len(sub) / edge.size:>7.0f}"
        )

    print("\nWHOLE UNIVERSE, same signal")
    daily_top = picked.groupby("date")[HORIZON].mean()
    daily_all = frame.groupby("date")[HORIZON].mean()
    edge = (daily_top - daily_all).dropna()
    whole = mean_significance(edge.to_numpy(), holding_periods=5)
    print(
        f"  gross {edge.mean() * 10000:>6.1f}bps  t={whole.t_statistic:.2f}  "
        f"p={whole.p_value:.4f}  effective n={whole.effective_observations:.0f}"
    )

    print(
        "\nThe question is whether any tier's net column is positive with a"
        "\nt-statistic behind it. A cheap tier that is cheap because nothing"
        "\ntrades there is not a lead; the n/day column is what rules that out."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
