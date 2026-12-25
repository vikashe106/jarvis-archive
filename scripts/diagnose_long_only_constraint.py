"""Is the long-only constraint what is killing these signals?

Three feature families in a row have produced the same shape: a cross-sectional
information coefficient that survives correction, sometimes clearing the 0.005
family-wise bar, beside a long-only top decile that is indistinguishable from
zero. That is a strange pattern to see three times, and it has two very
different explanations.

Either the ranking is noise that happens to correlate with the label in a way
the IC picks up and a portfolio cannot, or **the information is real and lives
in the part of the cross-section this account cannot trade.** An IC measures the
whole ranking. A long-only account at this broker can buy one tail of it. If a
signal's predictive content sits mostly in identifying the *losers*, the IC sees
it and the top decile does not.

Those two explanations imply opposite things about what to do next, so the
distinction is worth measuring rather than assuming.

**This is a diagnostic, not a strategy proposal.** Shorting is unavailable on
the agentic account and nothing here can be traded as written. What it can do is
tell us whether the constraint or the signal is the binding limitation -- and if
it is the constraint, that is a concrete argument for prioritising the option
risk model, because long puts are the one instrument available here that can
express a negative view. It is not an argument for doing that today: options
also have no historical bid/ask to backtest against, so a short leg would be
moving from a measured constraint to an unmeasured one.

Three legs per signal, all net of the measured 21.6bps round trip:

  long-only     top decile against the universe -- what we can actually do
  short-only    bottom decile against the universe, sign-flipped -- what we cannot
  long-short    the decile spread -- what an unconstrained book would earn

If long-short has alpha and long-only does not, the answer is the constraint.
If neither does, the answer is the signal, and the long-only rejections stand on
their own merits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.research.factor_model import FactorSet, attribute

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PANEL = REPO / "data/panels/swing_panel.parquet"
FACTORS = REPO / "data/reference/fama_french_daily.parquet"
COST_PER_SIDE = 0.001087

# The best cell from each of the three families that showed the pattern.
CANDIDATES = [
    ("slope_ma_200", 20, "slow trend"),
    ("pct_of_52w_high", 20, "52-week high"),
    ("idio_vol_60d", 20, "idiosyncratic volatility (inverted)"),
]


def decile_returns(
    panel: pd.DataFrame, feature: str, horizon: int, leg: str
) -> tuple[list, np.ndarray]:
    """Daily returns of a decile portfolio. Cohorts averaged, never summed.

    `leg` is "long", "short" or "spread". The short leg is the bottom decile
    with its sign flipped, which is what shorting it would earn before borrow
    costs -- and borrow is not modelled, so the short and spread numbers are
    optimistic by an unmeasured amount. That matters less than it sounds,
    because the purpose here is to locate the information rather than to price
    a trade that cannot be placed.
    """
    dates = sorted(panel["date"].unique())
    prices = panel.pivot_table(index="date", columns="symbol", values="close")
    realised = prices / prices.shift(1) - 1.0
    ranks = panel.pivot_table(index="date", columns="symbol", values=feature)

    holdings: list[tuple[int, pd.Index, pd.Index]] = []
    pending: tuple[pd.Index, pd.Index] | None = None
    out_dates, out_returns = [], []

    for date in dates:
        if holdings and date in realised.index:
            today = realised.loc[date]
            per_cohort = []
            for _, longs, shorts in holdings:
                long_ret = float(today.reindex(longs).dropna().mean())
                short_ret = float(today.reindex(shorts).dropna().mean())
                if leg == "long":
                    value = long_ret
                elif leg == "short":
                    value = -short_ret
                else:
                    value = (long_ret - short_ret) / 2.0
                if np.isfinite(value):
                    per_cohort.append(value)
            if per_cohort:
                out_dates.append(date)
                out_returns.append(float(np.mean(per_cohort)))

        holdings = [
            (age + 1, longs, shorts)
            for age, longs, shorts in holdings
            if age + 1 < horizon
        ]
        if pending is not None:
            holdings.append((0, pending[0], pending[1]))
        pending = None

        if date in ranks.index:
            row = ranks.loc[date].dropna()
            if len(row) >= 50:
                k = max(len(row) // 10, 5)
                ordered = row.sort_values(ascending=False)
                pending = (ordered.head(k).index, ordered.tail(k).index)

    returns = np.asarray(out_returns, dtype="float64")
    # A spread pays both sides; a single leg pays one.
    sides = 2.0 if leg == "spread" else 1.0
    return out_dates, returns - sides * 2.0 * COST_PER_SIDE / horizon


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(DEFAULT_PANEL))
    args = parser.parse_args()
    panel_path = Path(args.panel)

    # Column-selective: a ten-year panel is several gigabytes and this
    # reads a handful of columns from it.
    wanted = ["date", "symbol", "close"] + [f for f, _, _ in CANDIDATES]
    available = set(pq.ParquetFile(panel_path).schema.names)
    panel = pd.read_parquet(
        panel_path, columns=[c for c in wanted if c in available]
    )
    factor_set = FactorSet(pd.read_parquet(FACTORS).set_index("date"))

    print("WHERE DOES THE INFORMATION LIVE?")
    print("=" * 78)
    print("Diagnostic only. Shorting is unavailable on this account, so the short")
    print("and spread legs describe a book that cannot be run here. Borrow cost is")
    print("not modelled, so both are optimistic by an unmeasured amount.\n")

    for feature, horizon, label in CANDIDATES:
        if feature not in panel.columns:
            print(f"{label}: {feature} not in the panel, skipped")
            continue
        print(f"\n{'-' * 78}")
        print(f"{label}  ({feature}, {horizon}-day hold)")
        print("-" * 78)
        print(f"  {'leg':<12}{'return/yr':>11}{'alpha/yr':>11}{'t':>7}{'p':>9}"
              f"{'b_mkt':>8}{'b_mom':>8}{'R2':>7}")

        for leg in ("long", "short", "spread"):
            dates, returns = decile_returns(panel, feature, horizon, leg)
            if len(returns) < 60:
                print(f"  {leg:<12}too few days")
                continue
            result = attribute(returns, dates, factor_set)
            annual = float(returns.mean()) * 252 * 100
            print(
                f"  {leg:<12}{annual:>10.2f}%{result.annualised_alpha * 100:>10.2f}%"
                f"{result.alpha_t:>7.2f}{result.alpha_p:>9.4f}"
                f"{result.betas.get('Mkt-RF', float('nan')):>8.2f}"
                f"{result.betas.get('Mom', float('nan')):>8.2f}"
                f"{result.r_squared:>7.3f}"
            )

    print("\n" + "=" * 78)
    print("How to read this. If the spread shows alpha whose interval excludes")
    print("zero while the long leg does not, the binding limitation is the")
    print("account structure rather than the signal, and the recurring pattern")
    print("has an explanation. If neither shows alpha, the long-only rejections")
    print("already recorded stand on their own and nothing was being missed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
