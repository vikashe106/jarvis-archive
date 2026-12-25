"""Exploratory sector, volatility and momentum bucket comparisons."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.paths import data_root
from jarvis.research.factor_model import FactorSet, attribute
from jarvis.research.swing_book import (
    COST_PER_SIDE,
    STRICT,
    GapPolicy,
    PriceHistory,
    simulate,
)

PANEL = data_root() / "panels/swing_panel.parquet"
FACTORS = data_root() / "reference/fama_french_daily.parquet"


def select_plain(group: pd.DataFrame, feature: str, fraction: float) -> pd.Index:
    row = group.loc[np.isfinite(group[feature]), ["symbol", feature]]
    if len(row) < 50:
        return pd.Index([])
    k = max(int(len(row) * fraction), 5)
    return pd.Index(row.sort_values([feature, "symbol"], ascending=[False, True]).head(k)["symbol"])


def select_neutral(
    group: pd.DataFrame, feature: str, fraction: float, control: str, buckets: int
) -> pd.Index:
    """Top `fraction` of each control bucket, so the control is held constant."""
    frame = group[["symbol", feature, control]].dropna()
    if len(frame) < 50:
        return pd.Index([])

    frame = frame[np.isfinite(frame[feature])]
    if not pd.api.types.is_numeric_dtype(frame[control]):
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
        chosen.append(bucket.sort_values([feature, "symbol"], ascending=[False, True]).head(k)["symbol"])
    return pd.Index(pd.concat(chosen)) if chosen else pd.Index([])


def run_portfolio(
    panel: pd.DataFrame,
    feature: str,
    horizon: int,
    fraction: float,
    control: str | None,
    buckets: int,
    *, prices: PriceHistory | None = None, policy: GapPolicy = STRICT, report: list | None = None,
) -> tuple[list[dt.date], np.ndarray]:
    if not 0 < fraction <= 1:
        raise ValueError("Fraction must be in (0, 1]")

    def select(group: pd.DataFrame) -> pd.Index:
        if control is None:
            return select_plain(group, feature, fraction)
        return select_neutral(group, feature, fraction, control, buckets)

    book = simulate(panel, select, horizon, prices=prices, policy=policy)
    if not book.entries:
        raise ValueError("No eligible entries")
    if report is not None:
        report.append(book.data_report())
    return book.dates, book.net


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--feature", default="slope_ma_200")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--max-stale", type=int, default=0)
    parser.add_argument("--terminal-recovery", type=float, default=None)
    args = parser.parse_args()
    policy = GapPolicy(args.max_stale, args.terminal_recovery)
    print(f"Gap policy: max_stale={policy.max_stale}, terminal_recovery={policy.terminal_recovery}")
    columns = ["date", "symbol", "sector", "ret_60d", "vol_60d", args.feature]
    panel = pd.read_parquet(args.panel, columns=list(dict.fromkeys(columns)))
    factors = FactorSet(pd.read_parquet(FACTORS).set_index("date"))
    variants = [("raw", None, 0), ("momentum", "ret_60d", 5),
                ("volatility", "vol_60d", 5), ("sector", "sector", 0)]
    print(f"EXPLORATORY  {args.feature}, {args.horizon} sessions, top {args.fraction:.0%} per bucket")
    print(f"Net of {COST_PER_SIDE * 10000:.2f} bps per traded side. Cash earns zero. "
          "Open cohorts marked at final close. Unadjusted for variant selection.")
    try:
        prices = PriceHistory.local(panel)
        rows, reports = [], []
        for name, control, buckets in variants:
            dates, returns = run_portfolio(
                panel, args.feature, args.horizon, args.fraction, control, buckets, prices=prices,
                policy=policy, report=reports,
            )
            result = attribute(returns, dates, factors)
            if result.n_observations < 60:
                raise ValueError(f"{name} has fewer than 60 matched observations")
            rows.append((name, returns.mean() * 252, result))
    except ValueError as exc:
        print(f"UNASSESSABLE  {exc}")
        return 2
    print(*rows[0][2].notes, sep="\n")
    for (name, _, _), text in zip(rows, reports, strict=True):
        print(f"{name}: {text}")
    print("variant        full net   matched net     alpha      HAC t     nominal p      N")
    for name, full, result in rows:
        print(f"{name:<14}{full:>9.2%}{result.mean_return * 252:>14.2%}"
              f"{result.annualised_alpha:>10.2%}{result.alpha_t:>11.2f}"
              f"{result.alpha_p:>14.4g}{result.n_observations:>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
