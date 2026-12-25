"""Exploratory next-open swing attribution with matched FF5 and momentum dates."""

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
    Membership,
    PriceHistory,
    SwingBook,
    simulate,
)

DEFAULT_PANEL = data_root() / "panels/swing_panel.parquet"
FACTORS = data_root() / "reference/fama_french_daily.parquet"


def _portfolio(
    panel: pd.DataFrame, feature: str, horizon: int, decile: float,
    prices: PriceHistory | None = None, policy: GapPolicy = STRICT,
) -> SwingBook:
    if not 0 < decile <= 1:
        raise ValueError("Fraction must be in (0, 1]")

    def select(group: pd.DataFrame) -> pd.Index:
        row = group.loc[np.isfinite(group[feature]), ["symbol", feature]]
        if len(row) < 50:
            return pd.Index([])
        k = max(int(len(row) * decile), 5)
        return pd.Index(row.sort_values([feature, "symbol"], ascending=[False, True]).head(k)["symbol"])

    return simulate(panel, select, horizon, prices=prices, policy=policy)


def daily_returns(
    panel: pd.DataFrame, feature: str, horizon: int, decile: float, cost: bool,
    *, prices: PriceHistory | None = None, policy: GapPolicy = STRICT,
) -> tuple[list[dt.date], np.ndarray, dict[str, float]]:
    book = _portfolio(panel, feature, horizon, decile, prices, policy)
    returns = book.net if cost else book.gross
    return book.dates, returns, {
        "days": float(len(returns)), "rebalances": float(book.entries),
        "mean_daily": float(returns.mean()) if len(returns) else float("nan"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--feature", default="slope_ma_200")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--decile", type=float, default=0.10)
    parser.add_argument("--max-stale", type=int, default=0,
                        help="sessions a vendor hole may carry the last close (default 0: refuse)")
    parser.add_argument("--terminal-recovery", type=float, default=None,
                        help="fraction of the last close paid when a held name stops trading "
                             "and has no registered event (default: refuse)")
    parser.add_argument("--universe", choices=["panel", "rebuilt"], default="panel",
                        help="rebuilt: rank only members of data/reference/liquid_universe as of each date")
    args = parser.parse_args()
    policy = GapPolicy(args.max_stale, args.terminal_recovery)
    panel = pd.read_parquet(args.panel, columns=["date", "symbol", args.feature])
    factors = FactorSet(pd.read_parquet(FACTORS).set_index("date"))
    prices = None
    if args.universe == "rebuilt":
        prices = PriceHistory.local(panel)  # calendar from the full panel, before filtering
        all_dates = sorted(set(panel["date"]))
        panel, counts = Membership(data_root() / "reference/liquid_universe").restrict(panel)
        if sorted(set(panel["date"])) != all_dates:
            print("UNASSESSABLE  universe filter removed whole dates")
            return 2
        print(f"Universe rebuilt: {counts}")
    print(f"EXPLORATORY  {args.feature}, top {args.decile:.0%}, {args.horizon} sessions")
    try:
        book = _portfolio(panel, args.feature, args.horizon, args.decile, prices, policy)
        if not book.entries:
            raise ValueError("No eligible entries")
        result = attribute(book.net, book.dates, factors)
    except ValueError as exc:
        print(f"UNASSESSABLE  {exc}")
        return 2
    print(f"{book.entries} cohorts opened, {book.open_cohorts} marked at the final close. "
          f"{COST_PER_SIDE * 10000:.2f} bps per traded side. Uninvested cash earns zero.")
    print(f"Gap policy: max_stale={policy.max_stale}, terminal_recovery={policy.terminal_recovery}. "
          + book.data_report())
    print(f"Full sample {book.dates[0]} to {book.dates[-1]} ({len(book.dates)} sessions). "
          f"Annualized arithmetic net mean {book.net.mean() * 252:+.2%}.")
    print(result.render())
    if result.n_observations < 30:
        return 2
    mask = pd.Index(book.dates).isin(result.matched_dates)
    print(f"Matched annualized arithmetic means  gross {book.gross[mask].mean() * 252:+.2%}  "
          f"net {result.mean_return * 252:+.2%}.")
    gross = attribute(book.gross, book.dates, factors)
    print(f"Zero-cost bound: gross alpha {gross.annualised_alpha:+.2%}/yr, HAC t {gross.alpha_t:+.2f}. "
          "Consecutive cohorts in a slot share most names, so charging both legs on every name "
          "overstates turnover; any real cost lies between the gross and net figures.")
    print("Selected feature. No selection correction, placebo or independent confirmation in this report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
