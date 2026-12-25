"""Is the earnings announcement premium tradeable, or only measurable?

Last night's blackout validation measured spanning holds against *the same
symbol* 30 sessions earlier: +44bps per 10-session window at t=3.73. That is a
real number and it is the only positive expectancy in this project. It is also
exactly the shape that finding 8 warns about -- a within-name difference is not
a position a long-only account can hold.

So the same battery that rejected PEAD gets pointed at it:

**Against SPY, not against itself.** Buying a name into its report and holding
through means owning the name and the market with it. The alternative is the
benchmark, so that is the comparison.

**A placebo on unrelated dates.** If holding these names at arbitrary times pays
the same, the report is not what is being paid for.

**Split-half and concentration.** An effect living in one period, or in a
handful of dates, is a story about that period or those dates.

**Entry and exit are executable.** Enter at the open `pre` sessions before day
zero, exit at the open `post` sessions after. No close-of-day-zero entry, which
this system's own session blackout forbids.

Costs are subtracted, not mentioned in a footnote: 21.6bps round trip, measured
on this account.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.core.clock import is_trading_day, next_trading_day
from jarvis.statistics.significance import mean_significance
from jarvis.storage.bars import total_return_adjust

ARCHIVE = Path("data/events/earnings")
BARS = Path("data/historical/daily")
ROUND_TRIP_BPS = 21.6
MIN_PRICE = 5.0


def adjusted(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values("date")
    adj = total_return_adjust(frame)
    factor = frame["close"].astype("float64") / adj
    out = pd.DataFrame(
        {
            "open": frame["open"].astype("float64") / factor,
            "close": adj,
            "raw_close": frame["close"].astype("float64"),
        }
    )
    out.index = pd.to_datetime(frame["date"]).to_numpy()
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def open_return(frame: pd.DataFrame, start: int, end: int) -> float:
    if start < 0 or end >= len(frame.index) or start >= len(frame.index):
        return np.nan
    a = float(frame["open"].iloc[start])
    if a <= 0:
        return np.nan
    return float(frame["open"].iloc[end]) / a - 1.0


def load_events() -> pd.DataFrame:
    seen: dict[tuple, dict] = {}
    for path in sorted(glob.glob(str(ARCHIVE / "*.json"))):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for row in (payload.get("data", payload) or {}).get("results", []):
            report = row.get("report") or {}
            symbol = str(row.get("symbol") or "").strip().upper()
            date = report.get("date")
            if not symbol or not date:
                continue
            key = (symbol, date)
            if key not in seen:
                seen[key] = {
                    "symbol": symbol,
                    "date": pd.Timestamp(str(date)[:10]),
                    "timing": str(report.get("timing") or "").lower(),
                    "verified": bool(report.get("verified")),
                }
    return pd.DataFrame(list(seen.values()))


def report(name: str, values: np.ndarray, hold: int, *, net: bool = True) -> None:
    values = values[np.isfinite(values)]
    if len(values) < 50:
        print(f"  {name:<38} too few ({len(values)})")
        return
    r = mean_significance(values, holding_periods=hold)
    gross = r.effect_size * 10000
    tail = f"  net {gross - ROUND_TRIP_BPS:>7.1f}" if net else ""
    print(
        f"  {name:<38} {gross:>8.1f} bps  t={r.t_statistic:>5.2f}  "
        f"p={r.p_value:>6.3f}  n={len(values):>4}{tail}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pre", type=int, default=5, help="sessions before day zero")
    ap.add_argument("--post", type=int, default=5, help="sessions after day zero")
    ap.add_argument("--all-names", action="store_true")
    args = ap.parse_args()

    hold = args.pre + args.post
    events = load_events()

    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    uf = pd.read_parquet(snapshots[-1])
    universe = {str(s).strip().upper() for s in uf.loc[uf["passed"], "symbol"].dropna()}
    if not args.all_names:
        events = events[events["symbol"].isin(universe)]
    print(f"{len(events):,} reports; hold = {args.pre} before + {args.post} after\n")

    spy = adjusted(pd.read_parquet(BARS / "SPY.parquet"))
    prices: dict[str, pd.DataFrame] = {}
    for symbol in sorted(events["symbol"].unique()):
        path = BARS / f"{symbol}.parquet"
        if path.exists():
            with contextlib.suppress(OSError, ValueError, KeyError):
                prices[symbol] = adjusted(pd.read_parquet(path))

    rows = []
    for row in events.itertuples(index=False):
        frame = prices.get(row.symbol)
        if frame is None:
            continue
        d = row.date.date()
        day0 = (
            (d if is_trading_day(d) else next_trading_day(d))
            if row.timing == "am"
            else next_trading_day(d)
        )
        pos = frame.index.searchsorted(pd.Timestamp(day0))
        if pos >= len(frame.index) or frame.index[pos] != pd.Timestamp(day0):
            continue
        entry = pos - args.pre
        if entry < 1:
            continue
        if float(frame["raw_close"].iloc[entry]) < MIN_PRICE:
            continue

        s = spy.index.searchsorted(frame.index[pos])
        if s >= len(spy.index) or spy.index[s] != frame.index[pos]:
            continue

        stock = open_return(frame, entry, pos + args.post)
        bench = open_return(spy, s - args.pre, s + args.post)
        # Placebo: same name, same rule, 61 sessions later.
        stock_p = open_return(frame, entry + 61, pos + args.post + 61)
        bench_p = open_return(spy, s - args.pre + 61, s + args.post + 61)

        rows.append(
            {
                "symbol": row.symbol,
                "day0": frame.index[pos],
                "verified": row.verified,
                "raw": stock,
                "excess": stock - bench,
                "placebo": stock_p - bench_p,
            }
        )

    panel = pd.DataFrame(rows).dropna(subset=["excess"])
    print(f"usable events: {len(panel):,} on {panel['day0'].nunique():,} dates\n")

    # Daily means, so overlapping windows are handled by the HAC estimator
    # rather than by pretending 47,000 events are independent.
    daily = panel.groupby("day0")["excess"].mean().dropna()
    raw_daily = panel.groupby("day0")["raw"].mean().dropna()

    print("HEADLINE")
    report("raw return (owns the market too)", raw_daily.to_numpy(), hold)
    report("excess over SPY  <- the decision", daily.to_numpy(), hold)

    print("\nPLACEBO  (same names, 61 sessions later, no report)")
    placebo = panel.dropna(subset=["placebo"]).groupby("day0")["placebo"].mean()
    report("excess over SPY", placebo.to_numpy(), hold)

    print("\nSPLIT-HALF")
    mid = daily.index[len(daily) // 2]
    report(f"first half  (to {mid.date()})", daily[daily.index <= mid].to_numpy(), hold)
    report(f"second half (from {mid.date()})", daily[daily.index > mid].to_numpy(), hold)

    print("\nCONCENTRATION")
    ordered = daily.sort_values(ascending=False)
    total = daily.sum()
    for k in (5, 10, 20):
        share = ordered.head(k).sum() / total if total else float("nan")
        print(f"  top {k:>2} of {len(daily)} dates: {share:>6.1%} of the total")
    report("excluding the best 10 dates", daily.drop(ordered.head(10).index).to_numpy(), hold)

    print("\nVERIFIED DATES ONLY  (a tentative date is a guess about timing)")
    v = panel[panel["verified"]].groupby("day0")["excess"].mean().dropna()
    report("excess over SPY", v.to_numpy(), hold)

    print(
        f"\nCost assumed {ROUND_TRIP_BPS}bps round trip. A long-only account earns"
        "\nthe excess-over-SPY line, net of that, and carries the announcement tail"
        "\nmeasured yesterday: 1.67x the probability of a -10% move."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
