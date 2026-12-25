"""Build dated liquid-universe snapshots from stored bars.

Each snapshot is screened using only bars dated on or before its own date, so a
run today produces the same 2024-06-28 universe it would have produced in June
2024 -- which is the only property that makes the result usable in a backtest.

    python scripts/build_liquid_universe.py --dates 2024-06-28 2024-12-31
    python scripts/build_liquid_universe.py --quarterly --since 2023-01-01
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from itertools import pairwise
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.storage.bars import BarRepository
from jarvis.storage.liquid_universe import (
    LiquidityCriteria,
    LiquidUniverseRepository,
    Snapshot,
    screen_symbol,
)

REPO = Path(__file__).resolve().parent.parent
BARS = REPO / "data/historical"
SNAPSHOTS = REPO / "data/reference/liquid_universe"


def quarter_ends(since: dt.date, until: dt.date) -> list[dt.date]:
    return [d.date() for d in pd.date_range(since, until, freq="QE")]


def build(
    dates: list[dt.date],
    criteria: LiquidityCriteria,
    *,
    limit: int | None = None,
) -> list[Snapshot]:
    bars = BarRepository(BARS)
    store = LiquidUniverseRepository(SNAPSHOTS)
    symbols = sorted(bars.symbols())
    if limit:
        symbols = symbols[:limit]

    print(f"screening {len(symbols):,} symbols over {len(dates)} date(s)")
    print(f"criteria: {criteria.describe()}\n")

    # One read per symbol, screened against every date. Reading 9,000 parquet
    # files once and holding one frame at a time is the difference between a
    # few minutes and an afternoon; holding them all at once would not fit.
    # Tuples, not dicts: 42 dates x 31k symbols of dicts exhausted memory on
    # the 8 GB PC (2026-09-25). A tuple row is a fraction of the size.
    columns = ("symbol", "passed", "reason", "last_bar", "price", "dollar_volume",
               "spread_bps", "history_days", "completeness", "error")
    rows: dict[dt.date, list[tuple]] = {d: [] for d in dates}
    for i, symbol in enumerate(symbols, 1):
        if i % 1000 == 0:
            print(f"  {i:,}/{len(symbols):,}", flush=True)
        try:
            frame = bars.read(symbol, adjustment="split", adjust_ohlc=True)
            # Point-in-time price for the price and dollar-volume screens (see
            # screen_symbol): the adjusted read replaces close with adj_close.
            raw = bars.read(symbol, adjustment="none")
            frame = frame.assign(raw_close=raw["close"].to_numpy())
        except Exception as exc:  # a corrupt file must not stop the build
            err = str(exc)[:80]
            for date in dates:
                rows[date].append((symbol, False, "no_bars", None, None, None, None, None, None, err))
            continue
        for date in dates:
            m = screen_symbol(symbol, frame, date, criteria)
            rows[date].append((m.symbol, m.passed, m.reason, m.last_bar, m.price, m.dollar_volume,
                               m.spread_bps, m.history_days, m.completeness, None))
        del frame

    out = []
    for date in dates:
        frame = pd.DataFrame.from_records(rows.pop(date), columns=columns)
        if frame["error"].isna().all():
            frame = frame.drop(columns=["error"])
        kept = frame[frame["passed"]]
        snapshot = Snapshot(
            as_of=date,
            criteria=criteria,
            symbols=sorted(kept["symbol"].tolist()),
            rejected=frame[~frame["passed"]]["reason"].value_counts().to_dict(),
            metrics=frame,
            candidates=len(frame),
        )
        store.write(snapshot)
        out.append(snapshot)
        print()
        print(snapshot.render())
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", nargs="*", default=[])
    parser.add_argument("--quarterly", action="store_true")
    parser.add_argument("--since", default="2023-03-31")
    parser.add_argument("--until", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-dollar-volume", type=float, default=5_000_000.0)
    parser.add_argument("--min-price", type=float, default=5.0)
    parser.add_argument("--max-spread-bps", type=float, default=100.0)
    args = parser.parse_args()

    until = dt.date.fromisoformat(args.until) if args.until else dt.date.today()
    if args.quarterly:
        dates = quarter_ends(dt.date.fromisoformat(args.since), until)
    else:
        dates = [dt.date.fromisoformat(d) for d in args.dates]
    if not dates:
        parser.error("give --dates or --quarterly")

    criteria = LiquidityCriteria(
        min_price=args.min_price,
        min_dollar_volume=args.min_dollar_volume,
        max_spread_bps=args.max_spread_bps,
    )
    snapshots = build(dates, criteria, limit=args.limit or None)

    if len(snapshots) > 1:
        store = LiquidUniverseRepository(SNAPSHOTS)
        print("\n\nTURNOVER BETWEEN SNAPSHOTS")
        print("=" * 66)
        print(f"  {'period':<26}{'size':>7}{'in':>7}{'out':>7}{'churn':>9}")
        suspect = []
        for a, b in pairwise(snapshots):
            t = store.turnover(a.as_of, b.as_of)
            flag = ""
            # A universe that grows by half in one quarter is not a market
            # event. It means the bar store's coverage changes at that date --
            # typically because a backfill started there, so names before it
            # exist only for whatever subset was fetched earlier. Screening is
            # honest; the data underneath it is not uniform in time, and a
            # snapshot built on the thin side is drawn from a selected
            # population. This is exactly what four 2015 snapshots looked like
            # when the bar store had only 12% coverage before 2015-01-01.
            if t["size_from"] and t["size_to"] / t["size_from"] > 1.5:
                flag = "   <-- COVERAGE STEP, not a market event"
                suspect.append(b.as_of)
            print(
                f"  {a.as_of!s} -> {b.as_of!s}  {t['size_to']:>5,}"
                f"{t['entered']:>7,}{t['exited']:>7,}{t['turnover']:>8.1%}{flag}"
            )

        if suspect:
            print()
            print("  WARNING: the universe more than doubles at "
                  f"{', '.join(str(d) for d in suspect)}.")
            print("  Snapshots BEFORE that date are drawn from whatever subset of")
            print("  names had bars then, which is a selected population rather")
            print("  than the market. Do not build a panel across the step -- start")
            print("  it at the later date, or backfill bars further and rebuild.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
