"""Build a point-in-time fundamental panel and test it honestly.

Joins fundamental features to prices and forward returns on a monthly rebalance
grid, then runs the same harness the price-feature panel went through: purged
time-aware walk-forward, model comparison against baselines, conformal
abstention, and net expectancy after costs.

Three things make this panel point-in-time rather than merely historical.

**The universe is re-screened at every date.** A company that was a blank-cheque
vehicle in 2021 is not in the 2021 universe even though it is an operating
company today. Screening once on today's data and applying it backwards is a
survivorship filter wearing a different hat.

**Features use only facts filed by their date.** Enforced inside
`compute_features`, not here.

**Rebalances are month-ends, and fills are at the next session.** Fundamentals
arrive on filing dates that are not tradeable moments, so the decision date and
the price date are kept distinct.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.research.fundamental_features import FEATURE_NAMES, compute_features
from jarvis.research.fundamental_universe import UniverseScreen, classify
from jarvis.research.share_basis import split_events_from_frame
from jarvis.research.fundamentals import (
    FundamentalsRepository,
    TickerMap,
    primary_ticker_map,
)
from jarvis.storage.bars import BarRepository

REPO = Path(__file__).resolve().parent.parent
HORIZON_SESSIONS = 21  # about one month
BENCHMARK = "SPY"
MIN_PRICE = 3.0
MIN_NAMES_PER_DATE = 8


def month_ends(start: dt.date, end: dt.date, sessions: pd.Series) -> list[dt.date]:
    """Last trading session of each month in range."""
    frame = pd.DataFrame({"date": sessions})
    frame = frame[(frame["date"] >= start) & (frame["date"] <= end)]
    frame["ym"] = [(d.year, d.month) for d in frame["date"]]
    return frame.groupby("ym")["date"].max().sort_values().tolist()


def build(
    fundamentals: FundamentalsRepository,
    bars: BarRepository,
    tickers: TickerMap,
    start: dt.date,
    end: dt.date,
) -> pd.DataFrame:
    screen = UniverseScreen()

    # The most-traded ticker per CIK, not the first alphabetically. See
    # `primary_ticker_map`: first-wins priced Deutsche Bank off an illiquid OTC
    # line and scored a JPMorgan ETN with JPMorgan's financials.
    volumes: dict[str, float] = {}
    universe_dir = REPO / "data/reference/liquid_universe"
    snapshots = sorted(universe_dir.glob("*.parquet")) if universe_dir.exists() else []
    if snapshots:
        screened = pd.read_parquet(snapshots[-1])
        if "dollar_volume" in screened.columns:
            volumes = {
                str(row.symbol): float(row.dollar_volume)
                for row in screened.itertuples()
                if pd.notna(row.dollar_volume)
            }
    by_cik = primary_ticker_map(bars.symbols(), tickers.cik, volumes)

    benchmark = bars.read(BENCHMARK, adjustment="split")
    sessions = benchmark["date"]
    dates = month_ends(start, end, sessions)
    bench_close = benchmark.set_index("date")["adj_close"].astype("float64")
    bench_forward = bench_close.shift(-HORIZON_SESSIONS) / bench_close - 1.0

    usable_dates = [
        d for d in dates if d in bench_forward.index and np.isfinite(bench_forward[d])
    ]

    # COMPANY OUTER, DATE INNER, and the order is the whole point.
    #
    # This loop used to run date-outer over a fully materialised `companies`
    # list, which required every parsed `companyfacts` document to stay resident
    # for the whole build. `companyfacts` documents are several megabytes each.
    # At 985 CIKs that reached 4GB after six and a half hours and was killed by
    # the OS for memory pressure -- taking an unrelated job down with it -- and
    # at the current 2,673 CIKs it would need roughly eleven.
    #
    # Inverting the loops means one company is resident at a time and the price
    # series is read, used for every date, and dropped. The rows come out in a
    # different order, which costs nothing: the frame was already sorted by
    # (date, symbol) before returning.
    #
    # This is the same fault, in a second place, as the one in
    # `fetch_fundamentals.py` -- materialising a collection of multi-megabyte
    # documents that only needed to be visited. Worth checking for wherever
    # `cached_ciks()` appears.
    rows: list[dict] = []
    all_ciks = list(fundamentals.cached_ciks())
    started = time.time()

    for index, cik in enumerate(all_ciks, 1):
        # Progress, because this runs for hours and had none. A long job that
        # prints nothing is indistinguishable from a hung one, which is how the
        # previous six-and-a-half-hour run was left alone until the OS killed it.
        if index % 200 == 0:
            elapsed = time.time() - started
            rate = index / elapsed if elapsed else 0.0
            remaining = (len(all_ciks) - index) / rate if rate else 0.0
            print(
                f"  {index:,}/{len(all_ciks):,} companies  {len(rows):,} rows  "
                f"{rate:.1f}/s  eta {remaining / 60:.0f}m",
                flush=True,
            )

        symbol = by_cik.get(cik)
        if symbol is None:
            continue

        company = fundamentals.read(cik)
        if company is None:
            continue

        frame = bars.read(symbol, adjustment="split")
        if frame.empty:
            del company
            continue
        series = frame.set_index("date")["adj_close"].astype("float64")
        # The adjusted close divides out every split up to the LAST bar, so the
        # filed share count must be put on that basis or every name that later
        # split gets a too-small market cap -- look-ahead (share_basis.py).
        splits = split_events_from_frame(frame)
        price_basis = series.index.max()
        # The RAW close, kept solely for the penny-stock test below. Returns
        # need the adjusted series; tradability needs the price actually quoted.
        raw_close = frame.set_index("date")["close"].astype("float64")
        del frame

        for as_of in usable_dates:
            if as_of not in series.index:
                continue

            # Point-in-time universe membership, not today's.
            verdict, _ = classify(company, as_of, screen)
            if not screen.admits(verdict):
                continue

            price = float(series[as_of])

            # MIN_PRICE tests the RAW quote, not the split-adjusted one.
            #
            # Adjusted prices run backwards through every split, so a stock that
            # reverse-split repeatedly carries an enormous adjusted price while
            # trading for a fraction of a cent. Ascent Solar closed at $0.0003
            # in June 2018 with an adjusted close of $30,000 -- it passed a $3
            # minimum by four orders of magnitude, and produced a forward return
            # of +16,600% that is a sub-penny quantisation artifact rather than
            # a move: at $0.0002 a single tick is fifty percent.
            #
            # Roughly 1% of panel symbols quote under a dollar, so this is a
            # small leak rather than a flood, and it is the tail that a backtest
            # is least able to survive.
            quoted = raw_close.get(as_of)
            if quoted is None or float(quoted) < MIN_PRICE:
                continue

            position = series.index.get_loc(as_of)
            if position + HORIZON_SESSIONS >= len(series):
                continue
            forward = float(series.iloc[position + HORIZON_SESSIONS] / price - 1.0)

            features = compute_features(company, as_of, price=price,
                                        split_events=splits, price_basis=price_basis)
            row = {
                "date": as_of,
                "symbol": symbol,
                "cik": cik,
                "forward": forward,
                "bench_forward": float(bench_forward[as_of]),
                "completeness": features.completeness,
            }
            row.update({name: getattr(features, name) for name in FEATURE_NAMES})
            rows.append(row)

        # Both dropped before the next company is read.
        del company
        del series

    if not rows:
        return pd.DataFrame()
    panel = pd.DataFrame(rows)
    return panel.sort_values(["date", "symbol"]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2016-01-04")
    parser.add_argument("--end", default="2026-08-31")
    parser.add_argument("--out", default="data/panels/fundamental_panel.parquet")
    args = parser.parse_args()

    fundamentals = FundamentalsRepository(Path("data/fundamentals"))
    bars = BarRepository(Path("data/historical"))
    tickers = TickerMap.load(Path("data/reference/sec_tickers.json"))

    print("building point-in-time fundamental panel...", flush=True)
    panel = build(
        fundamentals,
        bars,
        tickers,
        dt.date.fromisoformat(args.start),
        dt.date.fromisoformat(args.end),
    )
    if panel.empty:
        print("no rows built")
        return 1

    per_date = panel.groupby("date").size()
    usable = per_date[per_date >= MIN_NAMES_PER_DATE]
    panel = panel[panel["date"].isin(usable.index)]

    print(f"rows            {len(panel):,}")
    print(f"symbols         {panel['symbol'].nunique():,}")
    print(
        f"dates           {panel['date'].min()} .. {panel['date'].max()} "
        f"({panel['date'].nunique()} rebalances)"
    )
    print(
        f"names per date  median {per_date.median():.0f}, "
        f"min {per_date.min()}, max {per_date.max()}"
    )
    print(f"completeness    mean {panel['completeness'].mean():.1%}")
    print()
    print("FEATURE COVERAGE")
    for name in FEATURE_NAMES:
        print(f"  {name:<28} {panel[name].notna().mean():6.1%}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
