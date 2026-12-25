"""Fetch daily bars: new names the store lacks, and fresh tails for ones it has.

**The refresh half exists because its absence was a silent, compounding bug.**
`targets()` selects `live[~live["ticker"].isin(have)]` -- only tickers the store
does NOT already hold. That is correct for backfilling new names and it means
the store could never be brought up to date: every symbol was frozen at whatever
date it happened to be downloaded, and the gap widened by one session a day
without anything reporting a failure.

Measured 2026-09-17: the `overnight_bars` scheduled job had run four times and
succeeded every time, while SPY, QQQ, AAPL, RKLB and VST all still ended on
2026-09-04 and VOO on 2026-08-31. Thirteen days stale, four consecutive
successes, no error anywhere. Everything computed downstream -- every moving
average, every volatility, every trend comparison, and the APEX scan that is
supposed to run every thirty minutes -- was reasoning about a fortnight-old
market.

`BarRepository.ensure` was always able to fix this: it computes the missing
ranges for [start, end] and fetches only those, so extending a symbol costs the
eight or twelve rows it is short rather than a full re-download. Nothing was
calling it that way. `--refresh` does.

The bar store was built by `build_research_universe.py`, which takes a
systematic alphabetical sample. That was the right call for unbiased *research*
-- alphabetical position is unrelated to subsequent returns, so the sample does
not tilt any measured result, and dead names appear at their true frequency.

It is the wrong basis for a *tradeable* universe. A sample cannot be traded: the
liquid universe built on it was missing JNJ, XOM, WMT, PG, CVX and PFE, not
because they failed a screen but because nobody had downloaded them. A screen
can only reject what it can see.

So this fetches the rest, ordered by how likely a name is to survive the
liquidity screen at all, which is almost entirely a question of venue. Ordering
matters because the run is long and may be interrupted: major-exchange names
first means the useful half of the work is done first.

**On the exchange ordering and survivorship.** `UniverseRepository` refuses to
filter a *historical* universe by exchange, because the column records a
security's venue today and a company that failed and fell to the pink sheets
would silently vanish from every past universe. That objection does not apply to
deciding what to download for a name that is listed *right now* -- its current
venue is a current fact. The residual risk is real but narrow and worth naming:
a name that was liquid on NASDAQ in 2024 and has since fallen to PINK sorts late
here, and if the run is stopped early it will be missing from the 2024 universe.
Running to completion removes the risk entirely, which is why the default is to
fetch everything rather than to stop at the major exchanges.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.config import get_settings
from jarvis.providers.clients import TiingoClient
from jarvis.providers.market.eodhd import EodhdClient
from jarvis.storage.bars import BarRepository
from jarvis.storage.universe import UniverseRepository

REPO = Path(__file__).resolve().parent.parent
BARS = REPO / "data/historical"
UNIVERSE = REPO / "data/normalized"

# Ordered by the chance a name on it clears a $5m/day, $5 screen.
VENUE_RANK = {
    "NYSE": 0,
    "NASDAQ": 0,
    "NYSE ARCA": 0,
    "BATS": 1,
    "AMEX": 1,
    "NYSE MKT": 1,
    "NYSE American": 1,
}


def stale_targets(
    universe_path: Path | None, stale_days: int, limit: int | None
) -> list[str]:
    """Held symbols whose last bar is older than `stale_days`, freshest last.

    Restricted to a liquid universe by default because refreshing all 31,206
    held symbols is 31,206 provider calls to bring delisted shells up to a date
    on which they did not trade. The names that matter are the ones that could
    be ranked.
    """
    store = BarRepository(BARS)
    held = set(store.symbols())

    if universe_path is not None:
        screened = pd.read_parquet(universe_path)
        passing = screened[screened["passed"]]
        if "dollar_volume" in passing.columns:
            passing = passing.sort_values("dollar_volume", ascending=False)
        candidates = [str(sym) for sym in passing["symbol"] if str(sym) in held]
    else:
        candidates = sorted(held)

    cutoff = dt.date.today() - dt.timedelta(days=stale_days)
    stale: list[str] = []
    for symbol in candidates:
        try:
            frame = pd.read_parquet(
                BARS / "daily" / f"{symbol}.parquet", columns=["date"]
            )
        except (OSError, ValueError, KeyError):
            continue
        if frame.empty:
            continue
        last = frame["date"].iloc[-1]
        if isinstance(last, str):
            last = dt.date.fromisoformat(last[:10])
        elif hasattr(last, "date"):
            last = last.date()
        if last < cutoff:
            stale.append(symbol)
        if limit and len(stale) >= limit:
            break
    return stale


def targets(limit: int | None, major_only: bool) -> list[str]:
    repo = UniverseRepository(UNIVERSE)
    frame = repo.tradeable()
    as_of = frame["end_date"].max()
    live = frame[(frame["start_date"] <= as_of) & (frame["end_date"] >= as_of)]

    have = set(BarRepository(BARS).symbols())
    missing = live[~live["ticker"].isin(have)].copy()

    missing["rank"] = missing["exchange"].map(VENUE_RANK).fillna(9).astype(int)
    # Warrants, units and preferreds carry a suffix and are not what a swing
    # equity strategy trades; they sort last rather than being dropped, so a
    # complete run still holds them.
    missing["rank"] += missing["ticker"].str.contains("-", regex=False).astype(int) * 2
    missing = missing.sort_values(["rank", "ticker"])

    if major_only:
        missing = missing[missing["rank"] <= 2]
    out = missing["ticker"].tolist()
    return out[:limit] if limit else out


async def run(
    symbols: list[str], start: dt.date, concurrency: int, source: str = "tiingo"
) -> None:
    store = BarRepository(BARS)
    client = (EodhdClient if source == "eodhd" else TiingoClient)(get_settings())
    began = time.time()
    done = {"n": 0, "ok": 0, "rows": 0}

    def progress(symbol: str, report: dict) -> None:
        done["n"] += 1
        if report.get("status") != "failed":
            done["ok"] += 1
            done["rows"] += int(report.get("added_rows") or 0)
        if done["n"] % 250 == 0:
            elapsed = time.time() - began
            rate = done["n"] / max(elapsed, 1e-9)
            left = (len(symbols) - done["n"]) / max(rate, 1e-9)
            print(
                f"  {done['n']:,}/{len(symbols):,}  ok={done['ok']:,}  "
                f"rows={done['rows']:,}  {rate:.1f}/s  eta {left / 60:.0f}m",
                flush=True,
            )

    async with client:
        await store.ensure_many(
            client,
            symbols,
            start,
            concurrency=concurrency,
            on_progress=progress,
        )

    elapsed = time.time() - began
    print(
        f"\ndone: {done['ok']:,}/{len(symbols):,} fetched, "
        f"{done['rows']:,} rows, {elapsed / 60:.1f} min"
    )
    print(f"bar store now holds {len(store.symbols()):,} symbols")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="extend symbols the store ALREADY holds up to today, instead of "
        "fetching new ones. Without this the store can never become current.",
    )
    parser.add_argument(
        "--universe",
        default=None,
        help="liquid-universe parquet, used with --refresh to avoid spending "
        "calls bringing delisted shells up to date",
    )
    parser.add_argument(
        "--stale-days",
        type=int,
        default=2,
        help="with --refresh, only touch symbols whose last bar is older than "
        "this many days",
    )
    parser.add_argument(
        "--major-only",
        action="store_true",
        help="stop at the major US exchanges; see the module docstring for the "
        "narrow survivorship risk this leaves behind",
    )
    parser.add_argument(
        "--source",
        choices=("tiingo", "eodhd"),
        default="tiingo",
        help="bar provider. eodhd (needs EODHD_API_KEY) also serves delisted "
        "listings; both write the same raw-price schema",
    )
    args = parser.parse_args()

    if args.refresh:
        symbols = stale_targets(
            Path(args.universe) if args.universe else None,
            args.stale_days,
            args.limit or None,
        )
        if not symbols:
            print("nothing stale")
            return 0
        print(
            f"{len(symbols):,} held symbols are stale by more than {args.stale_days} days"
        )
        print(f"first 10: {symbols[:10]}")
        print()
        asyncio.run(run(symbols, dt.date.fromisoformat(args.start), args.concurrency, args.source))
        return 0

    symbols = targets(args.limit or None, args.major_only)
    if not symbols:
        print("nothing missing")
        return 0

    print(f"{len(symbols):,} symbols to fetch from {args.start}")
    print(f"first 10: {symbols[:10]}\n")
    asyncio.run(run(symbols, dt.date.fromisoformat(args.start), args.concurrency, args.source))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
