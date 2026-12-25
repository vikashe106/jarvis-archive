"""Build an unbiased research universe and cache its history.

The problem this solves: liquidity screening needs price data, but downloading
every one of the ~17,000 securities listed on a past date is impractical. Some
subset has to be chosen, and *how* it is chosen decides whether every backtest
built on it is honest.

The rule here is a systematic alphabetical sample. Take every k-th ticker from
the point-in-time listed universe, sorted by symbol. Alphabetical position is
unrelated to subsequent returns, so the sample is unbiased with respect to
outcome, and dead names appear in proportion to their real frequency. That last
property is the whole point: the previous universe was hand-picked in 2026 and
contained no delistings at all across a decade.

Explicitly-named instruments (the benchmark, sector ETFs, hedges) are added on
top. Naming them is a design decision made a priori about what the system is
allowed to trade, not a selection made with knowledge of what performed -- the
distinction that matters is whether the choice could have been made in advance.

Usage:
    .venv\\Scripts\\python.exe scripts\\build_research_universe.py --sample 1200
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import time
from pathlib import Path

from jarvis.config import get_settings
from jarvis.providers.clients import TiingoClient
from jarvis.storage.bars import BarRepository
from jarvis.storage.universe import UniverseRepository

# Instruments the system is designed around, chosen a priori: the benchmark, the
# sector rotation set, and the long-only hedges available at this broker.
ALWAYS_INCLUDE = [
    "SPY", "QQQ", "IWM", "VOO", "DIA",
    "XLE", "XLF", "XLK", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    "TLT", "IEF", "SHY", "GLD", "SLV",
    "SH", "PSQ", "RWM",
]


def systematic_sample(symbols: list[str], target: int) -> list[str]:
    """Every k-th symbol alphabetically.

    Deterministic, so the universe is reproducible across runs -- a random
    sample would make two backtests of the same strategy disagree for reasons
    that have nothing to do with the strategy.
    """
    if target <= 0 or target >= len(symbols):
        return list(symbols)
    ordered = sorted(symbols)
    step = len(ordered) / target
    return [ordered[int(i * step)] for i in range(target)]


def build_candidate_list(
    universe: UniverseRepository, start: dt.date, end: dt.date, sample: int
) -> tuple[list[str], dict[str, int]]:
    """Names listed at any point in the window, systematically sampled."""
    frame = universe.tradeable()
    overlapping = frame[(frame["start_date"] <= end) & (frame["end_date"] >= start)]
    all_symbols = sorted(overlapping["ticker"].tolist())

    sampled = systematic_sample(all_symbols, sample)
    combined = sorted(set(sampled) | set(ALWAYS_INCLUDE))

    today = dt.date.today()
    dead_in_pool = int((overlapping["end_date"] < today - dt.timedelta(days=7)).sum())
    sampled_frame = overlapping[overlapping["ticker"].isin(combined)]
    dead_sampled = int(
        (sampled_frame["end_date"] < today - dt.timedelta(days=7)).sum()
    )

    stats = {
        "listed_in_window": len(all_symbols),
        "dead_in_window": dead_in_pool,
        "sampled": len(combined),
        "dead_sampled": dead_sampled,
    }
    return combined, stats


async def prefetch(
    symbols: list[str], start: dt.date, end: dt.date, concurrency: int
) -> dict[str, int]:
    settings = get_settings()
    bars = BarRepository(Path("data/historical"))

    done = {"n": 0, "rows": 0, "failed": 0, "empty": 0}
    total = len(symbols)
    started = time.perf_counter()

    def progress(symbol: str, report: dict) -> None:
        done["n"] += 1
        if report.get("status") == "failed":
            done["failed"] += 1
        elif report.get("added_rows", 0) == 0 and report.get("status") == "fetched":
            done["empty"] += 1
        done["rows"] += report.get("added_rows", 0)
        if done["n"] % 50 == 0 or done["n"] == total:
            elapsed = time.perf_counter() - started
            rate = done["n"] / elapsed if elapsed else 0
            remaining = (total - done["n"]) / rate if rate else 0
            print(
                f"  {done['n']:>5}/{total}  rows={done['rows']:>8,}  "
                f"failed={done['failed']}  empty={done['empty']}  "
                f"{rate:.1f}/s  eta {remaining/60:.1f}m",
                flush=True,
            )

    async with TiingoClient(settings) as client:
        await bars.ensure_many(
            client, symbols, start, end,
            concurrency=concurrency, on_progress=progress,
        )
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=1200)
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--end", default="2026-08-31")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)

    universe = UniverseRepository(Path("data/normalized"))
    symbols, stats = build_candidate_list(universe, start, end, args.sample)

    print("Research universe")
    print("=================")
    print(f"listed during {start}..{end}   {stats['listed_in_window']:,}")
    print(f"  of which now delisted        {stats['dead_in_window']:,} "
          f"({stats['dead_in_window'] / max(stats['listed_in_window'], 1):.1%})")
    print(f"systematic sample + core       {stats['sampled']:,}")
    print(f"  of which now delisted        {stats['dead_sampled']:,} "
          f"({stats['dead_sampled'] / max(stats['sampled'], 1):.1%})")
    print()
    print("The delisted share of the sample should roughly match the pool. If it")
    print("is near zero, the sample is survivorship-biased and every backtest")
    print("built on it will be optimistic.")
    print()

    result = asyncio.run(prefetch(symbols, start, end, args.concurrency))
    print()
    print(f"cached {result['rows']:,} rows across {len(symbols):,} symbols "
          f"({result['failed']} failed, {result['empty']} returned nothing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
