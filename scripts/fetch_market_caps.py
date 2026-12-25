"""Pull daily market capitalisation from Tiingo for the research universe.

**THIS ENDPOINT IS LIMITED TO THE DOW 30 ON THE CURRENT PLAN. Measured
2026-09-17.** Anything outside the Dow returns HTTP 400:

    "Free and Power plans are limited to the DOW 30. If you would like access
     to all supported tickers, then please E-mail support@tiingo.com to get the
     Fundamental Data API added as an add-on service."

A run over the top 25 names by dollar volume fetched 2 and got nothing for 23.
The original note below claimed the endpoint was "verified entitled and
populated" on the strength of AAPL -- a Dow constituent, and therefore the one
sample that could not have revealed the limit. Generalising from it was the
mistake; the note is kept rather than deleted because the reasoning is the
useful part.

The script still works and is still worth running for the 30 names it covers.
It is not a path to market caps for the wider universe, and no amount of
re-running will make it one. For reporting currency and ADR flags across the
whole universe -- which is what the FX guard in `jarvis/apex/filers.py` actually
needs -- use `scripts/fetch_filer_meta.py`, whose endpoint is not restricted.

Original note: AAPL returns a real `marketCap` of 4,572,173,922,800 on
2026-08-20 alongside `peRatio` and `pbRatio`. This is the size control the
fundamental research lacked, and the absence of it was the largest unexplained
term in that rejection.

One call per ticker, so this is bounded by ticker count rather than history
length. Cached and safe to re-run.

**Targeting matters because this provider is the only paid one.**
`bars.symbols()` is 31,206 entries and most of them are delisted shells,
warrants and preferred lines that will never be ranked. Spending a paid call on
each to learn that it has no fundamentals is the definition of waste, so
`--universe` restricts the fetch to names that passed the liquidity screen.
Without it the default order is alphabetical, which means the budget is spent on
whatever happens to start with "A".

**Why this data is worth paying for twice over.** Its first use is the size
control the fundamental research lacked. Its second is a fix for ledger entry
46: Tiingo computes `marketCap` in USD regardless of the currency a company
files in, so comparing a SEC-derived earnings yield against Tiingo's own
`peRatio` detects a foreign-currency error directly rather than inferring it
from a ratio looking too large. That turns a heuristic into a measurement.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
from pathlib import Path

import pandas as pd

from jarvis.config import get_settings
from jarvis.providers.clients import TiingoClient
from jarvis.providers.reference import ReferenceRepository
from jarvis.storage.bars import BarRepository

REFERENCE_ROOT = Path("data/reference")
METRIC_COLUMNS = ("marketCap", "enterpriseVal", "peRatio", "pbRatio")


def to_frame(payload: list[dict]) -> pd.DataFrame:
    rows = []
    for row in payload or []:
        raw = str(row.get("date", ""))[:10]
        try:
            date = dt.date.fromisoformat(raw)
        except ValueError:
            continue
        record: dict[str, object] = {"date": date}
        for column in METRIC_COLUMNS:
            value = row.get(column)
            record[column] = float(value) if value is not None else None
        rows.append(record)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["date", *METRIC_COLUMNS])


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--symbols", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument(
        "--universe",
        default=None,
        help=(
            "Path to a liquid-universe parquet. Restricts the fetch to names "
            "that passed its screen, so paid calls are not spent on delisted "
            "shells. Without it the fetch walks bars.symbols() alphabetically."
        ),
    )
    args = parser.parse_args()

    settings = get_settings()
    repository = ReferenceRepository(REFERENCE_ROOT)
    bars = BarRepository(Path("data/historical"))

    already = set(repository.cached_metrics())

    if args.universe:
        screened = pd.read_parquet(args.universe)
        passing = screened[screened["passed"]]
        # Largest first: if the budget or the night runs out early, the names
        # that stopped are the ones least likely to be ranked anyway.
        if "dollar_volume" in passing.columns:
            passing = passing.sort_values("dollar_volume", ascending=False)
        candidates = [str(s) for s in passing["symbol"]]
        print(f"universe {args.universe}: {len(candidates)} passing names")
    else:
        candidates = list(bars.symbols())

    wanted = [s for s in candidates if s not in already][: args.symbols]
    print(f"{len(already)} cached, fetching {len(wanted)}")

    semaphore = asyncio.Semaphore(args.concurrency)
    done = {"n": 0, "ok": 0, "empty": 0}

    async with TiingoClient(settings) as client:

        async def one(symbol: str) -> None:
            async with semaphore:
                try:
                    payload, _ = await client._get(
                        f"/tiingo/fundamentals/{symbol}/daily",
                        params={"startDate": args.start},
                    )
                except Exception:
                    # A ticker without fundamentals entitlement or coverage is
                    # normal, not an error worth stopping for.
                    payload = []
                frame = to_frame(payload if isinstance(payload, list) else [])
                if frame.empty:
                    done["empty"] += 1
                else:
                    repository.write_metrics(symbol, frame)
                    done["ok"] += 1
                done["n"] += 1
                if done["n"] % 50 == 0:
                    print(f"  {done['n']}/{len(wanted)}  ok={done['ok']}")

        await asyncio.gather(*(one(s) for s in wanted))

    print(f"\nfetched {done['ok']}, no data {done['empty']}")
    cached = repository.cached_metrics()
    print(f"market-cap coverage: {len(cached)} tickers cached")
    if cached:
        sample = repository.read_metrics(cached[0])
        print(f"  sample {cached[0]}: {len(sample)} rows, "
              f"{sample['date'].min()} .. {sample['date'].max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
