"""Fetch SEC company facts for a named list of symbols, most liquid first.

`fetch_fundamentals.py` walks `bars.symbols()` alphabetically and takes the
first N. That is the right sampling rule for research -- alphabetical position
is unrelated to returns, so it biases nothing -- and the wrong one for building
a *buy list*, where the names that matter are the ones actually tradeable at
size. Taking 800 alphabetically gets you through the A's and B's.

This takes the liquidity-ranked candidate file instead, so an interrupted run
still leaves the most investable names cached.

SEC fair access is 10 requests/second with a declared User-Agent. Concurrency
is deliberately well under that: `companyfacts` documents are several megabytes
each, so bandwidth binds long before the rate limit does, and being a good
citizen on a free primary source costs nothing here.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from jarvis.config import get_settings
from jarvis.providers.clients import SecEdgarClient
from jarvis.research.fundamentals import FundamentalsRepository, TickerMap

REPO = Path(__file__).resolve().parents[1]
FUNDAMENTALS_ROOT = REPO / "data/fundamentals"
TICKER_MAP_PATH = REPO / "data/reference/sec_tickers.json"


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", default="data/reference/investable_candidates.csv")
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    import json

    mapping = TickerMap.from_payload(json.loads(TICKER_MAP_PATH.read_text(encoding="utf-8")))
    repo = FundamentalsRepository(FUNDAMENTALS_ROOT)

    frame = pd.read_csv(args.candidates)
    symbols = [str(s).strip().upper() for s in frame["symbol"]][: args.limit]

    todo = []
    for s in symbols:
        cik = mapping.cik(s)
        if cik is None:
            continue
        if repo.has(cik) and not args.refresh:
            continue
        todo.append((s, cik))

    print(f"{len(symbols):,} candidates -> {len(todo):,} to fetch "
          f"({len(symbols) - len(todo):,} cached or unmapped)")

    counts = {"ok": 0, "nofacts": 0, "failed": 0}
    began = time.time()
    sem = asyncio.Semaphore(args.concurrency)

    async with SecEdgarClient(get_settings()) as client:

        async def one(symbol: str, cik: str) -> None:
            async with sem:
                try:
                    payload = await client.get_company_facts(cik)
                except Exception as exc:
                    counts["failed"] += 1
                    print(f"  {symbol:<8} FAILED {type(exc).__name__}: {str(exc)[:70]}")
                    return
                if not payload.get("facts"):
                    counts["nofacts"] += 1  # ETFs and trusts file no XBRL facts
                    return
                repo.write(cik, payload)
                counts["ok"] += 1
                n = sum(counts.values())
                if n % 50 == 0:
                    el = time.time() - began
                    rate = n / max(el, 1e-9)
                    print(
                        f"  {n}/{len(todo)}  ok={counts['ok']} "
                        f"nofacts={counts['nofacts']} failed={counts['failed']}  "
                        f"{rate:.1f}/s  eta {(len(todo)-n)/max(rate,1e-9)/60:.1f}m",
                        flush=True,
                    )

            await asyncio.sleep(0.1)

        await asyncio.gather(*(one(s, c) for s, c in todo))

    print(
        f"\nfetched {counts['ok']}, no XBRL facts {counts['nofacts']} "
        f"(funds/trusts), failed {counts['failed']}, "
        f"{(time.time()-began)/60:.1f} min"
    )
    print(f"cache now holds {len(list(repo.cached_ciks())):,} companies")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
