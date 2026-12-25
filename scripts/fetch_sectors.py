"""Pull SIC codes from SEC EDGAR and derive sector membership.

Wave 1, step 1. `max_sector_pct` in risk_policy.yaml has never been enforceable
because nothing knew what sector anything was in. SEC `submissions` carries
`sic` and `sicDescription` per filer, for free, and the CIK map is already
cached.

One call per company, cached and safe to re-run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.config import get_settings
from jarvis.providers.clients import SecEdgarClient
from jarvis.providers.sic import sector_for
from jarvis.research.fundamentals import TickerMap
from jarvis.storage.bars import BarRepository

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data/reference/sectors.json"


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", type=int, default=1200)
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args()

    settings = get_settings()
    tickers = TickerMap.load(REPO / "data/reference/sec_tickers.json")
    bars = BarRepository(REPO / "data/historical")

    known: dict = {}
    if OUT.exists():
        known = json.loads(OUT.read_text(encoding="utf-8"))

    wanted = [
        s for s in bars.symbols()
        if tickers.cik(s) and s not in known
    ][: args.symbols]
    print(f"{len(known)} cached, fetching {len(wanted)}")

    semaphore = asyncio.Semaphore(args.concurrency)
    done = {"n": 0}

    async with SecEdgarClient(settings) as client:

        async def one(symbol: str) -> None:
            async with semaphore:
                cik = tickers.cik(symbol)
                try:
                    payload = await client.get_submissions(cik)
                except Exception:
                    payload = {}
                sic = payload.get("sic")
                known[symbol] = {
                    "cik": cik,
                    "sic": str(sic or ""),
                    "sic_description": str(payload.get("sicDescription") or ""),
                    "sector": sector_for(sic),
                    "name": str(payload.get("name") or ""),
                }
                done["n"] += 1
                if done["n"] % 100 == 0:
                    print(f"  {done['n']}/{len(wanted)}")

        await asyncio.gather(*(one(s) for s in wanted))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(known), encoding="utf-8")

    counts = Counter(v["sector"] for v in known.values())
    total = len(known)
    resolved = total - counts.get("UNKNOWN", 0)
    print(f"\n{total:,} symbols, {resolved:,} with a sector ({resolved/total:.1%})")
    for sector, n in counts.most_common():
        print(f"  {sector:<24} {n:>5}")
    print(f"\nwritten to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
