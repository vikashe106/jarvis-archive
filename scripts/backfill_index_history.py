"""Extend index history back to inception, for the timing study.

The stored bars start in 2012. For a cross-sectional study that is ample; for a
*timing* study it is close to useless, because 2012-2026 contains one regime --
a long bull market with three brief drawdowns -- and a trend rule's entire claim
is about what it does in a sustained bear market. Testing one on this window
measures the cost of the insurance and never the payout.

Tiingo carries SPY from its 1993 inception, which adds the 2000-2002 dot-com
bust and the 2007-2009 financial crisis: two full peak-to-trough cycles the
existing window does not contain. That roughly triples the sample and, more
importantly, changes what the sample is *of*.

Written to a separate directory rather than over data/historical/daily, because
the cross-sectional panels were built against those files and silently changing
their span would invalidate work that has already been done.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.config import get_settings
from jarvis.providers.clients import TiingoClient
from jarvis.storage.bars import normalize_tiingo_rows

OUT = Path("data/historical/index_long")

# Chosen for the roles a timing rule needs, not searched over.
TICKERS = {
    "SPY": "the benchmark and the risky asset",
    "QQQ": "mega-cap concentration, the alternative risky asset",
    "IWM": "small caps, for a size-tilt comparison",
    "TLT": "long treasuries, the classic defensive leg",
    "IEF": "intermediate treasuries, a shorter-duration defensive leg",
    "SHY": "short treasuries, a cash proxy that actually earns something",
    "GLD": "gold, an uncorrelated defensive leg",
}


async def fetch(symbol: str, start: dt.date, end: dt.date) -> pd.DataFrame | None:
    settings = get_settings()
    client = TiingoClient(settings)
    try:
        rows = await client.get_daily_prices(symbol, start, end)
    finally:
        await client.aclose()
    if not rows:
        return None
    return normalize_tiingo_rows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="1990-01-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    args = ap.parse_args()

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    OUT.mkdir(parents=True, exist_ok=True)

    for symbol, role in TICKERS.items():
        frame = asyncio.run(fetch(symbol, start, end))
        if frame is None or frame.empty:
            print(f"  {symbol:<5} no data")
            continue
        path = OUT / f"{symbol}.parquet"
        frame.to_parquet(path, index=False)
        print(
            f"  {symbol:<5} {len(frame):>6,} bars  "
            f"{frame['date'].min()} -> {frame['date'].max()}   {role}"
        )

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
