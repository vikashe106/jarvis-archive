"""Bring the bar store up to the last completed session for a set of names.

`backfill_bars.py` only fetches symbols the store does not hold at all. It is
the wrong tool for "the store is four sessions behind", which is the normal
state after a weekend: every symbol is present, every symbol is stale, and
nothing in that script looks at how current a held symbol is.

`ensure_many` already computes missing ranges per symbol, so this is a thin
driver over it. The reason it is a separate script rather than a flag is the
end date: refreshing to `today` on a holiday asks Tiingo for a session that
does not exist, and an empty answer gets recorded as "requested" so the real
bar is never fetched later. So the end date is the last completed session,
computed from the exchange calendar rather than assumed.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from jarvis.config import get_settings
from jarvis.providers.clients import TiingoClient
from jarvis.storage.bars import BarRepository

REPO = Path(__file__).resolve().parents[1]
BARS = REPO / "data/historical"


def last_completed_session(today: dt.date) -> dt.date:
    """Most recent session that has closed. Weekends and US holidays excluded."""
    try:
        from pandas.tseries.holiday import USFederalHolidayCalendar
        from pandas.tseries.offsets import CustomBusinessDay

        bday = CustomBusinessDay(calendar=USFederalHolidayCalendar())
    except Exception:  # pragma: no cover - pandas always ships these
        bday = pd.tseries.offsets.BDay()
    # Roll back one business day from today; if today is itself a session it is
    # still incomplete until the close, and a partial bar is worse than none.
    return (pd.Timestamp(today) - bday).date()


async def run(symbols: list[str], start: dt.date, end: dt.date, concurrency: int) -> None:
    store = BarRepository(BARS)
    client = TiingoClient(get_settings())
    began = time.time()
    done = {"n": 0, "rows": 0, "failed": 0}

    def progress(symbol: str, report: dict) -> None:
        done["n"] += 1
        if report.get("status") == "failed":
            done["failed"] += 1
        done["rows"] += int(report.get("added_rows") or 0)
        if done["n"] % 100 == 0:
            el = time.time() - began
            rate = done["n"] / max(el, 1e-9)
            print(
                f"  {done['n']:,}/{len(symbols):,}  rows={done['rows']:,}  "
                f"failed={done['failed']}  {rate:.1f}/s  "
                f"eta {(len(symbols)-done['n'])/max(rate,1e-9)/60:.1f}m",
                flush=True,
            )

    async with client:
        await store.ensure_many(
            client, symbols, start, end, concurrency=concurrency, on_progress=progress
        )
    print(
        f"\nrefreshed {len(symbols):,} symbols to {end}: "
        f"{done['rows']:,} rows added, {done['failed']} failed, "
        f"{(time.time()-began)/60:.1f} min"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", default="data/reference/investable_candidates.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lookback-days", type=int, default=420)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--extra", default="SPY", help="comma-separated always-include")
    args = ap.parse_args()

    end = last_completed_session(dt.date.today())
    start = end - dt.timedelta(days=args.lookback_days)

    frame = pd.read_csv(args.candidates)
    symbols = [str(s).strip().upper() for s in frame["symbol"]]
    if args.limit:
        symbols = symbols[: args.limit]
    for extra in (e.strip().upper() for e in args.extra.split(",") if e.strip()):
        if extra not in symbols:
            symbols.append(extra)

    print(f"refreshing {len(symbols):,} symbols over [{start} .. {end}]")
    asyncio.run(run(symbols, start, end, args.concurrency))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
