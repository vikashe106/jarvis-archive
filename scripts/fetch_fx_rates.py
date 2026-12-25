"""Download the daily FX rates that close ledger 46.

One FRED series per currency the value screen currently discards, oriented to
USD-per-unit on the way in and cached to `data/reference/fx_rates.json`.

Free, and already wired: FRED needs no new subscription and `FredClient` is
already a configured provider. Ledger 46 recorded that fixing the currency
defect needed data the repo did not hold; that was wrong, and this is the proof.

Usage:

    .\\.venv\\Scripts\\python.exe scripts\\fetch_fx_rates.py
    .\\.venv\\Scripts\\python.exe scripts\\fetch_fx_rates.py --start 2010-01-01
    .\\.venv\\Scripts\\python.exe scripts\\fetch_fx_rates.py --check
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from jarvis.research.fx import (  # noqa: E402
    FX_SERIES,
    load_fx_table,
    orient_observations,
    save_fx_table,
)

#: Far enough back to cover the fundamentals cache, which starts around 2009.
DEFAULT_START = dt.date(2009, 1, 1)


async def fetch(start: dt.date, end: dt.date) -> dict[str, dict[dt.date, float]]:
    from jarvis.config import Settings
    from jarvis.providers.clients import FredClient

    client = FredClient(Settings())
    if not client.has_credential:
        raise SystemExit("FRED_API_KEY is not set")

    rates: dict[str, dict[dt.date, float]] = {}
    try:
        for currency, series in FX_SERIES.items():
            try:
                observations = await client.get_observations(
                    series.series_id, start=start, end=end
                )
            except Exception as exc:
                print(f"  {currency:<4} {series.series_id:<9} FAILED: {str(exc)[:70]}")
                continue
            oriented = orient_observations(currency, observations)
            rates[currency] = oriented
            if oriented:
                newest = max(oriented)
                print(
                    f"  {currency:<4} {series.series_id:<9} {len(oriented):>6,} days  "
                    f"latest {newest} = {oriented[newest]:.6f} USD/{currency.upper()}"
                )
            else:
                print(f"  {currency:<4} {series.series_id:<9} no usable observations")
    finally:
        await client.aclose()
    return rates


def check() -> int:
    """Sanity-read the cache, with an outside check on the numbers."""
    table = load_fx_table()
    if not len(table):
        print("no FX cache; run this script with no arguments")
        return 1

    print(f"currencies {len(table.currencies)}   observations {len(table):,}\n")
    probe = dt.date.today() - dt.timedelta(days=7)
    for currency in sorted(table.currencies):
        found = table.rate(currency, probe)
        if found is None:
            print(f"  {currency:<4} no rate near {probe}")
            continue
        print(
            f"  {currency:<4} {found.usd_per_unit:>12.6f} USD per unit "
            f"({found.observed}, carried {found.carried_days}d)"
        )

    # The direction check. Getting this backwards is the expensive mistake this
    # module exists to prevent, and these are orders of magnitude apart, so a
    # flip is unmissable rather than subtle.
    print("\ndirection sanity (USD per one unit of the currency):")
    expectations = {
        "jpy": (0.001, 0.02),    # a yen is worth well under a cent
        "cny": (0.05, 0.5),      # a yuan is a few tens of cents
        "eur": (0.8, 2.0),       # a euro is around a dollar
        "gbp": (0.9, 2.5),       # a pound is more than a dollar
    }
    ok = True
    for currency, (low, high) in expectations.items():
        found = table.rate(currency, probe)
        if found is None:
            continue
        good = low <= found.usd_per_unit <= high
        ok &= good
        print(
            f"  {currency:<4} {found.usd_per_unit:>12.6f}  expected "
            f"{low}-{high}  {'ok' if good else 'WRONG WAY ROUND'}"
        )
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START.isoformat())
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        return check()

    start = dt.date.fromisoformat(args.start)
    end = dt.date.today()
    print(f"fetching {len(FX_SERIES)} FRED series, {start} -> {end}\n")
    rates = asyncio.run(fetch(start, end))
    written = save_fx_table(rates)
    print(f"\nwrote {written:,} daily rates across {len(rates)} currencies")
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
