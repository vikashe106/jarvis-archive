"""Refresh the Tiingo filer metadata: reporting currency and ADR flags.

ONE request for the entire universe. `GET /tiingo/fundamentals/meta` returns
~20,300 rows and about 14MB, carrying `reportingCurrency`, `isADR`, `isActive`
and `name` for every ticker Tiingo covers. There is no per-ticker cost and no
pagination, which makes this the cheapest useful thing the paid subscription
produces and the reason it is worth re-running on a schedule rather than only
when something breaks.

**What it is for.** Ledger entry 46: foreign private issuers file in their own
currency, `parse_company_facts` pools every unit into one fact list, and a CNY
numerator over a USD market cap inflates every market-cap ratio by the exchange
rate. That failure has surfaced twice. `jarvis/apex/filers.py` reads this file
and discards those ratios on the filer's own declared currency, which replaces
a plausibility heuristic with a measurement.

**What this plan does NOT include, recorded so nobody tries it again.**
`GET /tiingo/fundamentals/{ticker}/daily` returns HTTP 400 outside the Dow 30:

    "Free and Power plans are limited to the DOW 30. If you would like access
     to all supported tickers, then please E-mail support@tiingo.com to get the
     Fundamental Data API added as an add-on service."

So real market caps, P/E and P/B for the wider universe are not available on
this subscription. `scripts/fetch_market_caps.py` was verified against AAPL,
which is a Dow constituent, and therefore generalised from the one sample that
could not fail. The meta endpoint carries no such restriction; several other
fields in it (sector, industry, sicCode, location) are gated and come back as
the string "Field not available for free/evaluation", which `FilerRegistry`
treats as unknown rather than as data.

Writes `data/reference/tiingo_meta.json`. Safe to re-run; the file is replaced
atomically via a temporary file so an interrupted fetch cannot leave a truncated
reference that would silently answer None for every ticker.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from jarvis.apex.filers import DEFAULT_META_PATH, FilerRegistry
from jarvis.config import get_settings

META_URL = "https://api.tiingo.com/tiingo/fundamentals/meta"


async def fetch(token: str, timeout: float) -> list[dict]:
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(META_URL, params={"token": token})
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, list):
        raise ValueError(f"expected a list of rows, got {type(payload).__name__}")
    return payload


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_META_PATH))
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    settings = get_settings()
    if settings.tiingo_api_token is None:
        print("TIINGO_API_TOKEN is not set; nothing fetched")
        return 1

    print(f"fetching {META_URL} ...", flush=True)
    payload = await fetch(settings.tiingo_api_token.get_secret_value(), args.timeout)
    print(f"  {len(payload):,} rows")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Write beside the target and replace, so an interrupted run cannot leave a
    # truncated file. A truncated reference is worse than a missing one: it
    # parses, answers None for most tickers, and every foreign filer is waved
    # through as "unknown currency" without anything looking wrong.
    staging = out.with_suffix(out.suffix + ".partial")
    staging.write_text(json.dumps(payload), encoding="utf-8")
    staging.replace(out)

    registry = FilerRegistry.load(out)
    print(f"written to {out}")
    print(f"  {registry.summary()}")

    for symbol in ("TCOM", "XYF", "SBS", "VIST", "BKNG", "MSFT"):
        facts = registry.facts(symbol)
        if facts:
            print(
                f"  {symbol:6} currency={facts.reporting_currency} "
                f"adr={facts.is_adr}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
