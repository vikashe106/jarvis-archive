"""Download SEC XBRL company facts for the research universe.

Free, primary-source, and point-in-time provided `filed` is respected -- which
`jarvis.research.fundamentals` enforces. This script only fetches and caches;
every interpretation happens at query time against an as-of date.

SEC fair access allows 10 requests per second with a declared User-Agent. This
stays well under that: `companyfacts` documents run to several megabytes, so the
constraint in practice is bandwidth and disk, not the rate limit.

**Order matters more than count, which is why `--universe` exists.**
`bars.symbols()` is 31,206 entries in alphabetical order, so a bounded run walks
A, B, C and stops. That is how the first 985 were chosen, and it is why the
fundamental panel filled with AMRX, AQMS, BLIV, CENN and CXAI while plenty of
larger names had nothing. Passing a liquid-universe parquet re-orders the fetch
by dollar volume, so a run that stops early stops on the names least likely to
be ranked rather than on everything after the letter C.

Names with no company fundamentals are normal and are not failures. Of the top
30 liquid names by dollar volume, eleven are ETFs -- SPY, QQQ, VOO, TQQQ, IWM
and so on -- and an ETF has no `companyfacts` document to fetch.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

# The repo root on sys.path: the scheduler launches this as a subprocess by
# absolute path, so Python puts `scripts/` on the path rather than the repo
# root and `import jarvis` fails before anything runs. Found by the guard test
# added alongside the same fix in build_apex_snapshot.py, and it explains why
# the fundamentals_refresh job showed one run, one failure, and no success.
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from jarvis.config import get_settings
from jarvis.providers.clients import SecEdgarClient
from jarvis.research.fundamentals import (
    FundamentalsRepository,
    TickerMap,
    trailing_twelve_months,
)
from jarvis.storage.bars import BarRepository

TICKER_MAP_PATH = Path("data/reference/sec_tickers.json")
FUNDAMENTALS_ROOT = Path("data/fundamentals")

# A small, deliberately boring set. Every one is a concept most filers report,
# which is the point: exotic concepts have poor coverage and a feature built on
# one is a feature that exists for a third of the universe.
CORE_CONCEPTS = (
    "us-gaap:Revenues",
    "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
    "us-gaap:NetIncomeLoss",
    "us-gaap:Assets",
    "us-gaap:Liabilities",
    "us-gaap:StockholdersEquity",
    "us-gaap:CashAndCashEquivalentsAtCarryingValue",
    "us-gaap:OperatingIncomeLoss",
    "us-gaap:NetCashProvidedByUsedInOperatingActivities",
    "us-gaap:CommonStockSharesOutstanding",
)


async def fetch_ticker_map(client: SecEdgarClient) -> TickerMap:
    """The SEC's own ticker-to-CIK file, cached locally."""
    if TICKER_MAP_PATH.exists():
        return TickerMap.load(TICKER_MAP_PATH)

    # This one lives on www.sec.gov rather than data.sec.gov.
    import httpx

    headers = dict(client.default_headers())
    headers["Host"] = "www.sec.gov"
    async with httpx.AsyncClient(timeout=60.0, headers=headers) as http:
        response = await http.get("https://www.sec.gov/files/company_tickers.json")
        response.raise_for_status()
        payload = response.json()

    mapping = TickerMap.from_payload(payload)
    TICKER_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    TICKER_MAP_PATH.write_text(json.dumps(payload), encoding="utf-8")
    return mapping


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", type=int, default=120)
    parser.add_argument("--sleep", type=float, default=0.15)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="skip the concept-coverage and point-in-time report. The report "
        "streams every cached document to print statistics, which costs "
        "minutes and is worth it interactively and worthless in a cron job.",
    )
    parser.add_argument(
        "--universe",
        default=None,
        help=(
            "Path to a liquid-universe parquet. Restricts and re-orders the "
            "fetch by dollar volume, largest first. Without it the fetch walks "
            "bars.symbols() alphabetically and a bounded run never leaves the "
            "early letters."
        ),
    )
    args = parser.parse_args()

    settings = get_settings()
    repository = FundamentalsRepository(FUNDAMENTALS_ROOT)
    bars = BarRepository(Path("data/historical"))

    async with SecEdgarClient(settings) as client:
        mapping = await fetch_ticker_map(client)
        print(f"ticker map: {len(mapping):,} symbols")

        # Only symbols we actually have prices for; fundamentals without a
        # price series cannot be tested against anything.
        if args.universe:
            import pandas as pd

            screened = pd.read_parquet(args.universe)
            passing = screened[screened["passed"]]
            if "dollar_volume" in passing.columns:
                passing = passing.sort_values("dollar_volume", ascending=False)
            candidates = [str(sym) for sym in passing["symbol"]]
            print(f"universe {args.universe}: {len(candidates)} passing names")
        else:
            candidates = list(bars.symbols())

        wanted = [s for s in candidates if mapping.cik(s)][: args.symbols]
        print(f"fetching {len(wanted)} companies\n")

        fetched = skipped = failed = 0
        for i, symbol in enumerate(wanted, 1):
            cik = mapping.cik(symbol)
            assert cik is not None
            if repository.has(cik) and not args.refresh:
                skipped += 1
                continue
            try:
                payload = await client.get_company_facts(cik)
            except Exception as exc:
                print(f"  {symbol:<8} FAILED  {type(exc).__name__}: {exc}")
                failed += 1
                continue
            if not payload.get("facts"):
                print(f"  {symbol:<8} no XBRL facts (likely a fund or trust)")
                failed += 1
                continue
            repository.write(cik, payload)
            fetched += 1
            if i % 20 == 0:
                print(f"  ... {i}/{len(wanted)}")
            await asyncio.sleep(args.sleep)

    print(f"\nfetched {fetched}, already cached {skipped}, unusable {failed}")

    if args.no_report:
        # The scheduled refresh stops here. Everything below streams every
        # cached document to print statistics -- minutes of work that nothing
        # reads when the caller is a cron job, and the part that failed the
        # weekly fundamentals_refresh on its first run. The fetch succeeded;
        # the report did not finish.
        return 0

    # Coverage, which is the number that decides whether a feature is buildable.
    #
    # Streamed one company at a time rather than materialised into a list. The
    # list version worked up to roughly 2,000 CIKs and then died with a
    # MemoryError on a run that had just fetched 1,688 documents successfully.
    # `companyfacts` documents are several megabytes each, so holding 2,673 of
    # them at once is tens of gigabytes. The fetch had completed and only the
    # report crashed, which is the most annoying possible place to run out of
    # memory: the expensive, rate-limited, network-bound half of the job
    # succeeded and the output made it look like a failure.
    print("\n" + "=" * 72)
    print("CONCEPT COVERAGE")
    print("=" * 72)

    as_of = dt.date.today()
    concept_hits = dict.fromkeys(CORE_CONCEPTS, 0)
    lags: list[int] = []
    restated = checked = total = 0

    for cik in repository.cached_ciks():
        company = repository.read(cik)
        if company is None:
            continue
        total += 1

        for concept in CORE_CONCEPTS:
            if company.as_of(concept, as_of, max_age_days=550) is not None:
                concept_hits[concept] += 1

        for concept in ("us-gaap:Assets", "us-gaap:NetIncomeLoss"):
            for period in {f.period_end for f in company.available(as_of, concept)}:
                versions = company.revisions(concept, period)
                if not versions:
                    continue
                checked += 1
                lags.append(versions[0].reporting_lag_days)
                if company.was_restated(concept, period):
                    restated += 1

        # Dropped before the next read, which is the entire point of streaming.
        del company

    if not total:
        print("nothing cached")
        return 1

    for concept in CORE_CONCEPTS:
        share = concept_hits[concept] / total
        flag = "" if share >= 0.6 else "   <- too sparse to build a feature on"
        print(f"  {concept:<62} {share:5.1%}{flag}")

    print("\n" + "=" * 72)
    print("POINT-IN-TIME BEHAVIOUR ON REAL FILINGS")
    print("=" * 72)

    if checked:
        lags.sort()
        print(f"  company-periods examined     {checked:,}")
        print(
            f"  reporting lag (days)         median {lags[len(lags) // 2]}, "
            f"p90 {lags[int(len(lags) * 0.9)]}, max {lags[-1]}"
        )
        print(f"  restated at least once       {restated:,} ({restated / checked:.1%})")
        print(
            "\n  Every one of those restatements is a number a naive backtest "
            "would\n  have used before it existed."
        )

    # A concrete demonstration that the gate does something.
    print("\n" + "=" * 72)
    print("WORKED EXAMPLE")
    print("=" * 72)
    # Re-read a bounded sample rather than keeping every company alive for the
    # sake of the last section. Forty documents is a few hundred megabytes;
    # 2,673 is what caused the MemoryError this function was rewritten to avoid.
    for cik in list(repository.cached_ciks())[:40]:
        company = repository.read(cik)
        if company is None:
            continue
        facts = company.available(as_of, "us-gaap:Assets")
        if len(facts) < 8:
            continue
        latest = max(facts, key=lambda f: f.period_end)
        day_after_period = latest.period_end + dt.timedelta(days=1)
        before = company.as_of("us-gaap:Assets", day_after_period)
        after = company.as_of("us-gaap:Assets", latest.filed)
        print(f"  {company.name or company.cik}")
        print(
            f"    period ending {latest.period_end} was filed {latest.filed} "
            f"({latest.reporting_lag_days} days later)"
        )
        print(
            f"    total assets known on {day_after_period}: "
            f"{before.value:,.0f} (from {before.period_end})"
            if before
            else f"    nothing known on {day_after_period}"
        )
        print(
            f"    total assets known on {latest.filed}: "
            f"{after.value:,.0f} (from {after.period_end})"
            if after
            else ""
        )
        ttm = trailing_twelve_months(
            company.available(as_of, "us-gaap:NetIncomeLoss"), as_of
        )
        print(f"    TTM net income: {ttm:,.0f}" if ttm else "    TTM net income: n/a")
        break

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
