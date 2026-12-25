"""One-off entitlement probe.

Answers questions documentation cannot: what this specific plan actually serves.
Deliberately frugal -- Marketaux has a ~100/day quota, so this script spends at
most one call there.

Run:  .venv\\Scripts\\python.exe scripts\\validate_providers.py
"""

from __future__ import annotations

import asyncio
import datetime as dt

from jarvis.config import get_settings
from jarvis.providers.clients import (
    FinnhubClient,
    FredClient,
    GdeltClient,
    MarketauxClient,
    SecEdgarClient,
    TiingoClient,
)

# Securities that no longer trade. If history for these is retrievable, a
# point-in-time universe can be reconstructed and cross-sectional backtests are
# not automatically survivorship-biased.
DELISTED = {
    "TWTR": "Twitter, taken private Oct 2022",
    "ATVI": "Activision Blizzard, acquired by Microsoft Oct 2023",
    "SIVB": "Silicon Valley Bank, failed Mar 2023",
    "FRC": "First Republic Bank, failed May 2023",
}


def ok(label: str, detail: str = "") -> None:
    print(f"  [OK]   {label}" + (f"  {detail}" if detail else ""))


def no(label: str, detail: str = "") -> None:
    print(f"  [NO]   {label}" + (f"  {detail}" if detail else ""))


async def probe_tiingo(settings) -> None:
    print("\n=== TIINGO (paid) ===")
    async with TiingoClient(settings) as c:
        # 1. Daily history depth.
        try:
            rows = await c.get_daily_prices("SPY", dt.date(1995, 1, 1), dt.date(1995, 3, 1))
            if rows:
                ok("daily history 1995", f"{len(rows)} bars, first {rows[0].get('date','')[:10]}")
            else:
                no("daily history 1995", "empty")
        except Exception as e:
            no("daily history 1995", type(e).__name__)

        # 2. Adjusted vs raw close (corporate-action handling).
        try:
            rows = await c.get_daily_prices("AAPL", dt.date(2020, 8, 25), dt.date(2020, 9, 2))
            if rows:
                r = rows[0]
                ok(
                    "split-adjusted fields",
                    f"close={r.get('close')} adjClose={r.get('adjClose')} "
                    f"splitFactor={r.get('splitFactor')}",
                )
            else:
                no("split-adjusted fields", "empty")
        except Exception as e:
            no("split-adjusted fields", type(e).__name__)

        # 3. THE survivorship question.
        print("  -- delisted-ticker retention (survivorship bias) --")
        for ticker, note in DELISTED.items():
            try:
                meta = await c.get_metadata(ticker)
                end = meta.get("endDate")
                if meta.get("ticker"):
                    rows = await c.get_daily_prices(
                        ticker, dt.date(2022, 1, 3), dt.date(2022, 1, 10)
                    )
                    ok(
                        f"{ticker:5} {note}",
                        f"endDate={end} sample_bars={len(rows)}",
                    )
                else:
                    no(f"{ticker:5} {note}", "no metadata")
            except Exception as e:
                no(f"{ticker:5} {note}", type(e).__name__)

        # 4. News.
        try:
            news = await c.get_news(["AAPL"], limit=3)
            ok("news", f"{len(news)} articles") if news else no("news", "empty")
        except Exception as e:
            no("news", type(e).__name__)

        # 5. Fundamentals entitlement (often a separate add-on).
        try:
            payload, _ = await c._get("/tiingo/fundamentals/AAPL/statements", params={"limit": 1})
            if payload:
                ok("fundamentals/statements", "entitled")
            else:
                no("fundamentals/statements", "empty (likely not entitled)")
        except Exception as e:
            no("fundamentals/statements", f"{type(e).__name__} (likely not entitled)")

        # 6. Definitions endpoint for point-in-time universe construction.
        try:
            payload, _ = await c._get("/tiingo/daily/AAPL")
            ok("metadata", f"exchange={payload.get('exchangeCode')}")
        except Exception as e:
            no("metadata", type(e).__name__)


async def probe_fred(settings) -> None:
    print("\n=== FRED / ALFRED ===")
    async with FredClient(settings) as c:
        try:
            obs = await c.get_observations("DGS10", dt.date(2026, 8, 1), dt.date(2026, 8, 31))
            ok("observations", f"{len(obs)} points, last={obs[-1] if obs else None}")
        except Exception as e:
            no("observations", type(e).__name__)

        # The point-in-time question: does the vintage differ from the revision?
        try:
            revised = await c.get_observations(
                "GDPC1", dt.date(2020, 1, 1), dt.date(2020, 12, 31)
            )
            vintage = await c.get_observations(
                "GDPC1",
                dt.date(2020, 1, 1),
                dt.date(2020, 12, 31),
                vintage=dt.date(2020, 9, 1),
            )
            differs = revised != vintage
            ok(
                "ALFRED vintages",
                f"revised={len(revised)} pts, as-of-2020-09-01={len(vintage)} pts, "
                f"differ={differs}",
            )
            if differs and vintage and revised:
                print(f"         revised[0]={revised[0]}  vintage[0]={vintage[0]}")
        except Exception as e:
            no("ALFRED vintages", type(e).__name__)


async def probe_finnhub(settings) -> None:
    print("\n=== FINNHUB ===")
    async with FinnhubClient(settings) as c:
        today = dt.date(2026, 9, 1)
        try:
            news = await c.get_company_news("AAPL", today - dt.timedelta(days=5), today)
            ok("company-news", f"{len(news)} articles") if news else no("company-news", "empty")
        except Exception as e:
            no("company-news", type(e).__name__)
        try:
            news = await c.get_market_news("general")
            ok("market news", f"{len(news)} articles") if news else no("market news", "empty")
        except Exception as e:
            no("market news", type(e).__name__)
        for path, label in [
            ("/stock/recommendation", "recommendation trends"),
            ("/stock/profile2", "company profile"),
            ("/stock/metric", "basic financials"),
        ]:
            try:
                params = {"symbol": "AAPL"}
                if "metric" in path:
                    params["metric"] = "all"
                payload, _ = await c._get(path, params=params)
                if payload:
                    ok(label, "entitled")
                else:
                    no(label, "empty (not entitled)")
            except Exception as e:
                no(label, f"{type(e).__name__} (not entitled)")


async def probe_marketaux(settings) -> None:
    print("\n=== MARKETAUX (quota-limited: 1 call) ===")
    async with MarketauxClient(settings) as c:
        try:
            items = await c.get_news(["AAPL"], limit=3)
            if items:
                ok("entity-filtered news", f"{len(items)} articles")
                first = items[0]
                ents = first.get("entities", [])
                print(
                    f"         sample: {str(first.get('title'))[:60]!r} "
                    f"entities={len(ents)}"
                )
            else:
                no("entity-filtered news", "empty")
        except Exception as e:
            no("entity-filtered news", type(e).__name__)


async def probe_sec(settings) -> None:
    print("\n=== SEC EDGAR ===")
    async with SecEdgarClient(settings) as c:
        try:
            subs = await c.get_submissions("320193")
            recent = subs.get("filings", {}).get("recent", {})
            forms = recent.get("form", [])[:12]
            ok("submissions", f"{subs.get('name')} recent forms: {forms}")
        except Exception as e:
            no("submissions", type(e).__name__)
        try:
            facts = await c.get_company_facts("320193")
            taxonomies = list(facts.get("facts", {}).keys())
            n = len(facts.get("facts", {}).get("us-gaap", {}))
            ok("XBRL company facts", f"taxonomies={taxonomies} us-gaap concepts={n}")
        except Exception as e:
            no("XBRL company facts", type(e).__name__)


async def probe_gdelt(settings) -> None:
    print("\n=== GDELT ===")
    async with GdeltClient(settings) as c:
        try:
            arts = await c.search("tariff OR sanctions", timespan="1d", max_records=5)
            ok("doc search", f"{len(arts)} articles")
            for a in arts[:2]:
                print(f"         {str(a.get('title'))[:70]!r}")
        except Exception as e:
            no("doc search", type(e).__name__)


async def main() -> None:
    settings = get_settings()
    print("JARVIS provider entitlement validation")
    print("=" * 60)
    await probe_tiingo(settings)
    await probe_fred(settings)
    await probe_finnhub(settings)
    await probe_marketaux(settings)
    await probe_sec(settings)
    await probe_gdelt(settings)
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
