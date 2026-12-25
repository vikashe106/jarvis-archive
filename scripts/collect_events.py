"""Retrieve news from every configured provider and archive it permanently.

Section 42. This is the script that should run on a schedule forever. Every day
it does not run is a day permanently missing from the point-in-time record,
because no provider will sell us their 2026 feed in 2030.

Nothing here interprets anything. Items are normalised into a common shape and
written; classification, deduplication across providers, and any judgment about
what a story means happen later against the stored copy. That separation is
deliberate -- a parsing rule that changes should not require re-fetching data
that no longer exists.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

# Make the repository importable however this is invoked. Running a file inside
# scripts/ puts scripts/ on the path, not the repo root, so `import jarvis`
# fails unless PYTHONPATH is set -- which is a footgun for anything scheduled,
# because a task that silently fails at 6am looks identical to a quiet news day.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.config import get_settings
from jarvis.core.clock import utc_now
from jarvis.providers.clients import (
    FinnhubClient,
    MarketauxClient,
    TiingoClient,
)
from jarvis.storage.event_archive import (
    ArchivedEvent,
    EventArchive,
)

ARCHIVE_ROOT = Path(__file__).resolve().parent.parent / "data/events/event_archive"


def _parse_time(value) -> dt.datetime | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return dt.datetime.fromtimestamp(float(value), tz=dt.UTC)
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC)


def _tickers(value) -> tuple[str, ...]:
    if not value:
        return ()
    if isinstance(value, str):
        parts = value.replace(";", ",").split(",")
    else:
        parts = [str(v) for v in value]
    return tuple(sorted({p.strip().upper() for p in parts if p and p.strip()}))


async def from_tiingo(settings, symbols: list[str], limit: int) -> list[ArchivedEvent]:
    out: list[ArchivedEvent] = []
    async with TiingoClient(settings) as client:
        payload, _ = await client._get(
            "/tiingo/news",
            params={"tickers": ",".join(symbols), "limit": str(limit)},
        )
        if not isinstance(payload, list):
            raise ValueError("invalid Tiingo response")
        retrieved = utc_now()
        for row in payload:
            headline = str(row.get("title") or "").strip()
            if not headline:
                continue
            out.append(
                ArchivedEvent(
                    provider="tiingo",
                    headline=headline,
                    retrieval_time=retrieved,
                    published_at=_parse_time(row.get("publishedDate")),
                    summary=str(row.get("description") or "")[:2000],
                    url=row.get("url"),
                    tickers=_tickers(row.get("tickers")),
                    provider_article_id=str(row.get("id") or ""),
                    source_name=str(row.get("source") or ""),
                    raw=json.dumps(row)[:8000],
                )
            )
    return out


async def from_finnhub(settings, symbols: list[str]) -> list[ArchivedEvent]:
    out: list[ArchivedEvent] = []
    successful = 0
    async with FinnhubClient(settings) as client:
        today = dt.date.today()
        week_ago = today - dt.timedelta(days=7)
        for symbol in symbols:
            try:
                payload, _ = await client._get(
                    "/company-news",
                    params={
                        "symbol": symbol,
                        "from": week_ago.isoformat(),
                        "to": today.isoformat(),
                    },
                )
            except Exception:
                continue
            if not isinstance(payload, list):
                continue
            successful += 1
            retrieved = utc_now()
            for row in payload:
                headline = str(row.get("headline") or "").strip()
                if not headline:
                    continue
                out.append(
                    ArchivedEvent(
                        provider="finnhub",
                        headline=headline,
                        retrieval_time=retrieved,
                        published_at=_parse_time(row.get("datetime")),
                        summary=str(row.get("summary") or "")[:2000],
                        url=row.get("url"),
                        tickers=(symbol.upper(),),
                        provider_article_id=str(row.get("id") or ""),
                        source_name=str(row.get("source") or ""),
                        raw=json.dumps(row)[:8000],
                    )
                )
    if not successful:
        raise RuntimeError("no valid Finnhub response")
    if successful < len(symbols):
        print(f"partial Finnhub coverage {successful}/{len(symbols)}")
    return out


async def from_marketaux(settings, symbols: list[str], limit: int) -> list[ArchivedEvent]:
    out: list[ArchivedEvent] = []
    async with MarketauxClient(settings) as client:
        # Use the client's own method: Marketaux authenticates with an
        # `api_token` QUERY parameter rather than a header, so a raw _get
        # bypasses auth entirely and returns 401.
        rows = await client.get_news(symbols=symbols[:20], limit=min(limit, 100))
        retrieved = utc_now()
        for row in rows:
            headline = str(row.get("title") or "").strip()
            if not headline:
                continue
            entities = row.get("entities") or []
            out.append(
                ArchivedEvent(
                    provider="marketaux",
                    headline=headline,
                    retrieval_time=retrieved,
                    published_at=_parse_time(row.get("published_at")),
                    summary=str(row.get("description") or "")[:2000],
                    url=row.get("url"),
                    tickers=_tickers([e.get("symbol") for e in entities if e]),
                    provider_article_id=str(row.get("uuid") or ""),
                    source_name=str(row.get("source") or ""),
                    sentiment=next(
                        (
                            float(e["sentiment_score"])
                            for e in entities
                            if e and e.get("sentiment_score") is not None
                        ),
                        None,
                    ),
                    raw=json.dumps(row)[:8000],
                )
            )
    return out


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--symbols",
        default="SPY,QQQ,AAPL,MSFT,NVDA,AMZN,GOOGL,META,TSLA,JPM,XOM,WMT,VOO,XLE,XLV",
    )
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    settings = get_settings()
    archive = EventArchive(ARCHIVE_ROOT)

    collected: list[ArchivedEvent] = []
    status = {}
    for label, coroutine in (
        ("tiingo", from_tiingo(settings, symbols, args.limit)),
        ("finnhub", from_finnhub(settings, symbols)),
        ("marketaux", from_marketaux(settings, symbols, args.limit)),
    ):
        try:
            items = await coroutine
            print(f"  {label:<12} {len(items):>5} retrieved")
            collected.extend(items)
            status[label] = len(items)
        except Exception as exc:  # one dead provider must not lose the others
            status[label] = "FAILED"
            print(f"  {label:<12} FAILED {type(exc).__name__}")

    print("sources " + " ".join(f"{name}={value}" for name, value in status.items()))
    if all(v == "FAILED" for v in status.values()):
        return 2

    added = archive.write(collected)
    print(f"\narchived {added} new items ({len(collected)} retrieved, rest already held)")
    print()
    print(archive.coverage().render())
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
