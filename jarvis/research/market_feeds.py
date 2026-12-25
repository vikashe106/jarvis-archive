"""Market-wide catalyst intake: filings and news for the whole liquid universe.

`context.collect` polls one company at a time, which is right for the handful
of names the operator holds and wrong for a screen: at SEC fair-access pace it
reaches nine names in ten minutes, and that was the entire universe the
catalyst screen ever saw. This module reads feeds that are ALREADY
market-wide, then keeps the events for names in the research universe:

  SEC EDGAR "current events" 8-K feed  every 8-K across the market, newest
                                       first, with item codes; paged back to
                                       the previous run's checkpoint
  Massive (Polygon) news               one call returns ~1,000 tagged items
  Alpaca (Benzinga) news               market-wide, paged to the checkpoint
  Finnhub company news                 a rotating slice of the universe per run
  EODHD news (paid)                    a rotating slice, inside a credit budget

Classification is the same deterministic code as the per-company path
(`filing_events` rules, `tag_headline`, `news_events`), so an event means the
same thing whichever path found it, and event ids collide on purpose: the
append-only log keeps the first sighting.

No language model, no broker, no order path. Every network call goes through
one injectable `httpx.Client`, so tests run with a mock transport and no
sockets.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import httpx

from jarvis.research.context import (
    HIGH_ITEMS,
    MATERIAL_ITEMS,
    RED_FLAG_ITEMS,
    Event,
    EventLog,
    aliases_for,
    news_events,
)

__all__ = [
    "EODHD_NEWS_PER_RUN",
    "FINNHUB_PER_RUN",
    "cik_map",
    "collect_market",
    "earnings_events",
    "parse_sec_current",
    "rotate",
]

SEC_CURRENT = "https://www.sec.gov/cgi-bin/browse-edgar"
MASSIVE_NEWS = "https://api.massive.com/v2/reference/news"
ALPACA_NEWS = "https://data.alpaca.markets/v1beta1/news"
FINNHUB_NEWS = "https://finnhub.io/api/v1/company-news"
EODHD_NEWS = "https://eodhd.com/api/news"

#: Finnhub's free tier allows 60 calls a minute. 40 a run, every 600 s, covers
#: the 3,590-name universe about once every 15 hours.
FINNHUB_PER_RUN = 40
#: One EODHD news call costs ~5 credits (measured 2026-12-13). 25 a run, 144
#: runs a day, is ~18,000 of the plan's 100,000 daily credits.
EODHD_NEWS_PER_RUN = 25
#: Pages of 100 market-wide articles per run; one page covers ~8 hours today.
EODHD_WIDE_PAGES = 5
#: Pages of 100 8-Ks read back per run. A busy hour on 2026-12-11 filed ~100,
#: so three pages cover a ten-minute gap with a wide margin and a short outage.
SEC_MAX_PAGES = 3
ALPACA_MAX_PAGES = 6
TIMEOUT = httpx.Timeout(20, connect=10)

_ENTRY = re.compile(r"<entry>(.*?)</entry>", re.S)


def _tag(text: str, name: str) -> str | None:
    m = re.search(rf"<{name}[^>]*>(.*?)</{name}>", text, re.S)
    return html.unescape(m.group(1)).strip() if m else None


def cik_map(sectors: dict[str, dict]) -> dict[int, list[str]]:
    """CIK -> tickers, from data/reference/sectors.json. One CIK can list
    several share classes (GOOG, GOOGL); each gets the event."""
    out: dict[int, list[str]] = {}
    for symbol, row in sectors.items():
        try:
            cik = int(str((row or {}).get("cik") or "").lstrip("0") or 0)
        except ValueError:
            continue
        if cik:
            out.setdefault(cik, []).append(symbol.upper())
    return out


def parse_sec_current(atom: str, ciks: dict[int, list[str]], universe: set[str]) -> tuple[list[Event], int]:
    """8-K events from one page of EDGAR's current-events Atom feed.

    Returns (events for names in `universe`, filings whose CIK maps to no known
    ticker). Item rules match `context.filing_events` exactly.
    """
    events: list[Event] = []
    unmapped = 0
    for entry in _ENTRY.findall(atom):
        title = _tag(entry, "title") or ""
        form = title.split(" - ", 1)[0].strip()
        if not form.startswith("8-K") or "(Filer)" not in title:
            continue
        cik_match = re.search(r"\((\d{10})\)", title)
        acc_match = re.search(r"accession-number=([\d-]+)", _tag(entry, "id") or "")
        updated = _tag(entry, "updated")
        if not (cik_match and acc_match and updated):
            continue
        try:
            when = dt.datetime.fromisoformat(updated)
        except ValueError:
            continue
        if when.tzinfo is None:
            continue
        tickers = [t for t in ciks.get(int(cik_match.group(1)), []) if t in universe]
        if not ciks.get(int(cik_match.group(1))):
            unmapped += 1
        if not tickers:
            continue
        acc = acc_match.group(1)
        link = re.search(r'href="([^"]+)"', entry)
        url = link.group(1) if link else ""
        items = re.findall(r"Item (\d\.\d\d)", _tag(entry, "summary") or "")
        for symbol in tickers:
            for item in dict.fromkeys(items or ["?"]):
                if item == "9.01":
                    continue  # exhibits only
                mat = "high" if item in HIGH_ITEMS else "medium" if item in MATERIAL_ITEMS else "low"
                direction = "negative" if item in RED_FLAG_ITEMS else "unknown"
                events.append(Event(
                    symbol, f"filing:8-K:{item}", when.astimezone(dt.UTC).isoformat(),
                    f"8-K item {item}: {MATERIAL_ITEMS.get(item, 'unclassified item')}",
                    f"SEC EDGAR {acc}", mat, direction, True, url,
                ))
    return events, unmapped


def rotate(symbols: list[str], state: dict, key: str, n: int) -> list[str]:
    """The next `n` symbols after the cursor stored in `state[key]`, wrapping."""
    if not symbols or n <= 0:
        return []
    start = int(state.get(key, 0)) % len(symbols)
    picked = [symbols[(start + i) % len(symbols)] for i in range(min(n, len(symbols)))]
    state[key] = (start + len(picked)) % len(symbols)
    return picked


# -- fetchers ------------------------------------------------------------------


def _sec_pages(http: httpx.Client, user_agent: str, since: dt.datetime) -> list[str]:
    pages = []
    for page in range(SEC_MAX_PAGES):
        r = http.get(SEC_CURRENT, params={"action": "getcurrent", "type": "8-K", "count": "100",
                                          "start": str(page * 100), "output": "atom"},
                     headers={"User-Agent": user_agent})
        r.raise_for_status()
        pages.append(r.text)
        stamps = re.findall(r"<updated>(.*?)</updated>", r.text)
        try:
            oldest = dt.datetime.fromisoformat(stamps[-1]) if stamps else None
        except ValueError:
            oldest = None
        if oldest is None or oldest <= since:
            break
    return pages


def _massive(http: httpx.Client, key: str, start: dt.date, universe: set[str]) -> list[dict]:
    r = http.get(MASSIVE_NEWS, params={"published_utc.gte": start.isoformat(), "limit": 1000,
                                       "order": "desc", "sort": "published_utc", "apiKey": key})
    r.raise_for_status()
    out = []
    for n in r.json().get("results", []):
        hit = sorted(universe & {str(t).upper() for t in n.get("tickers") or []})
        if hit:
            out.append({"provider": "massive", "headline": n.get("title", ""),
                        "url": n.get("article_url", ""),
                        "source": (n.get("publisher") or {}).get("name", "massive"),
                        "time": n.get("published_utc"), "symbols": hit})
    return out


def _alpaca(http: httpx.Client, key: str, secret: str, since: dt.datetime, universe: set[str]) -> list[dict]:
    out, token = [], None
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    for _ in range(ALPACA_MAX_PAGES):
        params: dict[str, Any] = {"limit": 50, "sort": "desc", "start": since.isoformat().replace("+00:00", "Z")}
        if token:
            params["page_token"] = token
        r = http.get(ALPACA_NEWS, params=params, headers=headers)
        r.raise_for_status()
        body = r.json()
        for n in body.get("news", []):
            hit = sorted(universe & {str(t).upper() for t in n.get("symbols") or []})
            if hit:
                out.append({"provider": "alpaca", "headline": n.get("headline", ""), "url": n.get("url", ""),
                            "source": n.get("source") or "benzinga", "time": n.get("created_at"),
                            "symbols": hit})
        token = body.get("next_page_token")
        if not token:
            break
    return out


def _finnhub(http: httpx.Client, key: str, symbols: list[str], start: dt.date, end: dt.date) -> list[dict]:
    out = []
    for sym in symbols:
        r = http.get(FINNHUB_NEWS, params={"symbol": sym, "from": start.isoformat(),
                                           "to": end.isoformat(), "token": key})
        if r.status_code == 429:
            break  # rate limit: stop this run's slice, the cursor already moved on
        r.raise_for_status()
        for n in (r.json() or [])[:20]:
            out.append({"provider": "finnhub", "headline": n.get("headline", ""), "url": n.get("url", ""),
                        "source": n.get("source", ""), "time": n.get("datetime"), "symbols": [sym]})
    return out


def _eodhd_symbols(raw: Any, universe: set[str]) -> list[str]:
    """EODHD tags articles 'BRK-B.US'; keep US listings that are in the universe."""
    out = set()
    for t in raw or []:
        t = str(t).upper()
        if t.endswith(".US"):
            sym = t[:-3].replace("-", ".")
            if sym in universe:
                out.add(sym)
    return sorted(out)


def _eodhd_wide(http: httpx.Client, key: str, since: dt.datetime, universe: set[str]) -> list[dict]:
    """The newest news for the whole market, no ticker: ~8 credits per 100 articles.

    Measured 2026-12-13: 100 articles spanned 8 hours and tagged 396 symbols.
    Per-ticker calls cost 5 credits EACH, so the universe every ten minutes
    would be ~18,000 credits a run against a 100,000-a-day plan.
    """
    out = []
    for page in range(EODHD_WIDE_PAGES):
        r = http.get(EODHD_NEWS, params={"api_token": key, "fmt": "json", "limit": 100, "offset": 100 * page})
        r.raise_for_status()
        rows = r.json() or []
        for n in rows:
            hit = _eodhd_symbols(n.get("symbols"), universe)
            if hit:
                out.append({"provider": "eodhd", "headline": n.get("title", ""), "url": n.get("link", ""),
                            "source": "EODHD", "time": n.get("date"), "symbols": hit})
        oldest = _parse_time(rows[-1].get("date")) if rows else None
        if len(rows) < 100 or oldest is None or oldest <= since:
            break
    return out


def _parse_time(value: Any) -> dt.datetime | None:
    try:
        at = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return at if at.tzinfo else at.replace(tzinfo=dt.UTC)


def _eodhd(http: httpx.Client, key: str, symbols: list[str], start: dt.date) -> list[dict]:
    out = []
    for sym in symbols:
        r = http.get(EODHD_NEWS, params={"api_token": key, "fmt": "json", "s": f"{sym.replace('.', '-')}.US",
                                         "from": start.isoformat(), "limit": 20})
        r.raise_for_status()
        for n in r.json() or []:
            out.append({"provider": "eodhd", "headline": n.get("title", ""), "url": n.get("link", ""),
                        "source": "EODHD", "time": n.get("date"), "symbols": [sym]})
    return out


#: An EPS surprise must clear this, as a fraction of the estimate, to count.
#: Smaller beats are within the rounding that companies manage toward.
EPS_SURPRISE_MIN = 0.02
_HOUR_ET = {"bmo": (7, 0), "amc": (16, 5)}


def earnings_events(rows: list[dict], universe: set[str], *, since: dt.date) -> list[Event]:
    """Earnings results with a direction taken from the NUMBERS, not the words.

    Positive: EPS beat by at least `EPS_SURPRISE_MIN` and revenue at or above
    its estimate. Negative: EPS missed by that much and revenue below estimate.
    Anything mixed (AVGO 2026-12-09: EPS +0.5%, revenue -0.4%) stays unknown,
    so it can inform research but never trigger a long entry.

    The estimate is the vendor's consensus as served now. That is fine live and
    is LOOK-AHEAD in a backtest, where only an estimate published before the
    report may be used.
    """
    from zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    out: list[Event] = []
    for r in rows:
        symbol = str(r.get("symbol") or "").upper()
        eps_a, eps_e = r.get("epsActual"), r.get("epsEstimate")
        if symbol not in universe or eps_a is None or eps_e is None or not eps_e:
            continue
        try:
            day = dt.date.fromisoformat(str(r.get("date")))
        except ValueError:
            continue
        if day < since:
            continue
        eps_s = (float(eps_a) - float(eps_e)) / abs(float(eps_e))
        rev_a, rev_e = r.get("revenueActual"), r.get("revenueEstimate")
        rev_s = (float(rev_a) - float(rev_e)) / abs(float(rev_e)) if rev_a is not None and rev_e else None
        if rev_s is not None and eps_s >= EPS_SURPRISE_MIN and rev_s >= 0:
            direction = "positive"
        elif rev_s is not None and eps_s <= -EPS_SURPRISE_MIN and rev_s < 0:
            direction = "negative"
        else:
            direction = "unknown"
        hour, minute = _HOUR_ET.get(str(r.get("hour") or ""), (16, 5))
        when = dt.datetime.combine(day, dt.time(hour, minute), tzinfo=et).astimezone(dt.UTC)
        rev_text = f"revenue {rev_s:+.1%} vs estimate" if rev_s is not None else "revenue estimate UNKNOWN"
        out.append(Event(
            symbol, "earnings:surprise", when.isoformat(),
            f"Q{r.get('quarter')} {r.get('year')} results: EPS {float(eps_a):g} vs {float(eps_e):.2f} "
            f"estimate ({eps_s:+.1%}), {rev_text}",
            "Finnhub earnings calendar", "high", direction, False, "",
        ))
    return out


def _finnhub_calendar(http: httpx.Client, key: str, start: dt.date, end: dt.date) -> list[dict]:
    r = http.get("https://finnhub.io/api/v1/calendar/earnings",
                 params={"from": start.isoformat(), "to": end.isoformat(), "token": key})
    r.raise_for_status()
    return r.json().get("earningsCalendar", []) or []


def _secret(settings: Any, name: str) -> str | None:
    value = getattr(settings, name, None)
    return value.get_secret_value() if value is not None else None


# -- one pass ------------------------------------------------------------------


def collect_market(
    data: Path,
    settings: Any,
    universe: list[str],
    *,
    log: EventLog,
    state_path: Path,
    health: dict | None = None,
    http: httpx.Client | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
) -> tuple[list[Event], list[Event]]:
    """Filings and news for every name in `universe`. Returns (all, new).

    `universe` is ordered by priority (watchlist first, then by dollar volume);
    the rotating per-symbol sources walk it in that order. `health` receives
    per-source counts and failures; a source that fails is named there and the
    rest still run.
    """
    started = now()
    state: dict = {}
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    try:
        checkpoint = dt.datetime.fromisoformat(state["checkpoint"])
    except (KeyError, ValueError):
        checkpoint = started - dt.timedelta(days=2)
    # Re-read a little before the last run: feeds publish late-stamped items.
    since = min(checkpoint - dt.timedelta(minutes=30), started - dt.timedelta(hours=1))
    wanted = {s.upper() for s in universe}
    try:
        sectors = json.loads((data / "reference/sectors.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        sectors = {}

    report: dict[str, Any] = {"universe": len(wanted), "ok": [], "failed": {}}
    filings: list[Event] = []
    items: list[dict] = []
    own_client = http is None
    client = http or httpx.Client(timeout=TIMEOUT)

    def attempt(name: str, fn: Callable[[], Any]) -> Any:
        try:
            result = fn()
            report["ok"].append(name)
            return result
        except Exception as exc:  # one source's failure must not hide the rest
            report["failed"][name] = type(exc).__name__  # never the URL: it can carry a key
            return None

    try:
        ua = getattr(settings, "sec_user_agent", None)
        if ua:
            pages = attempt("sec_8k_feed", lambda: _sec_pages(client, ua, since)) or []
            ciks = cik_map(sectors)
            unmapped = 0
            seen: set[str] = set()
            for page in pages:
                found, missing = parse_sec_current(page, ciks, wanted)
                # Pages can overlap when filings arrive mid-read.
                fresh = [e for e in found if e.id not in seen]
                seen.update(e.id for e in fresh)
                filings += fresh
                unmapped += missing
            report["sec_filings"] = len(filings)
            report["sec_unmapped_ciks"] = unmapped
        else:
            report["failed"]["sec_8k_feed"] = "no SEC user agent configured"

        if key := _secret(settings, "massive_api_key"):
            items += attempt("massive", lambda: _massive(client, key, since.date(), wanted)) or []
        a_key, a_secret = _secret(settings, "alpaca_api_key"), _secret(settings, "alpaca_api_secret")
        if a_key and a_secret:
            items += attempt("alpaca", lambda: _alpaca(client, a_key, a_secret, since, wanted)) or []
        if key := _secret(settings, "finnhub_api_key"):
            rows = attempt("earnings_calendar", lambda: _finnhub_calendar(
                client, key, since.date() - dt.timedelta(days=1), started.date())) or []
            results = earnings_events(rows, wanted, since=since.date() - dt.timedelta(days=1))
            filings += results
            report["earnings_results"] = len(results)
            slice_ = rotate(universe, state, "finnhub_cursor", FINNHUB_PER_RUN)
            items += attempt("finnhub", lambda: _finnhub(client, key, slice_, since.date(), started.date())) or []
        if key := _secret(settings, "eodhd_api_key"):
            items += attempt("eodhd_wide", lambda: _eodhd_wide(client, key, since, wanted)) or []
            # Deep pass: 25 names a run, ~125 credits, walks the universe in ~24h.
            slice_ = rotate(universe, state, "eodhd_cursor", EODHD_NEWS_PER_RUN)
            items += attempt("eodhd_news", lambda: _eodhd(client, key, slice_, since.date())) or []
    finally:
        if own_client:
            client.close()

    by_symbol: dict[str, list[dict]] = {}
    for it in items:
        for sym in it.get("symbols") or []:
            by_symbol.setdefault(sym, []).append(it)
    report["news_items"] = len(items)
    report["news_symbols"] = len(by_symbol)

    events: list[Event] = list(filings)
    for sym, mine in by_symbol.items():
        own = [f for f in filings if f.symbol == sym]
        events += news_events(sym, mine, own, aliases_for(sym, (sectors.get(sym) or {}).get("name")))
    new = log.add(events, now=started)

    # The checkpoint advances only when the market-wide sources answered;
    # otherwise the next run re-reads the gap rather than skipping it.
    if "sec_8k_feed" in report["ok"] or "alpaca" in report["ok"]:
        state["checkpoint"] = started.isoformat()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state), encoding="utf-8")
    if health is not None:
        health["market"] = report
    return events, new


def symbols_of(events: Iterable[Event]) -> set[str]:
    return {e.symbol for e in events}
