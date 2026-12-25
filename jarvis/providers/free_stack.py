"""Stacked FREE data tiers: one layer, many providers, budgets respected.

No single free tier is enough; several different ones together are. This
module routes each request to the providers that can serve it, in order of
quality, and falls through when one is out of budget or fails. Every response
is cached on disk, and every call is counted against that provider's own
published free limit so a busy dashboard cannot get a key suspended.

Only DIFFERENT providers are stacked. Several free accounts at one provider
would breach its terms, and is not done here.

Measured on this operator's keys, 2026-09-23 (anything else is refused on the
free tier and routed around):

    Massive (Polygon)  daily bars (2y), news              5/min
    FMP                gainers, losers, actives,          250/day
                       earnings calendar
    Alpha Vantage      news with per-ticker sentiment     25/day, 5/min
    Twelve Data        daily bars                         8/min, 800/day
    Finnhub            company + market news              60/min
    Alpaca             news (Benzinga), bars, movers      200/min  (only when
                                                          both key halves set)

One PAID source sits in front of the free bar tiers when its key is set:

    EODHD              daily bars incl. delisted names    1,000/min, 100k/day

Read-only: nothing here can place an order.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["Budget", "FreeStack", "ProviderUnavailable", "dedupe_news"]


class ProviderUnavailable(RuntimeError):
    """This provider cannot serve this request now (budget, auth, plan, error)."""


@dataclass(frozen=True)
class Budget:
    per_minute: int | None = None
    per_day: int | None = None


BUDGETS: dict[str, Budget] = {
    "massive": Budget(per_minute=5),
    "fmp": Budget(per_day=250),
    "alphavantage": Budget(per_minute=5, per_day=25),
    "twelvedata": Budget(per_minute=8, per_day=800),
    "finnhub": Budget(per_minute=55),
    "alpaca": Budget(per_minute=190),
    "fred": Budget(per_minute=100),
    "eodhd": Budget(per_minute=900, per_day=90_000),
}

HttpGet = Callable[[str, dict[str, str]], tuple[int, bytes]]


def _http_get(url: str, headers: dict[str, str]) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "jarvis-free-stack", **headers})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class _Meter:
    """Per-provider call counts; the daily ones persist across restarts."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.minute: dict[str, list[float]] = {}
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        self.day = saved.get("day") if saved.get("date") == str(dt.date.today()) else {}
        self.day = self.day or {}

    def take(self, provider: str, now: float | None = None) -> bool:
        budget = BUDGETS.get(provider, Budget())
        now = time.time() if now is None else now
        with self.lock:
            if str(dt.date.today()) != getattr(self, "_date", str(dt.date.today())):
                self.day = {}
            self._date = str(dt.date.today())
            recent = [t for t in self.minute.get(provider, []) if now - t < 60]
            if budget.per_minute is not None and len(recent) >= budget.per_minute:
                return False
            if budget.per_day is not None and self.day.get(provider, 0) >= budget.per_day:
                return False
            recent.append(now)
            self.minute[provider] = recent
            self.day[provider] = self.day.get(provider, 0) + 1
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({"date": self._date, "day": self.day}),
                                     encoding="utf-8")
            except OSError:
                pass
            return True

    def usage(self) -> dict[str, dict[str, Any]]:
        now = time.time()
        with self.lock:
            return {
                p: {"today": self.day.get(p, 0), "per_day": b.per_day,
                    "last_minute": len([t for t in self.minute.get(p, []) if now - t < 60]),
                    "per_minute": b.per_minute}
                for p, b in BUDGETS.items()
            }


def _norm(headline: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in headline).split())[:90]


def dedupe_news(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge the same story arriving from several providers.

    Keyed on the normalised headline: the same wire story carries different
    URLs per aggregator. The first copy wins; later copies donate their
    provider name and any sentiment the first lacked.
    """
    seen: dict[str, dict[str, Any]] = {}
    for item in items:
        key = _norm(item.get("headline", ""))
        if not key:
            continue
        if key not in seen:
            seen[key] = {**item, "providers": [item.get("provider")]}
            continue
        kept = seen[key]
        if item.get("provider") not in kept["providers"]:
            kept["providers"].append(item.get("provider"))
        if kept.get("sentiment") is None and item.get("sentiment") is not None:
            kept["sentiment"] = item["sentiment"]
        kept["symbols"] = sorted(set(kept.get("symbols") or []) | set(item.get("symbols") or []))
    return sorted(seen.values(), key=lambda n: n.get("time") or 0, reverse=True)


class FreeStack:
    def __init__(self, keys: dict[str, str | None], cache_dir: Path,
                 http_get: HttpGet = _http_get) -> None:
        self.keys = {k: v for k, v in keys.items() if v}
        self.cache_dir = cache_dir
        self.http = http_get
        self.meter = _Meter(cache_dir / "usage.json")

    # -- plumbing ----------------------------------------------------------

    def enabled(self, provider: str) -> bool:
        if provider == "alpaca":
            return bool(self.keys.get("alpaca_key") and self.keys.get("alpaca_secret"))
        return bool(self.keys.get(provider))

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")

    def _get(self, provider: str, url: str, *, ttl: float, headers: dict[str, str] | None = None,
             cache_key: str | None = None) -> Any:
        """GET JSON through the cache and the provider's budget."""
        ck = cache_key or url
        path = self._cache_path(provider + ck)
        try:
            if time.time() - path.stat().st_mtime < ttl:
                return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if not self.enabled(provider):
            raise ProviderUnavailable(f"{provider}: no key")
        if not self.meter.take(provider):
            raise ProviderUnavailable(f"{provider}: free budget used")
        try:
            status, body = self.http(url, headers or {})
        except Exception as exc:
            raise ProviderUnavailable(f"{provider}: {type(exc).__name__}") from exc
        if status != 200:
            raise ProviderUnavailable(f"{provider}: HTTP {status}")
        data = json.loads(body)
        if isinstance(data, dict) and (data.get("Note") or data.get("Information")
                                       or data.get("status") == "error"):
            raise ProviderUnavailable(f"{provider}: provider refused request")
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass
        return data

    def _alpaca_headers(self) -> dict[str, str]:
        return {"APCA-API-KEY-ID": self.keys.get("alpaca_key", ""),
                "APCA-API-SECRET-KEY": self.keys.get("alpaca_secret", "")}

    # -- news --------------------------------------------------------------

    def news(self, symbols: list[str], *, days: int = 4, sentiment_for: int = 8) -> dict[str, Any]:
        """Headlines for `symbols` from every news provider that answers."""
        end = dt.date.today()
        start = end - dt.timedelta(days=days)
        items: list[dict[str, Any]] = []
        used, failed = set(), {}

        def attempt(provider: str, fn) -> None:
            try:
                items.extend(fn())
                used.add(provider)
            except ProviderUnavailable as exc:
                failed[provider] = str(exc)
            except Exception as exc:  # malformed payloads must not take down the tab
                failed[provider] = f"{type(exc).__name__}"

        # ONE Massive call (5/min free) for recent news, filtered to holdings
        # locally, instead of one call per symbol.
        attempt("massive", lambda: self._massive_news(symbols, start))
        for sym in symbols[:30]:
            attempt("finnhub", lambda s=sym: self._finnhub_news(s, start, end))
        if self.enabled("alpaca"):
            attempt("alpaca", lambda: self._alpaca_news(symbols, start))
        # Alpha Vantage's 25/day buys sentiment for the largest holdings only.
        if symbols and sentiment_for > 0:  # 25 calls/day: never spend them on a 10-minute poll
            attempt("alphavantage", lambda: self._av_news(symbols[:sentiment_for]))
        merged = dedupe_news(items)
        return {"items": merged[:200], "providers_used": sorted(used), "unavailable": failed}

    def _massive_news(self, symbols: list[str], start: dt.date) -> list[dict[str, Any]]:
        wanted = {x.upper() for x in symbols}
        url = ("https://api.massive.com/v2/reference/news?" + urllib.parse.urlencode(
            {"published_utc.gte": start.isoformat(), "limit": 1000, "order": "desc",
             "sort": "published_utc", "apiKey": self.keys["massive"]}))
        data = self._get("massive", url, ttl=900, cache_key=f"news:all:{start}")
        out = []
        for n in data.get("results", []):
            hit = sorted(wanted & set(n.get("tickers") or []))
            if not hit:
                continue
            sentis = [i.get("sentiment") for i in n.get("insights") or [] if i.get("ticker") in hit]
            score = [{"positive": 0.5, "neutral": 0.0, "negative": -0.5}.get(x) for x in sentis]
            score = [x for x in score if x is not None]
            out.append({"provider": "massive", "headline": n.get("title", ""),
                        "url": n.get("article_url", ""),
                        "source": (n.get("publisher") or {}).get("name", ""),
                        "summary": (n.get("description") or "")[:400],
                        "time": _epoch(n.get("published_utc")), "symbols": hit,
                        "sentiment": sum(score) / len(score) if score else None})
        return out

    def _finnhub_news(self, sym: str, start: dt.date, end: dt.date) -> list[dict[str, Any]]:
        url = ("https://finnhub.io/api/v1/company-news?" + urllib.parse.urlencode(
            {"symbol": sym, "from": start.isoformat(), "to": end.isoformat(),
             "token": self.keys["finnhub"]}))
        data = self._get("finnhub", url, ttl=900, cache_key=f"news:{sym}:{start}")
        return [{"provider": "finnhub", "headline": n.get("headline", ""), "url": n.get("url", ""),
                 "source": n.get("source", ""), "summary": (n.get("summary") or "")[:400],
                 "time": n.get("datetime"), "symbols": [sym], "sentiment": None}
                for n in (data or [])[:10]]

    def _alpaca_news(self, symbols: list[str], start: dt.date) -> list[dict[str, Any]]:
        url = ("https://data.alpaca.markets/v1beta1/news?" + urllib.parse.urlencode(
            {"symbols": ",".join(symbols[:40]), "start": start.isoformat(), "limit": 50,
             "sort": "desc"}))
        data = self._get("alpaca", url, ttl=600, headers=self._alpaca_headers())
        return [{"provider": "alpaca", "headline": n.get("headline", ""), "url": n.get("url", ""),
                 "source": n.get("source", "benzinga"), "summary": (n.get("summary") or "")[:400],
                 "time": _epoch(n.get("created_at")), "symbols": n.get("symbols") or [],
                 "sentiment": None} for n in data.get("news", [])]

    def estimate_snapshot(self, symbol: str) -> list[dict]:
        """Current vendor snapshot only. No reconstructed historical vintage."""
        if not self.enabled("alphavantage"):
            raise ProviderUnavailable("estimates unavailable")
        url = "https://www.alphavantage.co/query?" + urllib.parse.urlencode(
            {"function": "EARNINGS_ESTIMATES", "symbol": symbol, "apikey": self.keys["alphavantage"]})
        data = self._get("alphavantage", url, ttl=0, cache_key=f"estimates:{symbol}")
        if not isinstance(data, dict) or data.get("symbol") != symbol or not data.get("estimates"):
            raise ProviderUnavailable("missing or mismatched estimate snapshot")
        return data["estimates"]

    def _av_news(self, symbols: list[str]) -> list[dict[str, Any]]:
        url = ("https://www.alphavantage.co/query?" + urllib.parse.urlencode(
            {"function": "NEWS_SENTIMENT", "tickers": ",".join(symbols), "limit": 50,
             "apikey": self.keys["alphavantage"]}))
        data = self._get("alphavantage", url, ttl=3600, cache_key=f"av:{','.join(symbols)}")
        out = []
        for n in data.get("feed", []):
            ticks = [t for t in n.get("ticker_sentiment", []) if t.get("ticker") in symbols]
            score = None
            if ticks:
                score = sum(float(t.get("ticker_sentiment_score") or 0) for t in ticks) / len(ticks)
            out.append({"provider": "alphavantage", "headline": n.get("title", ""),
                        "url": n.get("url", ""), "source": n.get("source", ""),
                        "summary": (n.get("summary") or "")[:400],
                        "time": _epoch_av(n.get("time_published")),
                        "symbols": [t["ticker"] for t in ticks], "sentiment": score})
        return out

    # -- market ------------------------------------------------------------

    def movers(self) -> dict[str, Any]:
        """Top gainers, losers and most-active, from whichever source answers."""
        out: dict[str, Any] = {"providers_used": [], "unavailable": {}}
        for kind, path in (("gainers", "biggest-gainers"), ("losers", "biggest-losers"),
                           ("actives", "most-actives")):
            try:
                data = self._get("fmp", f"https://financialmodelingprep.com/stable/{path}?"
                                 f"apikey={self.keys.get('fmp', '')}", ttl=600,
                                 cache_key=f"movers:{kind}")
                out[kind] = [{"symbol": d.get("symbol"), "name": d.get("name"),
                              "price": d.get("price"), "change_pct": d.get("changesPercentage")}
                             for d in data[:15]]
                if "fmp" not in out["providers_used"]:
                    out["providers_used"].append("fmp")
            except ProviderUnavailable as exc:
                out["unavailable"]["fmp"] = str(exc)
                out[kind] = []
        return out

    def earnings(self, days: int = 14) -> list[dict[str, Any]]:
        start = dt.date.today()
        end = start + dt.timedelta(days=days)
        data = self._get("fmp", "https://financialmodelingprep.com/stable/earnings-calendar?"
                         f"from={start}&to={end}&apikey={self.keys.get('fmp', '')}",
                         ttl=6 * 3600, cache_key=f"earnings:{start}:{end}")
        return [{"symbol": d.get("symbol"), "date": d.get("date"),
                 "eps_est": d.get("epsEstimated"), "revenue_est": d.get("revenueEstimated")}
                for d in data]

    # -- bars (backtest fallback) ------------------------------------------

    def daily_bars(self, symbol: str, start: dt.date, end: dt.date | None = None):
        """Split-adjusted daily closes, first provider that answers.

        Order: EODHD (paid; full history, delisted names included) -> Alpaca
        (longest free history) -> Twelve Data -> Massive (2y). EODHD is skipped
        when no key is set. Returns (pandas Series of closes indexed by date,
        provider name).
        """
        import pandas as pd

        end = end or dt.date.today()
        errors = []
        for provider in ("eodhd", "alpaca", "twelvedata", "massive"):
            if provider == "eodhd" and not self.enabled("eodhd"):
                continue  # paid and optional: absent is normal, not a failure
            try:
                rows = getattr(self, f"_bars_{provider}")(symbol.upper(), start, end)
                if rows:
                    s = pd.Series({pd.Timestamp(d): float(c) for d, c in rows}).sort_index()
                    return s[~s.index.duplicated()], provider
            except ProviderUnavailable as exc:
                errors.append(str(exc))
            except Exception as exc:
                errors.append(f"{provider}: {type(exc).__name__}")
        raise ProviderUnavailable(f"no free source had {symbol}: {'; '.join(errors)}")

    def _bars_eodhd(self, sym, start, end):
        """Split-adjusted closes from EODHD's RAW close and its split history.

        EODHD's own `adjusted_close` also adjusts for dividends; the other tiers
        here are split-only, so this derives the split-only series to match.

        A window containing EODHD's adjusted_close overflow sentinel is refused
        outright so `daily_bars` falls through to the next tier. The store path
        keeps the clean tail after the last sentinel, but a caller here gets
        one bare series and could not tell it started later than asked (see
        the eodhd module doc for why the rows between sentinels are unusable).
        """
        from jarvis.providers.market.eodhd import eod_code, overflow_dates, to_store_rows

        code = eod_code(sym)
        key = urllib.parse.quote(self.keys.get("eodhd", ""))
        bars = self._get("eodhd", f"https://eodhd.com/api/eod/{code}?fmt=json&period=d"
                         f"&from={start}&to={end}&api_token={key}",
                         ttl=6 * 3600, cache_key=f"eodhd:{code}:{start}:{end}")
        if not isinstance(bars, list) or not bars:
            return []
        bad = overflow_dates(bars)
        if bad:
            raise ProviderUnavailable(
                f"eodhd: {len(bad)} of {len(bars)} {sym} bars carry the adjusted_close "
                f"overflow sentinel ({bad[0]}..{bad[-1]})")
        splits = self._get("eodhd", f"https://eodhd.com/api/splits/{code}?fmt=json&api_token={key}",
                           ttl=24 * 3600, cache_key=f"eodhd-splits:{code}")
        rows = to_store_rows(bars, splits if isinstance(splits, list) else [])
        # splitsAfter covers splits beyond `end` too, so these closes are on
        # today's share basis like the other tiers'.
        return [(r["date"], r["close"] / r["splitsAfter"]) for r in rows if r["close"] is not None]

    def _bars_alpaca(self, sym, start, end):
        if not self.enabled("alpaca"):
            raise ProviderUnavailable("alpaca: no key pair")
        rows, token = [], None
        for _ in range(20):
            params = {"timeframe": "1Day", "start": start.isoformat(), "end": end.isoformat(),
                      "adjustment": "split", "limit": 10000, "feed": "iex"}
            if token:
                params["page_token"] = token
            data = self._get("alpaca", f"https://data.alpaca.markets/v2/stocks/{sym}/bars?"
                             + urllib.parse.urlencode(params), ttl=6 * 3600,
                             headers=self._alpaca_headers())
            rows += [(b["t"][:10], b["c"]) for b in data.get("bars") or []]
            token = data.get("next_page_token")
            if not token:
                break
        return rows

    def _bars_twelvedata(self, sym, start, end):
        data = self._get("twelvedata", "https://api.twelvedata.com/time_series?" + urllib.parse.urlencode(
            {"symbol": sym, "interval": "1day", "start_date": start.isoformat(),
             "end_date": end.isoformat(), "outputsize": 5000, "apikey": self.keys.get("twelvedata", "")}),
            ttl=6 * 3600, cache_key=f"td:{sym}:{start}:{end}")
        return [(v["datetime"], v["close"]) for v in data.get("values") or []]

    def _bars_massive(self, sym, start, end):
        data = self._get("massive", f"https://api.massive.com/v2/aggs/ticker/{sym}/range/1/day/"
                         f"{start}/{end}?adjusted=true&limit=50000&apiKey={self.keys.get('massive', '')}",
                         ttl=6 * 3600, cache_key=f"mv:{sym}:{start}:{end}")
        return [(dt.datetime.fromtimestamp(r["t"] / 1000, dt.UTC).date().isoformat(), r["c"])
                for r in data.get("results") or []]

    # -- charts and broad market ------------------------------------------

    def alpaca_bars(self, symbols: list[str], timeframe: str, start: dt.datetime,
                    ttl: float) -> dict[str, list[dict[str, Any]]]:
        """OHLCV bars for several symbols in one call (IEX feed, free)."""
        out: dict[str, list[dict[str, Any]]] = {}
        token = None
        for _ in range(10):
            params = {"symbols": ",".join(symbols), "timeframe": timeframe,
                      "start": start.astimezone(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
                      "limit": 10000, "feed": "iex", "adjustment": "split"}
            if token:
                params["page_token"] = token
            data = self._get("alpaca", "https://data.alpaca.markets/v2/stocks/bars?"
                             + urllib.parse.urlencode(params), ttl=ttl,
                             headers=self._alpaca_headers())
            for sym, bars in (data.get("bars") or {}).items():
                out.setdefault(sym, []).extend(
                    {"t": _epoch(b["t"]), "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"],
                     "v": b.get("v", 0)} for b in bars)
            token = data.get("next_page_token")
            if not token:
                break
        return out

    def market_news(self) -> dict[str, Any]:
        """Market-wide headlines, not filtered to holdings, from every source."""
        items, used, failed = [], set(), {}

        def attempt(provider, fn):
            try:
                items.extend(fn())
                used.add(provider)
            except ProviderUnavailable as exc:
                failed[provider] = str(exc)
            except Exception as exc:
                failed[provider] = type(exc).__name__

        start = dt.date.today() - dt.timedelta(days=2)
        if self.enabled("alpaca"):
            def alpaca():
                data = self._get("alpaca", "https://data.alpaca.markets/v1beta1/news?limit=50&sort=desc",
                                 ttl=300, headers=self._alpaca_headers(), cache_key="broad-news")
                return [{"provider": "alpaca", "headline": n.get("headline", ""), "url": n.get("url", ""),
                         "source": n.get("source", ""), "summary": (n.get("summary") or "")[:400],
                         "time": _epoch(n.get("created_at")), "symbols": (n.get("symbols") or [])[:6],
                         "sentiment": None} for n in data.get("news", [])]
            attempt("alpaca", alpaca)

        def massive():
            url = ("https://api.massive.com/v2/reference/news?" + urllib.parse.urlencode(
                {"published_utc.gte": start.isoformat(), "limit": 1000, "order": "desc",
                 "sort": "published_utc", "apiKey": self.keys.get("massive", "")}))
            data = self._get("massive", url, ttl=900, cache_key=f"news:all:{start}")
            return [{"provider": "massive", "headline": n.get("title", ""), "url": n.get("article_url", ""),
                     "source": (n.get("publisher") or {}).get("name", ""),
                     "summary": (n.get("description") or "")[:400],
                     "time": _epoch(n.get("published_utc")), "symbols": (n.get("tickers") or [])[:6],
                     "sentiment": None} for n in data.get("results", [])[:80]]
        attempt("massive", massive)

        def finnhub():
            data = self._get("finnhub", "https://finnhub.io/api/v1/news?category=general&token="
                             + self.keys.get("finnhub", ""), ttl=900, cache_key="market-news")
            return [{"provider": "finnhub", "headline": n.get("headline", ""), "url": n.get("url", ""),
                     "source": n.get("source", ""), "summary": (n.get("summary") or "")[:400],
                     "time": n.get("datetime"), "symbols": [], "sentiment": None} for n in (data or [])[:40]]
        attempt("finnhub", finnhub)

        macro = None

        def av_macro():
            nonlocal macro
            data = self._get("alphavantage", "https://www.alphavantage.co/query?" + urllib.parse.urlencode(
                {"function": "NEWS_SENTIMENT", "topics": "economy_macro,economy_monetary,financial_markets",
                 "limit": 50, "apikey": self.keys.get("alphavantage", "")}), ttl=3 * 3600,
                cache_key="av-macro")
            feed = data.get("feed", [])
            scores = [float(n.get("overall_sentiment_score") or 0) for n in feed]
            macro = {"score": sum(scores) / len(scores) if scores else None, "articles": len(feed)}
            return [{"provider": "alphavantage", "headline": n.get("title", ""), "url": n.get("url", ""),
                     "source": n.get("source", ""), "summary": (n.get("summary") or "")[:400],
                     "time": _epoch_av(n.get("time_published")), "symbols": [],
                     "sentiment": float(n.get("overall_sentiment_score") or 0), "macro": True}
                    for n in feed]
        attempt("alphavantage", av_macro)
        return {"items": dedupe_news(items)[:150], "providers_used": sorted(used),
                "unavailable": failed, "macro_sentiment": macro}

    def fred(self, series: str, start: dt.date, ttl: float = 1800) -> list[tuple[str, float]]:
        """Observations for a FRED series. Fresh for 30 minutes (was 6 hours, which
        left series a day behind each other on release days); if FRED cannot be
        reached, the last copy is served rather than an empty cell."""
        url = ("https://api.stlouisfed.org/fred/series/observations?" + urllib.parse.urlencode(
            {"series_id": series, "api_key": self.keys.get("fred", ""), "file_type": "json",
             "observation_start": start.isoformat()}))
        ck = f"fred:{series}:{start}"
        try:
            data = self._get("fred", url, ttl=ttl, cache_key=ck)
        except ProviderUnavailable as unavailable:
            try:  # stale beats blank, and the cell still shows its own as-of date
                data = json.loads(self._cache_path("fred" + ck).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise unavailable from None
        if not isinstance(data, dict):
            return []
        out = []
        for o in data.get("observations", []):
            try:
                out.append((o["date"], float(o["value"])))
            except (KeyError, ValueError):
                continue
        return out

    def profile(self, symbol: str) -> dict[str, Any]:
        return self._get("finnhub", "https://finnhub.io/api/v1/stock/profile2?symbol="
                         + urllib.parse.quote(symbol) + "&token=" + self.keys.get("finnhub", ""),
                         ttl=7 * 86400, cache_key=f"profile:{symbol}") or {}

    def usage(self) -> dict[str, Any]:
        u = self.meter.usage()
        for p in u:
            u[p]["enabled"] = self.enabled(p)
        return u


def _epoch(iso: str | None) -> int | None:
    if not iso:
        return None
    try:
        return int(dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def _epoch_av(stamp: str | None) -> int | None:
    try:
        return int(dt.datetime.strptime(stamp or "", "%Y%m%dT%H%M%S")
                   .replace(tzinfo=dt.UTC).timestamp())
    except ValueError:
        return None


def from_settings(settings: Any, cache_dir: Path) -> FreeStack:
    def val(name: str) -> str | None:
        v = getattr(settings, name, None)
        return v.get_secret_value() if hasattr(v, "get_secret_value") else v

    return FreeStack({
        "massive": val("massive_api_key"), "fmp": val("fmp_api_key"),
        "alphavantage": val("alphavantage_api_key"), "twelvedata": val("twelvedata_api_key"),
        "finnhub": val("finnhub_api_key"), "alpaca_key": val("alpaca_api_key"),
        "alpaca_secret": val("alpaca_api_secret"), "fred": val("fred_api_key"),
        "eodhd": val("eodhd_api_key"),
    }, cache_dir)
