#!/usr/bin/env python3
"""
news_feed.py — fastest-available real news for a ticker, source-labeled.

Webull's OpenAPI has NO news endpoint, so news comes from dedicated providers:
  - Alpha Vantage NEWS_SENTIMENT (default; you already have the key) — headlines +
    per-ticker sentiment, refreshed continuously (minutes-to-hours fresh).
  - Finnhub company-news (optional, set FINNHUB_API_KEY) — typically faster/real-time.
Never fabricates: if no provider/key, returns status='unavailable' with the reason.

Every item is timestamped + source-labeled. Sentiment is provider-supplied context,
NOT a trade trigger on its own.
"""
from __future__ import annotations
import os, json, time, datetime, urllib.request, urllib.parse
from dataclasses import dataclass, field

_CACHE: dict = {}
_TTL = 120  # seconds — keep it fresh, but don't hammer the API


def _load_secrets():
    """Load API keys from ~/.jarvis.env (600-perm) into the env if not already set.
    Lets launchd jobs (which lack your shell env) reach Finnhub/AV."""
    path = os.path.expanduser("~/.jarvis.env")
    try:
        for line in open(path):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    except FileNotFoundError:
        pass


_load_secrets()


@dataclass
class NewsItem:
    title: str
    source: str
    published: str            # ISO
    url: str = ""
    sentiment_score: float | None = None
    sentiment_label: str | None = None
    relevance: float | None = None
    age_min: float | None = None


@dataclass
class NewsResult:
    symbol: str
    status: str               # ok | unavailable | error
    provider: str = ""
    fetched_at: str = field(default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds"))
    newest_age_min: float | None = None
    items: list = field(default_factory=list)
    caveats: list = field(default_factory=list)


def _get(url: str, timeout: int = 12) -> dict | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "jarvis-news/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def _age_min(iso: str) -> float | None:
    try:
        dt = datetime.datetime.fromisoformat(iso)
        return round((datetime.datetime.now(dt.tzinfo) - dt).total_seconds() / 60, 1)
    except Exception:
        return None


def _av_time(s: str) -> str:
    # Alpha Vantage: "20260614T143000"
    try:
        return datetime.datetime.strptime(s, "%Y%m%dT%H%M%S").isoformat()
    except Exception:
        return s


def _from_alphavantage(symbol: str, limit: int) -> NewsResult:
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        return NewsResult(symbol, "unavailable", caveats=["no ALPHAVANTAGE_API_KEY"])
    url = ("https://www.alphavantage.co/query?function=NEWS_SENTIMENT"
           f"&tickers={urllib.parse.quote(symbol)}&sort=LATEST&limit={limit}&apikey={key}")
    d = _get(url)
    if not d or "feed" not in d:
        note = d.get("Information") or d.get("Note") if isinstance(d, dict) else None
        return NewsResult(symbol, "error", "alphavantage",
                          caveats=[note or "no feed (rate limit?)"])
    res = NewsResult(symbol, "ok", "alphavantage")
    for a in d["feed"][:limit]:
        ts = _av_time(a.get("time_published", ""))
        ts_rel = next((t for t in a.get("ticker_sentiment", [])
                       if t.get("ticker") == symbol), {})
        res.items.append(NewsItem(
            title=a.get("title", ""), source=a.get("source", ""),
            published=ts, url=a.get("url", ""),
            sentiment_score=_f(ts_rel.get("ticker_sentiment_score")),
            sentiment_label=ts_rel.get("ticker_sentiment_label"),
            relevance=_f(ts_rel.get("relevance_score")),
            age_min=_age_min(ts)))
    res.items.sort(key=lambda i: i.published, reverse=True)
    res.newest_age_min = res.items[0].age_min if res.items else None
    return res


def _from_finnhub(symbol: str, limit: int) -> NewsResult | None:
    key = os.environ.get("FINNHUB_API_KEY")
    if not key:
        return None
    today = datetime.date.today()
    frm = today - datetime.timedelta(days=5)
    url = (f"https://finnhub.io/api/v1/company-news?symbol={symbol}"
           f"&from={frm}&to={today}&token={key}")
    d = _get(url)
    if not isinstance(d, list):
        return None
    res = NewsResult(symbol, "ok", "finnhub")
    for a in d[:limit]:
        ts = datetime.datetime.fromtimestamp(a.get("datetime", 0)).isoformat()
        res.items.append(NewsItem(title=a.get("headline", ""), source=a.get("source", ""),
                                  published=ts, url=a.get("url", ""), age_min=_age_min(ts)))
    res.items.sort(key=lambda i: i.published, reverse=True)
    res.newest_age_min = res.items[0].age_min if res.items else None
    return res


def _f(x):
    try:
        return round(float(x), 3)
    except (TypeError, ValueError):
        return None


def get_news(symbol: str, limit: int = 12, prefer_finnhub: bool = True) -> NewsResult:
    """Most-recent news for a ticker. Finnhub first if available (faster), else AV."""
    ck = (symbol, limit)
    if ck in _CACHE and time.time() - _CACHE[ck][0] < _TTL:
        return _CACHE[ck][1]
    res = None
    if prefer_finnhub:
        res = _from_finnhub(symbol, limit)
    if res is None or res.status != "ok":
        res = _from_alphavantage(symbol, limit)
    _CACHE[ck] = (time.time(), res)
    return res


def format_news(r: NewsResult, top: int = 6) -> str:
    L = [f"  NEWS {r.symbol}  [{r.provider or '—'}: {r.status}]  "
         f"newest={r.newest_age_min}min ago" if r.newest_age_min is not None
         else f"  NEWS {r.symbol}  [{r.provider or '—'}: {r.status}]"]
    for it in r.items[:top]:
        sent = f" [{it.sentiment_label} {it.sentiment_score}]" if it.sentiment_label else ""
        age = f"{it.age_min}min" if it.age_min is not None else it.published
        L.append(f"    • ({age}) {it.title[:90]}  — {it.source}{sent}")
    for c in r.caveats:
        L.append(f"    ⓘ {c}")
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    sym = sys.argv[1] if len(sys.argv) > 1 else "CRWD"
    print(format_news(get_news(sym)))
