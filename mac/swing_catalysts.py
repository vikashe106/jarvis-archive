"""
Catalyst / news / earnings layer for the swing engine.

Real data only:
  - Earnings dates via yfinance (free, no quota) -> days-until + risk window.
  - Headlines + per-ticker sentiment via Alpha Vantage NEWS_SENTIMENT
    (cached to disk; AV free tier ~25 calls/day -> honest 'rate_limited').
  - Tags are derived by keyword-matching REAL fetched headlines (never
    invented). If news is unavailable, catalyst support is labeled incomplete,
    not faked.

Catalyst is CONTEXT that nudges conviction; it never dominates the technical
setup (10% of the Swing Setup Score) and never places a trade.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request

logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # quiet ETF earnings 404s
from dataclasses import dataclass, field
from datetime import datetime, date
from pathlib import Path

CACHE_DIR = Path.home() / ".catalyst_cache"
NEWS_TTL_HOURS = 12
EARN_TTL_HOURS = 24
EARNINGS_RISK_DAYS = 7          # calendar days; binary-event window
AV_BASE = "https://www.alphavantage.co/query"
AV_DAILY_LIMIT = 25            # free-tier NEWS_SENTIMENT budget; stay under it
QUOTA_FILE = CACHE_DIR / "av_quota.json"
QUOTA_RESERVE = 3             # leave a few calls for user-requested tickers


def _quota_load() -> dict:
    today = date.today().isoformat()
    try:
        q = json.loads(QUOTA_FILE.read_text())
        if q.get("date") == today:
            return q
    except Exception:
        pass
    return {"date": today, "used": 0}

def _quota_remaining() -> int:
    return max(0, AV_DAILY_LIMIT - _quota_load().get("used", 0))

def _quota_increment() -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    q = _quota_load()
    q["used"] = q.get("used", 0) + 1
    QUOTA_FILE.write_text(json.dumps(q))

def quota_status() -> dict:
    rem = _quota_remaining()
    state = ("exhausted" if rem <= 0 else
             "low" if rem <= QUOTA_RESERVE else "available")
    return {"used": _quota_load().get("used", 0), "remaining": rem,
            "limit": AV_DAILY_LIMIT, "state": state}

TAG_KEYWORDS = {
    "earnings": ["earnings", "q1", "q2", "q3", "q4", "quarter", "eps", "revenue"],
    "guidance": ["guidance", "outlook", "forecast", "raises", "cuts forecast"],
    "analyst": ["upgrade", "downgrade", "price target", "initiates", "analyst",
                "overweight", "underweight", "buy rating", "sell rating"],
    "product": ["launch", "unveil", "announces", "new chip", "release"],
    "ai_datacenter": ["ai ", "artificial intelligence", "data center", "datacenter",
                      "gpu", "accelerator", "inference"],
    "semiconductor": ["semiconductor", "chip", "foundry", "wafer", "tsmc", "nm node"],
    "macro_rates": ["fed", "rate", "inflation", "cpi", "yield", "tariff", "jobs"],
    "regulatory": ["lawsuit", "probe", "antitrust", "regulator", "sec ", "fine",
                   "investigation", "ban"],
    "insider": ["insider", "buyback", "repurchase", "stake", "13d", "13f"],
}


@dataclass
class Catalyst:
    ticker: str
    status: str                    # ok|partial|unavailable|rate_limited
    earnings_date: str | None = None
    days_until_earnings: int | None = None
    earnings_risk_window: bool = False
    headlines: list[str] = field(default_factory=list)
    sentiment_score: float | None = None
    sentiment_label: str | None = None
    tags: list[str] = field(default_factory=list)
    direction: str = "unknown"     # supportive|neutral|risky|unknown
    confidence: str = "unavailable" # high|medium|low|unavailable
    news_status: str = "unavailable"
    earnings_status: str = "unavailable"
    note: str = ""


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #

def _cache(name: str) -> Path:
    return CACHE_DIR / name

def _read_cache(name: str, ttl_hours: float) -> dict | None:
    p = _cache(name)
    if not p.exists() or (time.time() - p.stat().st_mtime) / 3600 > ttl_hours:
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None

def _write_cache(name: str, data: dict) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    _cache(name).write_text(json.dumps(data))


# --------------------------------------------------------------------------- #
# Earnings (yfinance, free)
# --------------------------------------------------------------------------- #

def _earnings_date(ticker: str) -> tuple[str | None, str]:
    cached = _read_cache(f"earn_{ticker}.json", EARN_TTL_HOURS)
    if cached is not None:
        return cached.get("date"), "ok" if cached.get("date") else "unavailable"
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        d = None
        try:
            ed = t.get_earnings_dates(limit=8)
            if ed is not None and not ed.empty:
                future = ed[ed.index > datetime.now(ed.index.tz)]
                if not future.empty:
                    d = future.index.min().date().isoformat()
        except Exception:
            pass
        if d is None:
            cal = getattr(t, "calendar", None)
            if isinstance(cal, dict):
                vals = cal.get("Earnings Date")
                if vals:
                    d = (vals[0].isoformat() if hasattr(vals[0], "isoformat")
                         else str(vals[0]))
        _write_cache(f"earn_{ticker}.json", {"date": d})
        return d, "ok" if d else "unavailable"
    except Exception:
        return None, "unavailable"


# --------------------------------------------------------------------------- #
# News + sentiment (Alpha Vantage)
# --------------------------------------------------------------------------- #

def _news(ticker: str, allow_fetch: bool = True) -> dict:
    cached = _read_cache(f"news_{ticker}.json", NEWS_TTL_HOURS)
    if cached is not None:
        cached = dict(cached); cached["from_cache"] = True
        return cached
    api_key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not api_key:
        return {"status": "unavailable", "note": "no AV key"}
    # Quota guard: don't spend a call we don't have. Stay technical-only.
    if not allow_fetch or _quota_remaining() <= 0:
        return {"status": "exhausted" if _quota_remaining() <= 0 else "skipped",
                "note": "AV daily quota budget reached; technical-only."}
    url = (f"{AV_BASE}?function=NEWS_SENTIMENT&tickers={ticker}"
           f"&limit=20&apikey={api_key}")
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            raw = json.loads(r.read().decode())
        _quota_increment()
    except Exception as e:
        return {"status": "error", "note": str(e)}
    if "Information" in raw or "Note" in raw:
        return {"status": "rate_limited",
                "note": "AV daily limit reached; try later."}
    feed = raw.get("feed")
    if not feed:
        return {"status": "unavailable", "note": "no news returned"}
    titles, scores = [], []
    for item in feed[:20]:
        for ts in item.get("ticker_sentiment", []):
            if ts.get("ticker") == ticker:
                try:
                    rel = float(ts.get("relevance_score", 0))
                    sc = float(ts.get("ticker_sentiment_score", 0))
                except (TypeError, ValueError):
                    rel = sc = 0.0
                if rel >= 0.1:
                    titles.append(item.get("title", "")[:120])
                    scores.append(sc)
    out = {"status": "ok" if titles else "unavailable",
           "titles": titles[:5], "scores": scores}
    _write_cache(f"news_{ticker}.json", out)
    return out


def _tags_from_headlines(titles: list[str]) -> list[str]:
    blob = " ".join(titles).lower()
    return [tag for tag, kws in TAG_KEYWORDS.items()
            if any(k in blob for k in kws)]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def get_catalyst(ticker: str, use_cache: bool = True,
                 allow_fetch: bool = True) -> Catalyst:
    ed, e_status = _earnings_date(ticker)
    days_to = None
    risk = False
    if ed:
        try:
            days_to = (date.fromisoformat(ed[:10]) - date.today()).days
            risk = 0 <= days_to <= EARNINGS_RISK_DAYS
        except Exception:
            pass

    news = _news(ticker, allow_fetch=allow_fetch)
    n_status = news.get("status", "unavailable")
    titles = news.get("titles", [])
    scores = news.get("scores", [])
    sent = (sum(scores) / len(scores)) if scores else None
    sent_label = None
    if sent is not None:
        sent_label = ("Bullish" if sent > 0.15 else
                      "Bearish" if sent < -0.15 else "Neutral")
    tags = _tags_from_headlines(titles)
    if risk and "earnings" not in tags:
        tags = ["earnings"] + tags

    # Direction: earnings risk dominates; otherwise sentiment.
    if risk:
        direction = "risky"
    elif sent is not None and sent > 0.15:
        direction = "supportive"
    elif sent is not None and sent < -0.15:
        direction = "risky"
    elif sent is not None:
        direction = "neutral"
    else:
        direction = "unknown"

    if n_status == "ok" and e_status == "ok":
        status, conf = "ok", ("high" if len(scores) >= 4 else "medium")
    elif n_status in ("rate_limited", "exhausted", "skipped"):
        # earnings may still be known; flag news as quota-limited.
        status = "partial" if e_status == "ok" else "rate_limited"
        conf = "low" if e_status == "ok" else "unavailable"
    elif n_status == "ok" or e_status == "ok":
        status, conf = "partial", "low"
    else:
        status, conf = "unavailable", "unavailable"

    note_bits = []
    if n_status != "ok":
        note_bits.append(f"news {n_status}")
    if e_status != "ok":
        note_bits.append(f"earnings {e_status}")

    return Catalyst(
        ticker=ticker, status=status, earnings_date=ed,
        days_until_earnings=days_to, earnings_risk_window=risk,
        headlines=titles, sentiment_score=(round(sent, 3) if sent is not None else None),
        sentiment_label=sent_label, tags=tags, direction=direction,
        confidence=conf, news_status=n_status, earnings_status=e_status,
        note="; ".join(note_bits),
    )


def catalyst_component(cat: Catalyst | None, allow_earnings: bool
                       ) -> tuple[float, list[str], list[str]]:
    """Return (component 0..1, penalties, notes) for the Swing Setup Score."""
    penalties, notes = [], []
    if cat is None or cat.status in ("unavailable", "rate_limited", "error",
                                     "exhausted", "skipped"):
        notes.append(f"catalyst incomplete ({cat.status if cat else 'no data'})")
        return 0.5, penalties, notes      # neutral, do not fake

    score = 0.5
    if cat.direction == "supportive":
        score = 0.8
        notes.append(f"news supportive ({cat.sentiment_label} "
                     f"{cat.sentiment_score})")
    elif cat.direction == "risky" and not cat.earnings_risk_window:
        score = 0.3
        notes.append(f"news risky ({cat.sentiment_label})")

    if cat.earnings_risk_window:
        if allow_earnings:
            score = min(score, 0.4)
            notes.append(f"earnings in {cat.days_until_earnings}d — elevated risk")
        else:
            score = 0.0
            penalties.append(f"earnings in {cat.days_until_earnings}d — not allowed "
                             f"this profile (watchlist only)")
    if cat.tags:
        notes.append("tags: " + ",".join(cat.tags))
    return score, penalties, notes


def coverage(tickers: list[str]) -> dict:
    """Report catalyst data status per ticker WITHOUT spending quota:
    cached (fresh on disk) / fetchable (budget remains) / quota_limited."""
    q = quota_status()
    rows = {}
    for t in tickers:
        if _read_cache(f"news_{t.upper()}.json", NEWS_TTL_HOURS) is not None:
            rows[t] = "cached"
        elif q["remaining"] > 0:
            rows[t] = "fetchable"
        else:
            rows[t] = "quota_limited"
    n_cov = sum(1 for v in rows.values() if v == "cached")
    return {"quota": q, "per_ticker": rows,
            "covered": n_cov, "total": len(tickers)}


def format_coverage(cov: dict) -> str:
    q = cov["quota"]
    return (f"  Catalyst coverage: {cov['covered']}/{cov['total']} cached | "
            f"AV quota {q['used']}/{q['limit']} used, {q['remaining']} left "
            f"({q['state']})")


def format_catalyst(cat: Catalyst) -> str:
    L = [f"  {cat.ticker}: [{cat.status}] dir={cat.direction} conf={cat.confidence}"]
    if cat.earnings_date:
        L.append(f"    earnings {cat.earnings_date} (in {cat.days_until_earnings}d)"
                 + ("  ⚠ RISK WINDOW" if cat.earnings_risk_window else ""))
    if cat.sentiment_score is not None:
        L.append(f"    sentiment {cat.sentiment_score} ({cat.sentiment_label})")
    if cat.tags:
        L.append(f"    tags: {', '.join(cat.tags)}")
    for h in cat.headlines[:3]:
        L.append(f"    • {h}")
    if cat.note:
        L.append(f"    ({cat.note})")
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    for t in (sys.argv[1:] or ["NVDA", "AAPL"]):
        print(format_catalyst(get_catalyst(t)))
