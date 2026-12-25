"""Market context: the macro regime, company catalysts, news, and what they led to.

Three layers, most authoritative first, each with a limited role:

1. **Macro panel** (FRED, free, official, revision-dated through ALFRED):
   growth, inflation, rates, credit and financial conditions, sentiment. Each
   series is shown as its latest value, its percentile over ten years and its
   change over three months, and a few stated rules raise regime flags.
2. **Filing catalysts** (SEC EDGAR, the primary source): 8-K item codes with
   acceptance times, insider Form 4 counts, the next earnings date.
3. **News** (the free stack's multi-provider feed): each headline tagged by
   deterministic keyword rules for event type, direction and materiality, and
   linked to nearby filings for review. Item codes alone cannot verify a claim.
   Headlines are claims; an unconfirmed one stays UNVERIFIED.

None of it ranks or sizes anything. `CLAUDE.md`: news sentiment alone is never
alpha. The research is specific about why: LLM headline signals decayed as
adoption rose (Lopez-Lira and Tang), and backtests of them are inflated by
memorization (Gao, Jiang and Yan; Glasserman and Lin). So this layer feeds
context and alerts now, and earns influence only through `learn()`: every event
is logged with the time it was first seen, and the forward returns that
followed each event type are measured once enough have accumulated. That is
the honest form of "learning": evidence accumulates; nothing rewrites itself.

The automated paths use no language model, so a run every ten minutes is free.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["MACRO_SERIES", "MATERIAL_ITEMS", "Event", "EventLog", "filing_events", "learn",
           "macro_panel", "regime_flags", "tag_headline"]

# --------------------------------------------------------------------------- macro

#: FRED id -> (label, group). Chosen from the Chicago Fed, Atlanta Fed and ICE
#: BofA series that are free and updated at least weekly, plus Michigan sentiment.
MACRO_SERIES: dict[str, tuple[str, str]] = {
    "GDPNOW": ("Atlanta Fed GDPNow, % SAAR", "growth"),
    "ICSA": ("Initial jobless claims", "growth"),
    "WEI": ("NY Fed Weekly Economic Index", "growth"),
    "T5YIE": ("5-year breakeven inflation, %", "inflation"),
    "DGS10": ("10-year Treasury yield, %", "rates"),
    "T10Y2Y": ("10y minus 2y Treasury, pts", "rates"),
    "DFF": ("Fed funds effective, %", "rates"),
    "BAMLH0A0HYM2": ("High-yield OAS, %", "credit"),
    "BAMLH0A3HYC": ("CCC-and-lower OAS, %", "credit"),
    "NFCI": ("Chicago Fed NFCI (above 0 = tighter than average)", "conditions"),
    "STLFSI4": ("St. Louis Fed Financial Stress Index", "conditions"),
    "UMCSENT": ("Michigan consumer sentiment", "sentiment"),
    "VIXCLS": ("VIX", "sentiment"),
}


@dataclass
class MacroReading:
    series: str
    label: str
    group: str
    value: float | None
    date: str = ""
    percentile_10y: float | None = None
    change_3m: float | None = None
    note: str = ""


def summarize_series(series: str, obs: list[tuple[str, float]], *, today: dt.date) -> MacroReading:
    label, group = MACRO_SERIES.get(series, (series, "other"))
    if not obs:
        return MacroReading(series, label, group, None, note="UNKNOWN: FRED returned nothing")
    dates = [dt.date.fromisoformat(d) for d, _ in obs]
    vals = [v for _, v in obs]
    last_d, last_v = dates[-1], vals[-1]
    window = [v for d, v in zip(dates, vals, strict=True) if d >= last_d - dt.timedelta(days=3652)]
    pct = sum(1 for v in window if v <= last_v) / len(window) if window else None
    past = [v for d, v in zip(dates, vals, strict=True) if d <= last_d - dt.timedelta(days=91)]
    change = last_v - past[-1] if past else None
    stale = (today - last_d).days
    note = f"latest observation {stale} days old" if stale > 45 else ""
    return MacroReading(series, label, group, last_v, str(last_d), pct, change, note)


def macro_panel(stack: Any, *, today: dt.date | None = None) -> list[MacroReading]:
    """One reading per series; a provider failure is UNKNOWN, never a default."""
    from jarvis.providers.free_stack import ProviderUnavailable

    today = today or dt.date.today()
    start = today - dt.timedelta(days=3660)
    out = []
    for series in MACRO_SERIES:
        try:
            obs = stack.fred(series, start, ttl=6 * 3600)
        except ProviderUnavailable as exc:
            label, group = MACRO_SERIES[series]
            out.append(MacroReading(series, label, group, None, note=f"UNKNOWN ({exc})"))
            continue
        out.append(summarize_series(series, obs, today=today))
    return out


def regime_flags(panel: Iterable[MacroReading]) -> tuple[list[str], str]:
    """Stated rules, printed with their thresholds. Not a forecast."""
    r = {m.series: m for m in panel if not m.note and m.value is not None}
    flags: list[str] = []

    def v(s):
        return r[s].value if s in r else None

    hy = r.get("BAMLH0A0HYM2")
    if hy and hy.value is not None and ((hy.percentile_10y or 0) >= 0.80 or (hy.change_3m or 0) > 1.0):
        flags.append("credit stress: high-yield spread in its top 20% of ten years or up over 1 point in 3 months")
    if v("NFCI") is not None and v("NFCI") > 0:
        flags.append("financial conditions tighter than average (NFCI above 0)")
    if v("T10Y2Y") is not None and v("T10Y2Y") < 0:
        flags.append("yield curve inverted (10y below 2y)")
    if v("VIXCLS") is not None and v("VIXCLS") >= 25:
        flags.append("high volatility (VIX at or above 25)")
    um = r.get("UMCSENT")
    if um and um.percentile_10y is not None and um.percentile_10y <= 0.20:
        flags.append("weak consumer sentiment (Michigan index in its bottom 20% of ten years)")
    if v("GDPNOW") is not None and v("GDPNOW") < 1.0:
        flags.append("slow growth nowcast (GDPNow below 1%)")
    stress = sum(1 for f in flags if f.startswith(("credit stress", "financial conditions", "high volatility")))
    complete = all(k in r for k in ("VIXCLS", "NFCI", "BAMLH0A0HYM2", "T10Y2Y", "UMCSENT", "GDPNOW"))
    label = "stressed" if stress >= 2 else "watch" if flags else "benign" if complete else "unknown"
    return flags, label


# --------------------------------------------------------------------------- catalysts

#: 8-K items that are catalysts in their own right. Red flags first.
MATERIAL_ITEMS: dict[str, str] = {
    "4.02": "non-reliance on prior financials (restatement)",
    "1.03": "bankruptcy or receivership",
    "3.01": "delisting or listing-rule failure notice",
    "2.06": "material impairment",
    "4.01": "change of auditor",
    "5.02": "director or officer departure or appointment",
    "1.01": "material definitive agreement",
    "1.02": "termination of a material agreement",
    "2.01": "completed acquisition or disposition",
    "2.02": "results of operations (earnings)",
    "2.05": "exit or restructuring costs",
    "3.02": "unregistered equity sale",
    "5.01": "change in control",
    "7.01": "Regulation FD disclosure",
    "8.01": "other events",
}
RED_FLAG_ITEMS = {"4.02", "1.03", "3.01", "2.06", "4.01"}
HIGH_ITEMS = RED_FLAG_ITEMS | {"5.02", "1.01", "1.02", "2.01", "2.02", "5.01", "2.05"}


@dataclass
class Event:
    symbol: str
    kind: str            # filing:8-K:2.02, filing:form4, news:mna, ...
    time: str            # ISO UTC, when the source says it happened
    title: str
    source: str
    materiality: str     # high | medium | low
    direction: str = "unknown"  # positive | negative | unknown
    confirmed: bool = False
    url: str = ""
    first_seen: str = ""
    related_filing: str = ""

    @property
    def id(self) -> str:
        identity = f"{self.symbol}|{self.kind}|{self.time[:16]}|{self.title}"
        if self.kind.startswith("filing:"):
            identity = f"{self.symbol}|{self.kind}|{self.source}"
        return hashlib.sha256(identity.encode()).hexdigest()[:20]


def filing_events(symbol: str, submissions: dict, *, since: dt.datetime) -> list[Event]:
    """8-K items and Form 4s from an EDGAR submissions document."""
    r = submissions.get("filings", {}).get("recent", {})
    out: list[Event] = []
    forms = r.get("form", [])
    for i, form in enumerate(forms):
        try:
            when = r["acceptanceDateTime"][i]
            acc = r["accessionNumber"][i]
            if not acc:
                continue
            t = dt.datetime.fromisoformat(str(when).replace("Z", "+00:00"))
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if t.tzinfo is None:
            continue  # no trustworthy publication zone
        t = t.astimezone(dt.UTC)
        if t < since:
            continue
        url = f"https://www.sec.gov/Archives/edgar/data/{int(submissions.get('cik', 0))}/{acc.replace('-', '')}/"
        if form.startswith("8-K"):
            raw_items = r.get("items") or []
            raw = raw_items[i] if i < len(raw_items) else ""
            items = [x.strip() for x in str(raw or "").split(",") if x.strip()]
            for item in items or ["?"]:
                if item == "9.01":
                    continue  # exhibits only
                mat = "high" if item in HIGH_ITEMS else "medium" if item in MATERIAL_ITEMS else "low"
                direction = "negative" if item in RED_FLAG_ITEMS else "unknown"
                out.append(Event(symbol, f"filing:8-K:{item}", t.isoformat(), f"8-K item {item}: "
                                 f"{MATERIAL_ITEMS.get(item, 'unclassified item')}", f"SEC EDGAR {acc}",
                                 mat, direction, True, url))
        elif form in {"10-Q", "10-K", "10-Q/A", "10-K/A"}:
            out.append(Event(symbol, f"filing:{form}", t.isoformat(), f"{form} filed",
                             f"SEC EDGAR {acc}", "medium", "unknown", True, url))
        elif form == "4":
            out.append(Event(symbol, "filing:form4", t.isoformat(), "Form 4 insider transaction filed",
                             f"SEC EDGAR {acc}", "low", "unknown", True, url))
    return out


_RULES: list[tuple[str, str, str]] = [
    # kind, materiality, pattern
    ("mna", "high", r"\b(acquir\w*|merger|merge|takeover|buyout|to buy|bid for|tender offer)\b"),
    ("guidance", "high", r"\b(guidance|outlook|forecast)\b"),
    ("earnings", "high", r"\b(earnings|quarterly results|q[1-4] results|eps|revenue (beat|miss)|beats estimates|misses estimates)\b"),
    ("legal_regulatory", "high", r"\b(sec probe|doj|ftc|antitrust|investigation|subpoena|lawsuit|sued|indict\w*|export (ban|curb|control)s?|sanction\w*)\b"),
    ("management", "high", r"\b(ceo|cfo|chief executive|chief financial)\b.*\b(resign\w*|steps? down|depart\w*|appoint\w*|named|fired|ousted)\b"),
    ("capital", "medium", r"\b(buyback|repurchase|dividend|stock offering|secondary offering|convertible|dilut\w*|share sale)\b"),
    ("analyst", "medium", r"\b(upgrade\w*|downgrade\w*|price target|initiat\w* coverage|reiterat\w*)\b"),
    ("deal_product", "medium", r"\b(contract|partnership|agreement|launch\w*|fda approv\w*|approval|wins? order)\b"),
]
_POS = r"\b(beat\w*|raise[sd]?|upgrade\w*|record|surge\w*|jump\w*|soar\w*|approv\w*|wins?|boost\w*|tops?)\b"
_NEG = r"\b(miss\w*|cut\w*|lower\w*|downgrade\w*|plunge\w*|slump\w*|probe|investigation|lawsuit|sued|warn\w*|delay\w*|recall\w*|resign\w*|ban)\b"


_POSSIBLY_RELATED = {"mna": {"1.01", "2.01", "5.01", "7.01", "8.01"}, "earnings": {"2.02"}, "guidance": {"2.02", "7.01"},
             "management": {"5.02"}, "capital": {"8.01", "3.02", "1.01"}, "deal_product": {"1.01", "8.01", "7.01"},
             "legal_regulatory": {"8.01", "7.01"}}


def tag_headline(text: str) -> tuple[str, str, str]:
    """(kind, materiality, direction) by fixed keyword rules; ('other','low',...) if none match."""
    t = text.lower()
    kind, mat = "other", "low"
    for k, m, pat in _RULES:
        if re.search(pat, t):
            kind, mat = k, m
            break
    pos, neg = bool(re.search(_POS, t)), bool(re.search(_NEG, t))
    direction = "positive" if pos and not neg else "negative" if neg and not pos else "unknown"
    return kind, mat, direction


#: Opinion, listicle and personal-finance pieces: commentary, not catalysts.
_OPINION = (r"\b(stocks? to (buy|own|hold|watch)|best (\w+ )?stocks?|should you buy|is (it|\w+) (still )?a buy|"
            r"buy (now|before|while)|here'?s (why|what|how)|prediction|could make you|millionaire|"
            r"dividend income|\d+ (\w+ )?stocks?\b|top picks?|my price target|for the next decade|industry outlook|highlights)")
_ALIASES_EXTRA = {"GOOG": ["google"], "GOOGL": ["google"], "META": ["facebook"], "BRK-B": ["berkshire"]}
_GENERIC = {"the", "first", "american", "united", "general", "national", "global", "international", "new"}


def aliases_for(symbol: str, name: str | None) -> list[str]:
    """Ticker plus the first distinctive word of the registered company name."""
    out = [symbol.lower(), *_ALIASES_EXTRA.get(symbol.upper(), [])]
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z&.'-]+", name or "") if w.lower() not in _GENERIC]
    if words and len(words[0]) >= 3:
        out.append(words[0].lower().strip(".,"))
    return list(dict.fromkeys(out))


def news_events(symbol: str, items: list[dict], filings: list[Event], aliases: Iterable[str] = ()) -> list[Event]:
    names = [a for a in aliases if a] or [symbol.lower()]
    out = []
    for it in items:
        title = str(it.get("headline") or it.get("title") or "").strip()
        if not title:
            continue
        raw = it.get("datetime") or it.get("published") or it.get("time")
        try:
            t = (dt.datetime.fromtimestamp(float(raw), dt.UTC) if str(raw).replace(".", "").isdigit()
                 else dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00")))
        except (TypeError, ValueError):
            continue
        if t.tzinfo is None:
            continue  # no trustworthy publication zone
        t = t.astimezone(dt.UTC)
        kind, mat, direction = tag_headline(title)
        low_title = title.lower()
        if not any(re.search(rf"\b{re.escape(a)}\b", low_title) for a in names):
            kind, mat = "mention", "low"      # the company is not the subject of the headline
        elif re.search(_OPINION, low_title):
            kind, mat = "opinion", "low"      # commentary about the stock, not news from it
        want = _POSSIBLY_RELATED.get(kind, set())
        related = next((f.source for f in filings if f.symbol == symbol
                        and f.kind.startswith("filing:8-K") and f.kind.split(":")[-1] in want
                        and abs((dt.datetime.fromisoformat(f.time) - t).total_seconds()) <= 86400
                        ), "")
        out.append(Event(symbol, f"news:{kind}", t.isoformat(), title,
                         str(it.get("source") or it.get("provider") or "news"), mat, direction, False,
                         str(it.get("url") or ""), related_filing=related))
    return out


# --------------------------------------------------------------------------- log and learning

class EventLog:
    """Append-only JSONL of every event, stamped with when JARVIS first saw it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._ids: set[str] | None = None

    def ids(self) -> set[str]:
        if self._ids is None:
            self._ids = set()
            if self.path.exists():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    try:
                        row = json.loads(line)
                        self._ids.add(row["id"])
                        if row["kind"].startswith("filing:"):
                            self._ids.add(Event(**{k: row[k] for k in Event.__dataclass_fields__ if k in row}).id)
                    except (ValueError, KeyError):
                        continue
        return self._ids

    def add(self, events: Iterable[Event], *, now: dt.datetime | None = None) -> list[Event]:
        """Write the events not seen before; return them."""
        now = now or dt.datetime.now(dt.UTC)
        new = []
        known = self.ids()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for e in events:
                if e.id in known:
                    continue
                e.first_seen = now.isoformat()
                fh.write(json.dumps({"id": e.id, **e.__dict__}) + "\n")
                known.add(e.id)
                new.append(e)
        return new

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out


@dataclass
class LearnRow:
    kind: str
    direction: str
    horizon: int
    n: int
    mean_excess: float | None = None
    hit_rate: float | None = None
    ci95: tuple[float, float] | None = None
    note: str = ""


def learn(events: list[dict], closes: Any, *, horizons: tuple[int, ...] = (1, 5, 20),
          min_n: int = 30, seed: int = 0) -> list[LearnRow]:
    """Forward excess return over SPY after each event type, from the session after first_seen.

    `closes(symbol)` returns a date-indexed close series or None. Entry is the
    close of the first session after JARVIS first saw the event -- what could
    actually have been done -- so a headline that moved the stock before it
    reached the feed earns nothing here. Below `min_n` the row is reported with
    its count and no statistics: small samples of event returns are mostly noise.
    """
    from functools import lru_cache

    import numpy as np
    import pandas as pd

    from jarvis.research.followup import _instant, observation

    @lru_cache(maxsize=256)
    def bars(symbol):
        series = closes(symbol)
        if series is None or isinstance(series, dict):
            return series
        dates = pd.DatetimeIndex(series.index).date
        if len(set(dates)) != len(dates):
            return None
        return dict(zip(dates, series, strict=True))

    reader = closes if hasattr(closes, "paired") else bars
    now = dt.datetime.now(dt.UTC)
    groups: dict[tuple[str, str, int], dict] = {}
    for e in events:
        try:
            seen = _instant(e["first_seen"])
            if _instant(e["time"]) > seen or seen > now:
                continue
        except (KeyError, ValueError, TypeError):
            continue
        for h in horizons:
            result = observation(seen, e["symbol"], reader, h, now)
            if result is None:
                continue
            group = groups.setdefault((e["kind"], e.get("direction", "unknown"), h), {})
            group[e["symbol"], result["entry"]] = result["excess"]
    rng = np.random.default_rng(seed)
    out = []
    for (kind, direction, h), samples in sorted(groups.items()):
        xs = list(samples.values())
        row = LearnRow(kind, direction, h, len(xs))
        if len(xs) < min_n:
            row.note = f"only {len(xs)} events (needs {min_n}): no statistics yet"
        else:
            a = np.asarray(xs)
            row.mean_excess, row.hit_rate = float(a.mean()), float((a > 0).mean())
            # Same-day names move together. Resample contiguous blocks of
            # entry dates at least as long as the overlapping return horizon.
            by_day: dict[str, list[float]] = {}
            for (_, day), value in samples.items():
                by_day.setdefault(day, []).append(value)
            totals = np.array([(sum(v), len(v)) for _, v in sorted(by_day.items())])
            n = len(totals)
            row.note = f"descriptive only, {n} entry dates; no independent edge test"
            if n >= min_n and n >= 2 * h:
                starts = rng.integers(0, n, (2000, math.ceil(n / h)))
                ix = ((starts[:, :, None] + np.arange(h)) % n).reshape(2000, -1)[:, :n]
                draws = totals[ix].sum(axis=1)
                lo, hi = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
                row.ci95 = (float(lo), float(hi))
        out.append(row)
    return out


# --------------------------------------------------------------------------- one collection pass

def collect(layer: Any, settings: Any, symbols: list[str], *, days: int = 3,
            log: EventLog | None = None, health: dict | None = None) -> tuple[list[Event], list[Event]]:
    """Filings and news for `symbols` over the last `days`. Returns (all, new)."""
    from jarvis.providers.clients import SecEdgarClient
    from jarvis.providers.free_stack import ProviderUnavailable

    since = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
    ciks = {s: layer.cik(s) for s in symbols}

    async def fetch_all() -> dict[str, dict]:
        out: dict[str, dict] = {}
        async with SecEdgarClient(settings) as client:
            for s, cik in ciks.items():
                if not cik:
                    continue
                try:
                    out[s] = await client.get_submissions(cik)
                except Exception:  # one company's failure must not hide the rest
                    continue
                await asyncio.sleep(0.15)  # well under SEC fair access (10/s)
        return out

    try:
        subs = asyncio.run(fetch_all())
    except Exception:
        subs = {}
    response = {}
    try:
        response = layer.stack.news(symbols, days=days, sentiment_for=0)
        feed = response["items"]
    except (ProviderUnavailable, KeyError):
        feed = []
    if health is not None:
        health.update(sec_ok=len(subs), sec_requested=len(symbols),
                      news_ok=response.get("providers_used", []),
                      news_failed=sorted(response.get("unavailable", {})))
    try:
        sectors = json.loads((layer.data / "reference/sectors.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        sectors = {}
    events: list[Event] = []
    for s in symbols:
        filings = filing_events(s, subs[s], since=since) if s in subs else []
        mine = [it for it in feed if s in [str(x).upper() for x in (it.get("symbols") or it.get("related") or [])]]
        events += filings + news_events(s, mine, filings, aliases_for(s, (sectors.get(s) or {}).get("name")))
    new = log.add(events) if log is not None else events
    return events, new


def watchlist(data: Path) -> list[str]:
    """Holdings (held_symbols.json), the latest pipeline book, and data/live/watchlist.json."""
    out: list[str] = []
    with contextlib.suppress(OSError, ValueError, KeyError):
        out += json.loads((data / "real/held_symbols.json").read_text(encoding="utf-8"))["symbols"]
    books = sorted((data / "research/notes").glob("pipeline_*.evidence.json"))
    if books:
        try:
            items = json.loads(books[-1].read_text(encoding="utf-8"))["items"]
            out += [i["key"].split(".")[0] for i in items if i["key"].endswith(".weight")]
        except (OSError, ValueError, KeyError):
            pass
    with contextlib.suppress(OSError, ValueError):
        out += json.loads((data / "live/watchlist.json").read_text(encoding="utf-8"))
    funds = {"VOO", "SPY", "QQQ", "SMH", "GLD", "XLU", "XLV", "XLE"}
    return [s for s in dict.fromkeys(x.upper() for x in out) if s not in funds]


def alert_text(events: list[Event], limit: int = 8) -> str:
    high = [e for e in events if e.materiality == "high"]
    lines = []
    for e in sorted(high, key=lambda e: (e.kind.startswith("news"), e.time))[:limit]:
        tag = "FILED" if e.kind.startswith("filing") else "UNVERIFIED"
        lines.append(f"{e.symbol} [{tag}] {e.title[:110]} ({e.time[:16].replace('T', ' ')} UTC)")
    extra = len(high) - len(lines)
    return "\n".join(lines) + (f"\n+{extra} more" if extra > 0 else "")


def _isfinite(x) -> bool:
    return x is not None and math.isfinite(x)
