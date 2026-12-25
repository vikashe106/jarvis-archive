"""Event-time research briefs and benchmark outcomes. No broker or order path."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from jarvis.core.clock import next_trading_day, regular_session_window, to_et

HORIZONS = (1, 5, 20)
COST_BPS = 21.6  # research_ledger.jsonl #35, pending H-012efbe387
VERSION = "event-review-v1"


def _instant(value: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError("missing time zone")
    return t.astimezone(dt.UTC)


def observation(seen, symbol, bars, horizon, now):
    """Conservative next-session close proxy, never a contemporaneous fill.

    bars(symbol) maps exchange dates to total-return closes. Never slide
    an endpoint to a different session when a symbol has missing history.
    """
    entry = next_trading_day(to_et(seen).date())
    end = entry
    for _ in range(horizon):
        end = next_trading_day(end)
    if regular_session_window(end).end > now:
        return None
    if hasattr(bars, "paired"):
        for candidate, source in bars.paired:
            result = observation(seen, symbol, candidate, horizon, now)
            if result is not None:
                return {**result, "source": source}
        return None
    values = []
    for ticker in (symbol, "SPY"):
        series = bars(ticker)
        if series is None:
            return None
        pair = [series.get(day) for day in (entry, end)]
        if not all(x is not None and math.isfinite(x) and x > 0 for x in pair):
            return None
        values.extend(float(v) for v in pair)
    a, b, c, d = values
    benchmark = d / c - 1
    net = b / a - 1 - COST_BPS / 10000
    return dict(entry=str(entry), end=str(end), sessions=horizon,
                price_basis="local total-return closes, next-session proxy",
                prices=values, benchmark="SPY", benchmark_return=benchmark,
                cost_bps=COST_BPS, net_before_tax=net, excess=net-benchmark,
                classification="hypothetical, no fill or adoption",
                measured_at=now.isoformat())


def brief(event, now):
    status = "INVESTIGATING"
    reason = "Material disclosure. Check the source text against prior guidance."
    try:
        first = _instant(event["first_seen"])
        if _instant(event["time"]) > first or first > now:
            raise ValueError
    except (KeyError, ValueError, TypeError):
        status, reason = "REJECTED", "Missing or inconsistent availability timestamps"
    else:
        if event["kind"].startswith("news:"):
            status, reason = "INSUFFICIENT EVIDENCE", "Headline only. Verify the specific claim."
        elif event["materiality"] != "high":
            status, reason = "WATCHLIST", "Background disclosure only"
    return dict(version=VERSION, observed_at=now.isoformat(), event=event,
                status=status, reason=reason, expectations="UNKNOWN",
                reaction="UNKNOWN", unpriced_effect="UNKNOWN", portfolio_impact="UNKNOWN",
                counterthesis="Previously anticipated or immaterial to cash flows.",
                invalidation="Original disclosure is superseded or already reflected in guidance.",
                next_check="Review accession and earlier disclosure, then measure against SPY.",
                flow="UNKNOWN: a quote or chain snapshot does not establish trade direction")


def update(path: Path, events, now, bars=None):
    """A unique event and horizon are inserted only once, including on restart."""
    path.parent.mkdir(parents=True, exist_ok=True)
    added = settled = pending = 0
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS briefs(id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS outcomes(id TEXT, h INTEGER, body TEXT NOT NULL, PRIMARY KEY(id,h))")
        estimates = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='estimates'").fetchone()
        for event in events:
            if db.execute("SELECT 1 FROM briefs WHERE id=?", (event["id"],)).fetchone():
                continue
            row = brief(event, now)
            if estimates and row["status"] != "REJECTED":
                # A forecast first observed after publication is potentially contaminated.
                prior = db.execute(
                    "SELECT source,seen,digest,body FROM estimates WHERE symbol=? AND seen<? "
                    "ORDER BY seen DESC LIMIT 1", (event["symbol"], _instant(event["time"]).isoformat())
                ).fetchone()
                if prior:
                    row["expectations"] = dict(source=prior[0], first_seen=prior[1], digest=prior[2],
                                               periods=len(json.loads(prior[3])), surprise="UNKNOWN",
                                               caveat="earlier snapshot only, freshness UNKNOWN")
            added += db.execute("INSERT OR IGNORE INTO briefs VALUES(?,?)",
                                (event["id"], json.dumps(row, allow_nan=False))).rowcount
        if bars is not None:
            for key, body in db.execute("SELECT id,body FROM briefs"):
                item = json.loads(body)
                if item["status"] == "REJECTED":
                    continue
                event = item["event"]
                done = {r[0] for r in db.execute("SELECT h FROM outcomes WHERE id=?", (key,))}
                for h in HORIZONS:
                    if h in done:
                        continue
                    result = observation(_instant(event["first_seen"]), event["symbol"], bars, h, now)
                    if result is None:
                        pending += 1
                    else:
                        settled += db.execute("INSERT OR IGNORE INTO outcomes VALUES(?,?,?)",
                                              (key, h, json.dumps(result, allow_nan=False))).rowcount
        return dict(new=added, measured=settled, pending_or_missing=pending)


def daily_bars(data):
    from functools import lru_cache

    from jarvis.storage.bars import BarRepository

    def reader(folder):
        repo = BarRepository(folder)

        @lru_cache(maxsize=256)
        def read(symbol):
            f = repo.read(symbol, adjustment="total_return")
            if f.empty or f.date.duplicated().any():
                return None
            return {dt.date.fromisoformat(str(day)[:10]): price
                    for day, price in zip(f.date, f.adj_close, strict=True)}
        return read

    research = reader(data / "research/eodhd")
    local = reader(data / "historical")

    def bars(symbol):
        return research(symbol) or local(symbol)

    bars.paired = ((research, "EODHD eod/splits/div"), (local, "historical store, upstream UNKNOWN"))
    return bars


def review(path, limit=10):
    if not path.exists():
        return "UNKNOWN: no research history"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        lines = []
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "estimates" in tables:
            for symbol, source, seen, body in db.execute(
                "SELECT symbol,source,seen,body FROM estimates ORDER BY seen DESC LIMIT ?", (limit,)
            ):
                lines.append(f"{symbol} | {source} | first seen {seen} | {len(json.loads(body))} periods, snapshot only")
        if "briefs" not in tables:
            return "\n".join([*lines, "UNKNOWN: no event briefs yet"])
        for key, body in db.execute("SELECT id,body FROM briefs ORDER BY rowid DESC LIMIT ?", (limit,)):
            item = json.loads(body)
            event = item["event"]
            lines.append(f"{item['status']} {event['symbol']} {event['title']} [{key}]")
            lines.append(f"  {event['source']} {event.get('url','')} | published {event.get('time')} | first seen {event.get('first_seen')}")
            lines.extend(f"  {k}: {v}" for k, v in item.items() if k not in {"event", "status"})
            for (result,) in db.execute("SELECT body FROM outcomes WHERE id=? ORDER BY h", (key,)):
                lines.append("  " + result)
        return "\n".join(lines) or "No events recorded"


def save_estimates(path, symbol, estimates, observed_at, source):
    """Keep first receipt of every change, including reversions. No retrospective data."""
    if not estimates or not all(isinstance(e, dict) and e.get("date") and e.get("horizon")
                                for e in estimates):
        raise ValueError("missing estimate periods")
    stamp = _instant(observed_at).isoformat()
    data = json.dumps(estimates, sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(data.encode()).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS estimates(symbol TEXT, source TEXT, seen TEXT, digest TEXT, body TEXT, PRIMARY KEY(symbol,source,seen))")
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT seen,digest FROM estimates WHERE symbol=? AND source=? ORDER BY seen DESC LIMIT 1",
                         (symbol, source)).fetchone()
        if row and row[1] == digest:
            return False
        if row and stamp <= row[0]:
            raise ValueError("out-of-order snapshot")
        db.execute("INSERT INTO estimates VALUES(?,?,?,?,?)", (symbol, source, stamp, digest, data))
    return True


def next_symbol(path, symbols, feed):
    """Reserve the least recently attempted name before I/O, even on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS rotation(feed TEXT, symbol TEXT, seq INTEGER, PRIMARY KEY(feed,symbol))")
        db.execute("BEGIN IMMEDIATE")
        attempts = dict(db.execute("SELECT symbol,seq FROM rotation WHERE feed=?", (feed,)))
        symbol = min(symbols, key=lambda s: attempts.get(s, 0))
        db.execute("INSERT OR REPLACE INTO rotation VALUES(?,?,?)",
                   (feed, symbol, max(attempts.values(), default=0) + 1))
        return symbol
