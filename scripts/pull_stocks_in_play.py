"""Overnight data pull for experiment E2 ("stocks in play"). Data only: no test.

    python scripts/pull_stocks_in_play.py          # resumable; safe to re-run

For every trading day 2016-2026, in date order:
  1. first-5-minute SIP bars (09:30-09:34 ET) for every name in that quarter's
     point-in-time liquid universe (data/reference/liquid_universe snapshots,
     which include later-delisted names -> no survivorship from the list);
  2. relative opening volume (RVOL5) against each name's prior 14 sessions;
  3. full regular-session 1-minute bars for the top 40 names by RVOL5 (a
     superset of any rule the preregistration will choose).
Output: C:\\Users\\you\\jarvis\\data\\research\\sip\\YYYY-MM-DD.parquet (+ _open.parquet).
Runs without Claude; progress in data\\research\\sip\\pull.log.
"""

from __future__ import annotations

import datetime as dt
import glob
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zoneinfo
from pathlib import Path

import pandas as pd

DATA = Path(r"C:\Users\you\jarvis\data")
OUT = DATA / "research/sip"
ET = zoneinfo.ZoneInfo("America/New_York")
TOP = 40
BATCH = 100
LOOKBACK = 14


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pull.log").open("a", encoding="utf-8") as fh:
        fh.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}\n")


def headers() -> dict[str, str]:
    from dotenv import dotenv_values

    v = dotenv_values(DATA.parent / ".env")
    return {"APCA-API-KEY-ID": v["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": v["ALPACA_API_SECRET"]}


def get(url: str, h: dict[str, str]) -> dict:
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                time.sleep(0.34)  # ~175 requests/minute, under the free limit
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(10 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("gave up")


def alpaca_symbol(sym: str) -> str | None:
    """Tiingo-style symbol -> Alpaca's. Share classes BRK-B -> BRK.B; preferreds,
    warrants and units are not common stock and are skipped."""
    s = sym.upper()
    if any(tag in s for tag in ("-P-", "-WS", "-CL", "-U", "-R")) or s.endswith("-P"):
        return None
    return s.replace("-", ".")


def bars(symbols: list[str], start: dt.datetime, end: dt.datetime, h) -> list[dict]:
    """Bars for a batch; a symbol Alpaca rejects is dropped and the batch retried."""
    symbols = list(symbols)
    for _ in range(len(symbols)):
        try:
            return _bars(symbols, start, end, h)
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")
            if e.code == 400 and "invalid symbol:" in msg:
                bad = msg.split("invalid symbol:")[1].split('"')[0].strip()
                if bad in symbols:
                    symbols.remove(bad)
                    log(f"skipped invalid symbol {bad}")
                    if not symbols:
                        return []
                    continue
            raise
    return []


def _bars(symbols: list[str], start: dt.datetime, end: dt.datetime, h) -> list[dict]:
    rows, token = [], None
    while True:
        q = {"symbols": ",".join(symbols), "timeframe": "1Min", "limit": 10000, "feed": "sip",
             "adjustment": "split", "start": start.astimezone(dt.UTC).isoformat().replace("+00:00", "Z"),
             "end": end.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")}
        if token:
            q["page_token"] = token
        d = get("https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(q), h)
        for sym, bs in (d.get("bars") or {}).items():
            rows += [{"symbol": sym, "t": b["t"], "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"],
                      "v": b["v"], "n": b.get("n")} for b in bs]
        token = d.get("next_page_token")
        if not token:
            return rows


def universe_by_quarter() -> list[tuple[dt.date, list[str]]]:
    out = []
    for f in sorted(glob.glob(str(DATA / "reference/liquid_universe/*.parquet"))):
        d = pd.read_parquet(f)
        ok = d[(d["passed"]) & (d["price"] > 5) & (d["dollar_volume"] > 10e6)]
        syms = {alpaca_symbol(x) for x in ok["symbol"].astype(str)}
        out.append((dt.date.fromisoformat(Path(f).stem), sorted(x for x in syms if x)))
    return out


def main() -> int:
    h = headers()
    days = sorted(pd.read_parquet(DATA / "research/intraday/SPY_minutes.parquet")["date"].unique())
    quarters = universe_by_quarter()
    log(f"start: {len(days)} days, {len(quarters)} universe snapshots")
    opens: dict[str, list[float]] = {}  # symbol -> recent first-5-min volumes
    for day in days:
        day = pd.Timestamp(day).date()
        q = [u for d0, u in quarters if d0 <= day]
        if not q:
            continue
        universe = q[-1]
        open_path, full_path = OUT / f"{day}_open.parquet", OUT / f"{day}.parquet"
        o0 = dt.datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET)
        if open_path.exists():
            first = pd.read_parquet(open_path)
        else:
            rows = []
            for i in range(0, len(universe), BATCH):
                rows += bars(universe[i:i + BATCH], o0, o0 + dt.timedelta(minutes=5), h)
            first = pd.DataFrame(rows)
            first.to_parquet(open_path)
        if first.empty:
            continue
        vol5 = first.groupby("symbol")["v"].sum()
        rvol = {}
        for sym, v in vol5.items():
            hist = opens.get(sym, [])
            if len(hist) >= LOOKBACK and sum(hist[-LOOKBACK:]) > 0:
                rvol[sym] = v / (sum(hist[-LOOKBACK:]) / LOOKBACK)
            opens.setdefault(sym, []).append(float(v))
            opens[sym] = opens[sym][-LOOKBACK:]
        if not full_path.exists() and rvol:
            top = sorted(rvol, key=rvol.get, reverse=True)[:TOP]
            rows = bars(top, o0, dt.datetime(day.year, day.month, day.day, 16, 0, tzinfo=ET), h)
            full = pd.DataFrame(rows)
            full["rvol5"] = full["symbol"].map(rvol)
            full.to_parquet(full_path)
        if day.day == 1 or day.weekday() == 0:
            log(f"{day}: universe {len(universe)}, first-5-min names {len(vol5)}, rvol-ready {len(rvol)}")
    log("done")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # leave a trace for the morning
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise
