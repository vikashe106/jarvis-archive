"""
Unified historical price source with a PLUGGABLE backend chain + on-disk cache.

Why this exists: the survivorship-free insider study (insider_edge_study2.py)
discovers buy events from EDGAR for ALL issuers, INCLUDING companies that later
delisted. To price those dead names we need a source that still serves them.
yfinance generally does NOT (it drops delisted tickers), which is exactly the
survivorship hole. This module isolates "get me OHLCV for a ticker" behind one
function so the dead-name price source can be swapped in WITHOUT touching the
study.

Backend status (2026-06-14):
  - yfinance .... WORKS for listed names; returns empty for most delisted ones.
  - stooq ....... PRESENT but DISABLED by default: stooq.com added a JavaScript
                  proof-of-work + browser-fingerprint bot-wall, so the free CSV
                  endpoint no longer serves simple HTTP clients (the PoW solves
                  but the data request still returns "Access denied"). The pure
                  CSV PARSER is kept + tested so the backend revives instantly if
                  access is restored or proxied. Enable with STOOQ_ENABLE=1.
  - tiingo ...... PRESENT, gated on TIINGO_API_KEY (free tier ~500/day). Tiingo's
                  EOD endpoint retains MANY delisted US tickers — the cheapest
                  real fix for the survivorship gap. Set the env var to enable.

HONESTY: a ticker that NO enabled backend can serve is returned as None and the
caller records it as `unpriceable` — it is NEVER silently dropped, because the
COUNT of unpriceable insider-buy names IS the survivorship-bias measurement.
"""

from __future__ import annotations

import csv
import io
import json
import os
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

CACHE = Path.home() / ".price_cache"
HIT_TTL = 3 * 86400        # re-fetch a known-good series at most every 3 days
MISS_TTL = 7 * 86400       # don't re-hammer a dead ticker more than weekly
_COLS = ["Open", "High", "Low", "Close", "Volume"]


# --------------------------------------------------------------------------- #
# pure helpers (network-free, unit-tested)
# --------------------------------------------------------------------------- #
def _normalize(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Coerce any backend frame to a DatetimeIndex with the canonical OHLCV
    columns, dropna on Close, sorted ascending. Returns None if unusable."""
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    # flatten a yfinance MultiIndex (('Close','AAPL')) down to the field name
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    have = [c for c in _COLS if c in df.columns]
    if "Close" not in have:
        return None
    df = df[have]
    if "Volume" not in df.columns:
        df["Volume"] = float("nan")
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Close"])
    return df if len(df) else None


def _parse_stooq_csv(text: str) -> pd.DataFrame | None:
    """Parse stooq's daily CSV (Date,Open,High,Low,Close,Volume). Pure. Returns
    None for the bot-wall HTML / 'No data' / 'Access denied' bodies."""
    t = text.strip()
    if not t or t[:1] == "<" or t[:6].lower() == "access" or "No data" in t[:40]:
        return None
    rows = list(csv.DictReader(io.StringIO(t)))
    if not rows or "Date" not in rows[0] or "Close" not in rows[0]:
        return None
    recs = {}
    for r in rows:
        try:
            recs[pd.Timestamp(r["Date"])] = [
                float(r.get("Open") or "nan"), float(r.get("High") or "nan"),
                float(r.get("Low") or "nan"), float(r["Close"]),
                float(r.get("Volume") or "nan")]
        except (ValueError, KeyError):
            continue
    if not recs:
        return None
    return _normalize(pd.DataFrame.from_dict(recs, orient="index", columns=_COLS))


# --------------------------------------------------------------------------- #
# backends: (name, fetch(ticker, start, end) -> DataFrame | None)
# --------------------------------------------------------------------------- #
def _yfinance_backend(ticker: str, start, end) -> pd.DataFrame | None:
    try:
        import yfinance as yf
        raw = yf.download(ticker, start=start, end=end, auto_adjust=True,
                          progress=False, threads=False)
        return _normalize(raw)
    except Exception:
        return None


def _stooq_backend(ticker: str, start, end) -> pd.DataFrame | None:
    if os.environ.get("STOOQ_ENABLE") != "1":      # bot-walled by default; opt-in
        return None
    try:
        url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        text = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "replace")
        df = _parse_stooq_csv(text)
        if df is None:
            return None
        return df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    except Exception:
        return None


def _tiingo_backend(ticker: str, start, end) -> pd.DataFrame | None:
    key = os.environ.get("TIINGO_API_KEY")
    if not key:
        return None
    try:
        url = (f"https://api.tiingo.com/tiingo/daily/{ticker}/prices"
               f"?startDate={pd.Timestamp(start):%Y-%m-%d}"
               f"&endDate={pd.Timestamp(end):%Y-%m-%d}&token={key}")
        req = urllib.request.Request(url, headers={"Content-Type": "application/json"})
        data = json.loads(urllib.request.urlopen(req, timeout=20).read())
        if not data:
            return None
        recs = {pd.Timestamp(d["date"][:10]):
                [d.get("adjOpen"), d.get("adjHigh"), d.get("adjLow"),
                 d.get("adjClose"), d.get("adjVolume")] for d in data}
        return _normalize(pd.DataFrame.from_dict(recs, orient="index", columns=_COLS))
    except Exception:
        return None


# order matters: cheapest/most-complete for LISTED names first, delisted-capable
# sources (tiingo/stooq) as fallback for the dead tickers yfinance won't serve.
def _jarvis_backend(ticker: str, start, end) -> pd.DataFrame | None:
    """The JARVIS bar store, on the machine that has one (see jarvis_bridge).
    None everywhere else, so the chain falls through to yfinance unchanged."""
    try:
        import jarvis_bridge
        return jarvis_bridge.history(ticker, start, end)
    except Exception:
        return None


BACKENDS = [("jarvis", _jarvis_backend),
            ("yfinance", _yfinance_backend),
            ("tiingo", _tiingo_backend),
            ("stooq", _stooq_backend)]


# --------------------------------------------------------------------------- #
# cached public API
# --------------------------------------------------------------------------- #
def _cache_path(ticker: str) -> Path:
    safe = ticker.upper().replace("/", "_").replace(".", "_")
    return CACHE / f"{safe}.json"


def _read_cache(ticker: str):
    cf = _cache_path(ticker)
    if not cf.exists():
        return None
    try:
        blob = json.loads(cf.read_text())
    except Exception:
        return None
    age = time.time() - blob.get("fetched", 0)
    if blob.get("ok"):
        if age > HIT_TTL:
            return None
        try:
            rows = [r for r in blob.get("data", []) if len(r) == len(_COLS) + 1]
            df = pd.DataFrame(rows, columns=["Date"] + _COLS)
            df = df.set_index(pd.to_datetime(df["Date"])).drop(columns=["Date"])
            norm = _normalize(df)         # don't use `or`: a DataFrame raises on bool
        except Exception:                 # corrupt/half-written cache entry
            return None                   # treat as a miss → re-fetch, don't crash
        return norm if norm is not None else None
    return "miss" if age <= MISS_TTL else None   # remember dead tickers (TTL)


def _write_cache(ticker: str, df: pd.DataFrame | None, backend: str):
    CACHE.mkdir(exist_ok=True)
    if df is None:
        blob = {"ok": False, "fetched": time.time(), "backend": None}
    else:
        recs = [[i.strftime("%Y-%m-%d")] + [None if pd.isna(v) else float(v)
                for v in row] for i, row in zip(df.index, df[_COLS].values)]
        blob = {"ok": True, "fetched": time.time(), "backend": backend, "data": recs}
    try:
        _cache_path(ticker).write_text(json.dumps(blob))
    except Exception:
        pass


def get_history(ticker: str, years: int = 10, allow_cache: bool = True
                ) -> pd.DataFrame | None:
    """OHLCV for `ticker` over the last `years`, trying each enabled backend in
    order. None means NO backend could serve it (record as unpriceable). Cached
    on disk with separate hit/miss TTLs so dead tickers aren't re-hammered."""
    if allow_cache:
        cached = _read_cache(ticker)
        if isinstance(cached, pd.DataFrame):
            return cached
        if cached == "miss":
            return None
    end = datetime.today()
    start = end - timedelta(days=int(years * 365.25) + 5)
    for name, fn in BACKENDS:
        df = fn(ticker, start, end)
        if df is not None and len(df) > 5:
            _write_cache(ticker, df, name)
            return df
    _write_cache(ticker, None, "none")
    return None


def is_available(ticker: str, min_rows: int = 30) -> bool:
    df = get_history(ticker)
    return df is not None and len(df) >= min_rows


# --------------------------------------------------------------------------- #
# Real-time current price — Webull-first (paid, real-time), yfinance fallback.
#
# This is the general "what is X trading at RIGHT NOW" function. It exists so the
# interactive tools (evaluate_stock, valuation, portfolio marks) can quote a
# LIVE price instead of yfinance's ~15-min-delayed number — while degrading
# gracefully and HONESTLY: if the Webull token is lapsed/unavailable, it falls
# back to the delayed source and SAYS SO via the freshness label. It never
# raises, and it is NOT used for bulk/historical paths (the universe batch and
# indicator downloads stay on the fast batched yfinance path — real-time
# per-symbol calls there would be slow and pointless).
# --------------------------------------------------------------------------- #
from dataclasses import dataclass as _dataclass

_RT_CACHE: dict[str, tuple[float, "RealtimePrice"]] = {}
RT_CACHE_TTL_S = 20.0          # avoid hammering Webull if the same name is asked repeatedly


@_dataclass
class RealtimePrice:
    ticker: str
    price: float | None
    freshness: str             # "real-time (webull)" | "delayed ~15min (yfinance)" | "unavailable"
    source: str
    as_of: str


def _webull_snapshot_price(ticker: str) -> float | None:
    """Live price via the paid Webull feed (SDK reuses the MCP token). None if
    the token is lapsed, the feed errors, or it's otherwise unavailable — the
    caller then falls back. Never raises."""
    try:
        import webull_sdk_provider as wb
        r = wb.snapshot(ticker)
        if getattr(r, "ok", False) and isinstance(r.data, dict):
            p = r.data.get("price")
            return float(p) if p not in (None, 0) else None
    except Exception:
        pass
    return None


def _yfinance_last(ticker: str) -> float | None:
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info
        p = info.get("currentPrice") or info.get("regularMarketPrice")
        return float(p) if p else None
    except Exception:
        return None


def current_price(ticker: str, allow_webull: bool = True,
                  allow_cache: bool = True) -> RealtimePrice:
    """Best available CURRENT price for `ticker`. Tries the paid real-time
    Webull feed first, then falls back to (delayed) yfinance, and labels which
    one answered so nothing presents a delayed print as live. Short-cached to
    stay polite. Always returns a RealtimePrice (price=None if truly nothing)."""
    from datetime import datetime as _dt
    tk = ticker.upper().strip()
    now = _dt.now()
    if allow_cache:
        hit = _RT_CACHE.get(tk)
        if hit and (now.timestamp() - hit[0]) < RT_CACHE_TTL_S:
            return hit[1]
    try:
        price = _webull_snapshot_price(tk) if allow_webull else None
    except Exception:
        price = None          # a real-time-price failure must NEVER break a caller
    if price is not None:
        rp = RealtimePrice(tk, price, "real-time (webull)", "webull",
                           now.strftime("%Y-%m-%d %H:%M:%S"))
    else:
        try:
            y = _yfinance_last(tk)
        except Exception:
            y = None
        rp = (RealtimePrice(tk, y, "delayed ~15min (yfinance)", "yfinance",
                            now.strftime("%Y-%m-%d %H:%M:%S")) if y is not None
              else RealtimePrice(tk, None, "unavailable", "none",
                                 now.strftime("%Y-%m-%d %H:%M:%S")))
    _RT_CACHE[tk] = (now.timestamp(), rp)
    return rp


def main() -> int:
    import sys
    tk = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    df = get_history(tk)
    if df is None:
        print(f"{tk}: UNPRICEABLE by all enabled backends "
              f"(enabled: {[n for n, _ in BACKENDS]}).")
        return 0
    print(f"{tk}: {len(df)} bars  {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}  "
          f"last close {df['Close'].iloc[-1]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
