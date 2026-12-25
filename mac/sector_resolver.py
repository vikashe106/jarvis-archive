"""
Sector-ETF resolver — keeps the scanner's sector-RS component REAL on an
arbitrary universe, not just the hand-curated SECTOR_FOR map.

For any ticker, returns the sector ETF to benchmark relative strength against:
  1. (caller checks the static SECTOR_FOR first — most precise)
  2. disk cache  ~/.sector_cache.json
  3. yfinance GICS sector  ->  sector-ETF map
Resolved values are cached so it's a one-time .info call per new ticker.

Never fabricates: if the sector can't be determined, returns None and the
scanner scores that name sector-neutral AND says so (no silent 7/8 scoring).
This module does NOT import swing_scanner (avoids an import cycle); the static
SECTOR_FOR map stays the caller's first lookup.
"""

from __future__ import annotations

import json
from pathlib import Path

CACHE_FILE = Path.home() / ".sector_cache.json"

# yfinance .info["sector"] strings -> the sector ETF used for relative strength.
GICS_TO_ETF = {
    "Technology": "XLK",
    "Communication Services": "XLC",
    "Financial Services": "XLF", "Financials": "XLF",
    "Healthcare": "XLV", "Health Care": "XLV",
    "Consumer Cyclical": "XLY", "Consumer Discretionary": "XLY",
    "Consumer Defensive": "XLP", "Consumer Staples": "XLP",
    "Industrials": "XLI",
    "Energy": "XLE",
    "Basic Materials": "XLB", "Materials": "XLB",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
}


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_FILE.read_text())
    except Exception:
        return {}


def _save_cache(cache: dict) -> None:
    try:
        CACHE_FILE.write_text(json.dumps(cache))
    except Exception:
        pass


def _yf_sector(ticker: str) -> str | None:
    import yfinance as yf
    try:
        return yf.Ticker(ticker).info.get("sector")
    except Exception:
        return None


def resolve(ticker: str, info_fetcher=None, cache: dict | None = None,
            save: bool = True) -> str | None:
    """Resolve one ticker -> sector ETF (or None). `info_fetcher(ticker)->gics`
    is injectable for tests (no network)."""
    own_cache = cache is None
    cache = _load_cache() if own_cache else cache
    if ticker in cache:                       # cached (incl. cached None misses)
        return cache[ticker]
    gics = (info_fetcher or _yf_sector)(ticker)
    etf = GICS_TO_ETF.get(gics) if gics else None
    cache[ticker] = etf
    if save and own_cache:
        _save_cache(cache)
    return etf


def resolve_many(tickers, info_fetcher=None, cache: dict | None = None) -> dict:
    """Resolve a batch, loading/saving the disk cache once. Only uncached names
    trigger a fetch — so a watchlist already in SECTOR_FOR costs zero network.
    Pass `cache` (a dict) to use an injected cache instead of disk (tests)."""
    own_cache = cache is None
    cache = _load_cache() if own_cache else cache
    dirty = False
    out = {}
    for t in tickers:
        if t in cache:
            out[t] = cache[t]
        else:
            out[t] = resolve(t, info_fetcher=info_fetcher, cache=cache, save=False)
            dirty = True
    if dirty and own_cache:
        _save_cache(cache)
    return out


def seed_from_gics(gics_by_ticker: dict, cache: dict | None = None,
                   save: bool = True) -> int:
    """Pre-populate the cache from a {ticker: GICS-sector} map (e.g. the S&P 500
    CSV) so a large scan skips per-ticker .info calls. Returns names seeded."""
    own_cache = cache is None
    cache = _load_cache() if own_cache else cache
    n = 0
    for t, gics in gics_by_ticker.items():
        etf = GICS_TO_ETF.get(gics)
        if etf and cache.get(t) != etf:
            cache[t] = etf
            n += 1
    if save and own_cache:
        _save_cache(cache)
    return n


if __name__ == "__main__":
    import sys
    for t in (sys.argv[1:] or ["NVDA", "JPM", "XOM", "PG", "DUK"]):
        print(f"  {t:<6} -> {resolve(t)}")
