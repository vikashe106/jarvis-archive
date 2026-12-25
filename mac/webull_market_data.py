#!/usr/bin/env python3
"""
webull_market_data.py — unified market-data provider with HONEST status.

Every call returns a MarketDataResult envelope:
    symbol, source, provider, timestamp, freshness, status, data, caveats, rate_note

status ∈ {realtime, delayed, cached, unavailable, entitlement_blocked}

Design (matches the no-SDK reality):
  - Webull market-data endpoints are quote-gated (Advanced Quotes subscription).
    Claude fetches the MCP text and passes it in via `webull_text=`; this module
    parses it when present.
  - Where a free fallback exists (price/bars via yfinance), we use it and LABEL it.
  - Where no fallback exists (L2 depth, tick, footprint), we return
    status='entitlement_blocked' with the reason. NO fake numbers, ever.
"""
from __future__ import annotations
import datetime
from dataclasses import dataclass, field
from typing import Any

try:
    import webull_premium_check as wpc
    _GATED = wpc.GATED_MARKER.lower()
except Exception:
    _GATED = "market data requires quotes subscription"


@dataclass
class MarketDataResult:
    symbol: str
    kind: str                       # snapshot | quote | depth | tick | footprint | bars | instrument
    status: str                     # realtime|delayed|cached|unavailable|entitlement_blocked
    source: str = ""                # webull | yfinance | none
    provider: str = "jarvis"
    timestamp: str = field(default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds"))
    freshness: str = "unknown"      # e.g. "EOD", "~15min delayed", "live"
    data: Any = None
    caveats: list = field(default_factory=list)
    rate_note: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("realtime", "delayed", "cached")


def _is_gated(text: str | None) -> bool:
    return bool(text) and _GATED in text.lower()


def _blocked(symbol, kind, reason="OpenAPI Advanced Quotes subscription required") -> MarketDataResult:
    return MarketDataResult(symbol, kind, "entitlement_blocked", source="webull",
                            data=None, caveats=[reason])


# --------------------------------------------------------------------------- #
# Price / snapshot  (yfinance fallback available)
# --------------------------------------------------------------------------- #
def get_stock_snapshot(symbol: str, webull_text: str | None = None) -> MarketDataResult:
    if webull_text and not _is_gated(webull_text):
        from webull_adapter import snapshot_price
        px = snapshot_price(webull_text)
        if px:
            return MarketDataResult(symbol, "snapshot", "realtime", "webull",
                                    freshness="live", data={"price": px})
    # fallback
    px, fresh = _yf_last_price(symbol)
    if px is None:
        if webull_text and _is_gated(webull_text):
            return _blocked(symbol, "snapshot")
        return MarketDataResult(symbol, "snapshot", "unavailable", "none",
                                caveats=["no Webull entitlement and yfinance returned nothing"])
    return MarketDataResult(symbol, "snapshot", "delayed", "yfinance",
                            freshness=fresh, data={"price": px},
                            caveats=["Webull quote gated → yfinance price (EOD/~15min delayed)"])


def get_stock_quote(symbol: str, webull_text: str | None = None) -> MarketDataResult:
    """Top-of-book bid/ask. Webull-gated; yfinance fast_info sometimes has bid/ask."""
    if webull_text and not _is_gated(webull_text):
        return MarketDataResult(symbol, "quote", "realtime", "webull", freshness="live",
                                data={"raw": webull_text})
    bid, ask = _yf_bid_ask(symbol)
    if bid and ask:
        return MarketDataResult(symbol, "quote", "delayed", "yfinance",
                                data={"bid": bid, "ask": ask, "spread_bps": (ask - bid) / ((ask + bid) / 2) * 1e4},
                                caveats=["yfinance bid/ask; not Webull NBBO"])
    return _blocked(symbol, "quote") if webull_text else MarketDataResult(
        symbol, "quote", "unavailable", "none", caveats=["no bid/ask available pre-open"])


# --------------------------------------------------------------------------- #
# Microstructure  (NO free fallback — gated or manual)
# --------------------------------------------------------------------------- #
def get_stock_quotes_depth(symbol: str, depth: int = 50, webull_text: str | None = None) -> MarketDataResult:
    if webull_text and not _is_gated(webull_text):
        return MarketDataResult(symbol, "depth", "realtime", "webull", freshness="live",
                                data={"raw": webull_text})
    return _blocked(symbol, "depth", "L2 depth requires OpenAPI Advanced Quotes; "
                                     "else use level2_microstructure.manual_l2()")


def get_level2_order_book(symbol: str, depth: int = 50, webull_text: str | None = None) -> MarketDataResult:
    return get_stock_quotes_depth(symbol, depth, webull_text)


def get_time_and_sales(symbol: str, limit: int = 50, webull_text: str | None = None) -> MarketDataResult:
    if webull_text and not _is_gated(webull_text):
        return MarketDataResult(symbol, "tick", "realtime", "webull", data={"raw": webull_text})
    return _blocked(symbol, "tick", "time&sales requires OpenAPI Advanced Quotes")


def get_stock_tick(symbol: str, webull_text: str | None = None) -> MarketDataResult:
    return get_time_and_sales(symbol, 30, webull_text)


def get_stock_footprint(symbol: str, webull_text: str | None = None) -> MarketDataResult:
    if webull_text and not _is_gated(webull_text):
        return MarketDataResult(symbol, "footprint", "realtime", "webull", data={"raw": webull_text})
    return _blocked(symbol, "footprint", "order-flow footprint requires OpenAPI Advanced Quotes")


# --------------------------------------------------------------------------- #
# Bars  (yfinance fallback available)
# --------------------------------------------------------------------------- #
def get_stock_bars_single(symbol: str, interval: str = "1d", lookback: int = 250,
                          webull_text: str | None = None) -> MarketDataResult:
    if webull_text and not _is_gated(webull_text):
        from webull_adapter import normalize_bars
        bars = normalize_bars(webull_text)
        if bars:
            return MarketDataResult(symbol, "bars", "realtime", "webull",
                                    freshness="live", data=bars)
    df = _yf_bars(symbol, interval, lookback)
    if df is None or df.empty:
        return _blocked(symbol, "bars") if webull_text and _is_gated(webull_text) else \
            MarketDataResult(symbol, "bars", "unavailable", "none")
    return MarketDataResult(symbol, "bars", "delayed", "yfinance",
                            freshness="EOD" if interval == "1d" else "~15min delayed",
                            data=df,
                            caveats=["Webull bars gated → yfinance OHLCV (label source in TA)"])


def get_stock_bars(symbols, interval: str = "1d", lookback: int = 250) -> dict:
    syms = symbols.split(",") if isinstance(symbols, str) else list(symbols)
    return {s.strip(): get_stock_bars_single(s.strip(), interval, lookback) for s in syms}


def get_premarket_afterhours_data(symbol: str, webull_text: str | None = None) -> MarketDataResult:
    if webull_text and not _is_gated(webull_text):
        return MarketDataResult(symbol, "snapshot", "realtime", "webull",
                                freshness="extended-hours", data={"raw": webull_text})
    return _blocked(symbol, "snapshot", "extended-hours quote requires Advanced Quotes")


def get_instrument(symbol: str, webull_text: str | None = None) -> MarketDataResult:
    # reference data is FREE on Webull (not quote-gated)
    if webull_text and not _is_gated(webull_text):
        return MarketDataResult(symbol, "instrument", "cached", "webull",
                                freshness="reference", data={"raw": webull_text})
    return MarketDataResult(symbol, "instrument", "unavailable", "none",
                            caveats=["pass Webull get_instruments text to populate"])


# --------------------------------------------------------------------------- #
# Freshness / status helpers
# --------------------------------------------------------------------------- #
def detect_realtime_or_delayed(symbol: str, webull_text: str | None = None) -> str:
    if webull_text and not _is_gated(webull_text):
        return "realtime"
    return "delayed"   # yfinance path


def get_data_freshness(symbol: str) -> MarketDataResult:
    px, fresh = _yf_last_price(symbol)
    status = "delayed" if px is not None else "unavailable"
    return MarketDataResult(symbol, "snapshot", status, "yfinance", freshness=fresh,
                            data={"price": px})


def get_rate_limit_status() -> dict:
    # Webull OpenAPI rate limits are not exposed programmatically here.
    return {"known": False, "note": "Webull per-endpoint limits not surfaced via MCP; "
                                     "batch scans chunk yfinance at 120 to be safe."}


# --------------------------------------------------------------------------- #
# yfinance fallbacks (the only free price source)
# --------------------------------------------------------------------------- #
def _yf_last_price(symbol: str):
    try:
        import yfinance as yf
        fi = yf.Ticker(symbol).fast_info
        px = getattr(fi, "last_price", None) or fi.get("lastPrice")
        return (float(px), "~15min delayed / EOD") if px else (None, "unknown")
    except Exception:
        return None, "unknown"


def _yf_bid_ask(symbol: str):
    try:
        import yfinance as yf
        fi = yf.Ticker(symbol).fast_info
        bid = getattr(fi, "bid", None) or fi.get("bid")
        ask = getattr(fi, "ask", None) or fi.get("ask")
        return (float(bid) if bid else None, float(ask) if ask else None)
    except Exception:
        return None, None


def _yf_bars(symbol: str, interval: str, lookback: int):
    try:
        import yfinance as yf
        period = f"{max(lookback, 5)}d" if interval != "1d" else f"{max(lookback, 60)}d"
        df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
        return df if not df.empty else None
    except Exception:
        return None


if __name__ == "__main__":
    import sys
    sym = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    for r in (get_stock_snapshot(sym), get_stock_quote(sym),
              get_level2_order_book(sym), get_stock_footprint(sym),
              get_stock_bars_single(sym)):
        d = "df" if r.kind == "bars" and r.data is not None else r.data
        print(f"{r.kind:10} {r.status:18} src={r.source:8} fresh={r.freshness:18} "
              f"{('| '+'; '.join(r.caveats)) if r.caveats else ''}")
