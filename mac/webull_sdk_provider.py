#!/usr/bin/env python3
"""
webull_sdk_provider.py — READ-ONLY direct Webull access via the official OpenAPI SDK.

Verified 2026-06-14: the SDK authenticates by REUSING the existing MCP token
(no extra 2FA) as long as WEBULL_OPENAPI_TOKEN_DIR points at ~/.webull-mcp/conf.
Free endpoints (company profile, analyst rating, analyst target, instrument) return
live JSON directly from Python. Quote/snapshot/bars/L2 stay entitlement-gated until
OpenAPI Advanced Quotes is purchased — handled as 'entitlement_blocked', never faked.

SAFETY: this module is READ-ONLY. It NEVER imports or calls the SDK trade client.
Execution stays on the reviewed path behind the `CONFIRM WEBULL ORDERS` phrase.
Client init uses a short token-check timeout so it can never hang the session.
"""
from __future__ import annotations
import os, json, functools
from dataclasses import dataclass, field

TOKEN_DIR = os.path.expanduser("~/.webull-mcp/conf")
ENV_PATH = os.path.expanduser("~/.webull-mcp/.env")
os.environ.setdefault("WEBULL_OPENAPI_TOKEN_DIR", TOKEN_DIR)

# SECURITY: the Webull SDK logs full request headers (incl. the app key) on HTTP
# errors. Silence its loggers at module load so credentials never reach stdout/logs.
import logging as _logging
for _name in ("webull", "webull.core", "webull.core.client",
              "webull.core.http", "webull.core.http.initializer"):
    _lg = _logging.getLogger(_name)
    _lg.setLevel(_logging.CRITICAL)
    _lg.propagate = False
    _lg.addHandler(_logging.NullHandler())


@dataclass
class SdkResult:
    symbol: str
    kind: str
    ok: bool
    status: str                 # live | entitlement_blocked | unavailable
    data: dict | None = None
    source: str = "webull_sdk"
    caveats: list = field(default_factory=list)


def _env():
    e = {}
    try:
        for line in open(ENV_PATH):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1); e[k] = v
    except FileNotFoundError:
        pass
    return e


@functools.lru_cache(maxsize=1)
def _data_client():
    """Lazily build a read-only DataClient. Returns (client, reason). Never hangs:
    short token-check window; reuses the MCP-verified token."""
    try:
        import logging; logging.disable(logging.WARNING)
        e = _env()
        if not (e.get("WEBULL_APP_KEY") and e.get("WEBULL_APP_SECRET")):
            return None, "missing app key/secret in ~/.webull-mcp/.env"
        from webull.core.client import ApiClient
        from webull.data.data_client import DataClient
        api = ApiClient(e["WEBULL_APP_KEY"], e["WEBULL_APP_SECRET"],
                        e.get("WEBULL_REGION_ID", "us"),
                        token_check_duration_seconds=2, token_check_interval_seconds=1,
                        auto_retry=False)
        return DataClient(api), None
    except Exception as ex:
        return None, f"{type(ex).__name__}: {ex}"


def _json(resp):
    txt = getattr(resp, "text", None) or (resp if isinstance(resp, str) else None)
    try:
        return json.loads(txt) if txt else (resp if isinstance(resp, dict) else None)
    except Exception:
        return None


def _call(symbol, kind, fn, *, gated=False):
    dc, reason = _data_client()
    if dc is None:
        return SdkResult(symbol, kind, False, "unavailable", caveats=[f"SDK client unavailable: {reason}"])
    try:
        d = _json(fn(dc))
        return SdkResult(symbol, kind, True, "live", data=d)
    except Exception as ex:
        msg = f"{type(ex).__name__}: {str(ex)[:120]}"
        status = "entitlement_blocked" if gated else "unavailable"
        cav = ["quote/market-data requires OpenAPI Advanced Quotes"] if gated else [msg]
        return SdkResult(symbol, kind, False, status, caveats=cav)


# --------------------------------------------------------------------------- #
# Read-only endpoints
# --------------------------------------------------------------------------- #
def company_profile(symbol: str) -> SdkResult:
    return _call(symbol, "profile", lambda dc: dc.instrument.get_company_profile(symbol))


def analyst_rating(symbol: str) -> SdkResult:
    r = _call(symbol, "rating", lambda dc: dc.instrument.get_analyst_rating(symbol))
    if r.ok and r.data:
        r.data = parse_rating_json(r.data)
    return r


def analyst_target(symbol: str) -> SdkResult:
    r = _call(symbol, "target", lambda dc: dc.instrument.get_analyst_target_price(symbol))
    if r.ok and r.data:
        r.data = {k: _f(r.data.get(k)) for k in ("mean", "median", "high", "low")}
    return r


def instrument(symbol: str) -> SdkResult:
    return _call(symbol, "instrument", lambda dc: dc.instrument.get_instrument(symbol, "US_STOCK"))


def snapshot(symbol: str) -> SdkResult:
    """Real-time snapshot. LIVE since Advanced Quotes activated 2026-06-14."""
    r = _call(symbol, "snapshot", lambda dc: dc.market_data.get_snapshot(symbol, "US_STOCK"))
    if r.ok and isinstance(r.data, list) and r.data:
        d = r.data[0]
        r.data = {k: _f(d.get(k)) for k in ("price", "open", "high", "low", "close", "volume", "change")}
    return r


def quotes(symbol: str) -> SdkResult:
    """Real-time L2 bid/ask depth. Spreads meaningful only during RTH."""
    return _call(symbol, "quotes", lambda dc: dc.market_data.get_quotes(symbol, "US_STOCK"))


def tick(symbol: str, count: int = 30) -> SdkResult:
    """Time & sales (tape)."""
    return _call(symbol, "tick", lambda dc: dc.market_data.get_tick(symbol, "US_STOCK"))


def bars(symbol: str, timespan: str = "D", count: int = 250) -> SdkResult:
    """OHLCV bars. timespan: S5/M1/M5/M15/M30/M60/D/W/M/Y. LIVE (historical bars are
    free; intraday minute bars supported)."""
    r = _call(symbol, "bars",
              lambda dc: dc.market_data.get_history_bar(symbol, "US_STOCK", timespan, str(count)))
    if r.ok:
        rows = r.data.get("result") if isinstance(r.data, dict) else r.data
        r.data = [{k: _f(b.get(k)) for k in ("open", "high", "low", "close", "volume")}
                  | {"time": b.get("time")} for b in (rows or [])]
    return r


def bars_df(symbol: str, timespan: str = "D", count: int = 250):
    """Webull OHLCV → pandas DataFrame (Open/High/Low/Close/Volume, datetime index)
    ready for webull_technical_indicators.technical_snapshot(df, source='webull')."""
    import pandas as pd
    r = bars(symbol, timespan, count)
    if not r.ok or not r.data:
        return None
    df = pd.DataFrame(r.data)
    if df.empty:
        return None
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).set_index("time").sort_index()
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low",
                            "close": "Close", "volume": "Volume"})
    return df[["Open", "High", "Low", "Close", "Volume"]]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_rating_json(d: dict) -> dict:
    """SDK analyst-rating JSON → counts + consensus 0-100."""
    g = lambda k: _f(d.get(k))
    out = {"total": g("number"), "strong_buy": g("strong_buy"), "buy": g("buy"),
           "hold": g("hold"), "sell": g("sell"), "under_perform": g("under_perform"),
           "effective": d.get("effective_start_date")}
    tot = out["total"] or 0
    if tot:
        sb, b, h, up, se = (out[k] or 0 for k in ("strong_buy", "buy", "hold", "under_perform", "sell"))
        out["consensus_score"] = round((sb * 1 + b * .75 + h * .5 + up * .25) / tot * 100, 1)
    else:
        out["consensus_score"] = None
    return out


def research_bundle(symbol: str, last_price: float | None = None) -> dict:
    """Combine Webull-SDK profile + rating + target (read-only) into one bundle,
    with upside-to-target math. Degrades gracefully per-field."""
    prof, rate, targ = company_profile(symbol), analyst_rating(symbol), analyst_target(symbol)
    bundle = {"symbol": symbol, "source": "webull_sdk", "sources": [], "caveats": []}
    if prof.ok:
        bundle["profile"] = prof.data; bundle["sources"].append("profile")
    if rate.ok:
        bundle["rating"] = rate.data; bundle["sources"].append("rating")
    if targ.ok:
        bundle["target"] = targ.data; bundle["sources"].append("target")
    px = last_price
    if px is None:
        try:
            import yfinance as yf
            px = float(yf.Ticker(symbol).fast_info.last_price)
        except Exception:
            px = None
    if px and targ.ok and targ.data.get("mean"):
        bundle["upside_to_mean_pct"] = round((targ.data["mean"] - px) / px * 100, 1)
        if targ.data.get("median"):
            bundle["upside_to_median_pct"] = round((targ.data["median"] - px) / px * 100, 1)
    # live news (Webull has no news API → news_feed: Finnhub/AV, source-labeled)
    try:
        import news_feed
        nr = news_feed.get_news(symbol, limit=6)
        if nr.status == "ok":
            bundle["news"] = {"provider": nr.provider, "newest_age_min": nr.newest_age_min,
                              "headlines": [{"title": i.title, "age_min": i.age_min,
                                             "sentiment": i.sentiment_label} for i in nr.items[:5]]}
            bundle["sources"].append(f"news:{nr.provider}")
    except Exception:
        pass
    for r in (prof, rate, targ):
        bundle["caveats"] += [c for c in r.caveats if c not in bundle["caveats"]]
    return bundle


if __name__ == "__main__":
    import sys
    sym = sys.argv[1] if len(sys.argv) > 1 else "CRWD"
    b = research_bundle(sym)
    print(json.dumps(b, indent=2, default=str)[:900])
