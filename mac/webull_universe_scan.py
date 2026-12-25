#!/usr/bin/env python3
"""
webull_universe_scan.py — broad universe from Webull's native movers (read-only).

The OpenAPI 'screener' = get_most_active + get_gainers_losers (the app's 49 saved
screeners are app-only). We combine: most-active-by-volume, most-active-by-relvol,
top gainers, top losers → dedup → anti-pump liquidity filter → rank. This surfaces
unusual-volume / momentum names well beyond the S&P 500, with real Webull data.
"""
from __future__ import annotations
import os, json, warnings, logging as _logging
warnings.filterwarnings("ignore")
os.environ.setdefault("WEBULL_OPENAPI_TOKEN_DIR", os.path.expanduser("~/.webull-mcp/conf"))

# SECURITY: silence the Webull SDK loggers (they dump request headers incl. app key
# / access token on HTTP errors).
for _name in ("webull", "webull.core", "webull.core.client", "webull.core.http"):
    _lg = _logging.getLogger(_name); _lg.setLevel(_logging.CRITICAL)
    _lg.propagate = False; _lg.addHandler(_logging.NullHandler())

from webull_research_info import filter_movers


def _client():
    try:
        import logging; logging.disable(logging.ERROR)
        e = dict(l.strip().split("=", 1) for l in open(os.path.expanduser("~/.webull-mcp/.env"))
                 if "=" in l and not l.strip().startswith("#"))
        from webull.core.client import ApiClient
        from webull.data.data_client import DataClient
        api = ApiClient(e["WEBULL_APP_KEY"], e["WEBULL_APP_SECRET"], e.get("WEBULL_REGION_ID", "us"),
                        token_check_duration_seconds=2, token_check_interval_seconds=1)
        return DataClient(api)
    except Exception:
        return None


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _parse(resp) -> list[dict]:
    try:
        d = json.loads(resp.text)
    except Exception:
        return []
    rows = d.get("data") if isinstance(d, dict) else (d if isinstance(d, list) else [])
    out = []
    for r in rows or []:
        out.append({
            "symbol": r.get("symbol"), "name": r.get("name"),
            "price": _f(r.get("price")), "volume": _f(r.get("volume")),
            "change_ratio": _f(r.get("change_ratio")),
            "relvol_10d": _f(r.get("relative_volume_10d")),
            "amplitude": _f(r.get("amplitude")),
            "market_value": _f(r.get("market_value")),
            "exchange": r.get("exchange_code"), "source": "webull",
        })
    return out


def fetch_universe(page_size: int = 50) -> tuple[list[dict], str]:
    dc = _client()
    if dc is None:
        return [], "SDK unavailable"
    seen, rows = {}, []
    feeds = [
        ("most_active_vol", lambda: dc.screener.get_most_active("US_STOCK", rank_type="VOLUME", page_size=page_size)),
        ("most_active_relvol", lambda: dc.screener.get_most_active("US_STOCK", rank_type="RVOL_RATIO_10D", page_size=page_size)),
        ("gainers", lambda: dc.screener.get_gainers_losers("DAY_1", "US_STOCK", "CHANGE_RATIO", direction="DESC", page_size=page_size)),
    ]
    for tag, fn in feeds:
        try:
            for r in _parse(fn()):
                if r["symbol"] and r["symbol"] not in seen:
                    r["feed"] = tag; seen[r["symbol"]] = r; rows.append(r)
        except Exception:
            continue
    return rows, f"{len(rows)} unique names from {len(feeds)} Webull feeds"


def rank(rows: list[dict]) -> list[dict]:
    """Composite momentum+liquidity rank for swing candidates."""
    def score(r):
        dvol = (r.get("price") or 0) * (r.get("volume") or 0)
        return ((r.get("relvol_10d") or 0) * 2
                + abs(r.get("change_ratio") or 0) * 10
                + min(dvol / 1e9, 3))
    return sorted(rows, key=score, reverse=True)


def scan(min_price=5.0, min_dollar_vol=10_000_000, max_amplitude=0.40, top=20):
    rows, coverage = fetch_universe()
    kept, rejected = filter_movers(rows, min_price, min_dollar_vol, max_amplitude)
    ranked = rank(kept)
    return {"coverage": coverage, "kept": ranked[:top],
            "n_kept": len(kept), "n_rejected": len(rejected),
            "rejected_sample": rejected[:5]}


def format_scan(res: dict) -> str:
    L = [f"  WEBULL UNIVERSE — {res['coverage']}  "
         f"({res['n_kept']} pass liquidity, {res['n_rejected']} rejected)",
         f"  {'Sym':<7}{'Price':>9}{'Chg%':>8}{'RelVol':>8}{'$Vol(M)':>10}  Name"]
    for r in res["kept"]:
        dvol = (r.get("price") or 0) * (r.get("volume") or 0) / 1e6
        L.append(f"  {r['symbol']:<7}{r.get('price') or 0:>9.2f}"
                 f"{(r.get('change_ratio') or 0)*100:>7.1f}%{r.get('relvol_10d') or 0:>8.1f}"
                 f"{dvol:>10.0f}  {(r.get('name') or '')[:34]}")
    return "\n".join(L)


if __name__ == "__main__":
    print(format_scan(scan()))
