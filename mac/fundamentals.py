"""
Fundamental / valuation context layer (ETF-focused).

Real data only, via Alpha Vantage ETF_PROFILE (direct REST). For each ETF this
returns the genuinely-available fund-level facts:
    - net expense ratio
    - dividend (SEC) yield
    - portfolio turnover
    - inception date  (-> usable history length)
    - leveraged flag  (we never want leveraged funds)
    - sector weights  (top tilt)
    - top holdings    (concentration)

Honesty rules baked in:
  * Alpha Vantage free tier is ~25 calls/day, so every response is cached to
    disk (default 7-day TTL — fund facts move slowly). A cache hit costs no
    quota.
  * ETFs do not expose a clean fund-level P/E via this provider. Rather than
    fabricate one, valuation fields are returned as None with status
    'unavailable_for_etf'. A holdings-weighted P/E is left as a documented
    future step (would cost 1 call per underlying name — quota-prohibitive).
  * FMP endpoints return 402/403 on the current key tier — treated as
    unavailable, never silently substituted.

Nothing here changes portfolio weights. It is context + a confidence signal.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime, date
from pathlib import Path

CACHE_DIR = Path.home() / ".fundamentals_cache"
CACHE_TTL_DAYS = 7
AV_BASE = "https://www.alphavantage.co/query"


@dataclass
class ETFFundamentals:
    symbol: str
    status: str                      # 'ok' | 'unavailable' | 'rate_limited' | 'error'
    expense_ratio: float | None = None
    dividend_yield: float | None = None
    turnover: float | None = None
    inception: str | None = None
    years_history: float | None = None
    leveraged: bool | None = None
    top_sector: str | None = None
    top_sector_weight: float | None = None
    top_holding: str | None = None
    top_holding_weight: float | None = None
    n_holdings: int | None = None
    # valuation deliberately not fabricated for ETFs:
    pe_ratio: float | None = None
    pe_status: str = "unavailable_for_etf"
    note: str = ""


def _cache_path(symbol: str) -> Path:
    return CACHE_DIR / f"etf_profile_{symbol.upper()}.json"


def _read_cache(symbol: str) -> dict | None:
    p = _cache_path(symbol)
    if not p.exists():
        return None
    age_days = (time.time() - p.stat().st_mtime) / 86400
    if age_days > CACHE_TTL_DAYS:
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _write_cache(symbol: str, raw: dict) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    _cache_path(symbol).write_text(json.dumps(raw))


def _fetch_raw(symbol: str, api_key: str, timeout: int = 15) -> dict:
    url = f"{AV_BASE}?function=ETF_PROFILE&symbol={symbol}&apikey={api_key}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def _years_since(inception: str | None) -> float | None:
    if not inception:
        return None
    try:
        d = datetime.strptime(inception, "%Y-%m-%d").date()
        return round((date.today() - d).days / 365.25, 1)
    except Exception:
        return None


def _parse(symbol: str, raw: dict) -> ETFFundamentals:
    # Alpha Vantage signals throttling with a 'Note'/'Information' message.
    if "Note" in raw or "Information" in raw:
        return ETFFundamentals(symbol, "rate_limited",
                               note="Alpha Vantage daily limit hit; try later.")
    if not raw or "net_expense_ratio" not in raw:
        return ETFFundamentals(symbol, "unavailable",
                               note="No ETF profile returned (not an ETF, or "
                                    "symbol unknown to provider).")

    def fnum(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    sectors = raw.get("sectors") or []
    holdings = raw.get("holdings") or []
    top_sec = max(sectors, key=lambda s: fnum(s.get("weight")) or 0, default=None)
    top_hold = holdings[0] if holdings else None
    inception = raw.get("inception_date") or None

    return ETFFundamentals(
        symbol=symbol,
        status="ok",
        expense_ratio=fnum(raw.get("net_expense_ratio")),
        dividend_yield=fnum(raw.get("dividend_yield")),
        turnover=fnum(raw.get("portfolio_turnover")),
        inception=inception,
        years_history=_years_since(inception),
        leveraged=(str(raw.get("leveraged", "NO")).upper() == "YES"),
        top_sector=(top_sec.get("sector").title() if top_sec else None),
        top_sector_weight=(fnum(top_sec.get("weight")) if top_sec else None),
        top_holding=(top_hold.get("symbol") if top_hold else None),
        top_holding_weight=(fnum(top_hold.get("weight")) if top_hold else None),
        n_holdings=len(holdings) if holdings else None,
    )


def get_etf_fundamentals(symbols: list[str],
                         use_cache: bool = True) -> dict[str, ETFFundamentals]:
    """Fetch (cache-first) ETF fundamentals for each symbol. Never raises on a
    single-symbol failure — that symbol just comes back with a status."""
    api_key = os.environ.get("ALPHAVANTAGE_API_KEY")
    out: dict[str, ETFFundamentals] = {}
    for sym in symbols:
        sym = sym.upper()
        raw = _read_cache(sym) if use_cache else None
        if raw is None:
            if not api_key:
                out[sym] = ETFFundamentals(sym, "unavailable",
                                           note="ALPHAVANTAGE_API_KEY not set.")
                continue
            try:
                raw = _fetch_raw(sym, api_key)
                if "Note" not in raw and "Information" not in raw and raw:
                    _write_cache(sym, raw)
            except Exception as e:
                out[sym] = ETFFundamentals(sym, "error", note=str(e))
                continue
        out[sym] = _parse(sym, raw)
    return out


def format_panel(funds: dict[str, ETFFundamentals]) -> str:
    """Compact text panel for market_context.py / CLI."""
    lines = ["  Ticker   ExpRatio   DivYld  Yrs  TopSector(wt)        TopHold(wt)"]
    lines.append("  " + "-" * 70)
    for sym, f in funds.items():
        if f.status != "ok":
            lines.append(f"  {sym:<7}  [{f.status}] {f.note}")
            continue
        er = f"{f.expense_ratio:.2%}" if f.expense_ratio is not None else "  n/a"
        dy = f"{f.dividend_yield:.2%}" if f.dividend_yield is not None else "  n/a"
        yh = f"{f.years_history:.0f}" if f.years_history is not None else "n/a"
        sec = (f"{f.top_sector}({f.top_sector_weight:.0%})"
               if f.top_sector else "n/a")
        hold = (f"{f.top_holding}({f.top_holding_weight:.0%})"
                if f.top_holding else "n/a")
        flag = " LEVERAGED!" if f.leveraged else ""
        lines.append(f"  {sym:<7} {er:>8} {dy:>8} {yh:>4}  {sec:<20} {hold}{flag}")
    lines.append("  Valuation (P/E): unavailable for ETFs via current provider "
                 "(not fabricated).")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    syms = sys.argv[1:] or ["QQQ", "VTV", "VBR", "XLE", "SGOV"]
    print(format_panel(get_etf_fundamentals(syms)))
