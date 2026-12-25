"""
Universe loaders — ticker lists to scan.

load_sp500() fetches current S&P 500 constituents (best-effort, cached to disk).
If the network/parse fails it returns [] and the caller falls back to the
curated DEFAULT_WATCHLIST — never a stale hardcoded guess passed off as live.
"""

from __future__ import annotations

import csv
import io
import json
import urllib.request
from datetime import date
from pathlib import Path

SP500_CACHE = Path.home() / ".sp500_universe.json"
# Primary: a parser-free CSV (no lxml needed). Secondary: Wikipedia via read_html.
CSV_URL = ("https://raw.githubusercontent.com/datasets/"
           "s-and-p-500-companies/main/data/constituents.csv")
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def _read_cache(max_age_days: int = 7) -> list[str] | None:
    try:
        d = json.loads(SP500_CACHE.read_text())
        age = (date.today() - date.fromisoformat(d["date"])).days
        if age <= max_age_days and d.get("tickers"):
            return d["tickers"]
    except Exception:
        pass
    return None


def _clean(syms) -> list[str]:
    out = [str(s).replace(".", "-").strip().upper() for s in syms]
    return [s for s in out if s and s.isascii() and " " not in s]


def _fetch_rows() -> list[dict]:
    with urllib.request.urlopen(CSV_URL, timeout=20) as r:
        return list(csv.DictReader(io.StringIO(r.read().decode())))


def _from_csv() -> list[str]:
    return _clean(row.get("Symbol", "") for row in _fetch_rows())


def sp500_sectors() -> dict:
    """{ticker: GICS sector} from the CSV — lets sector_resolver.seed_from_gics
    populate sector ETFs WITHOUT ~500 slow yfinance .info calls. {} on failure."""
    try:
        out = {}
        for row in _fetch_rows():
            sym = str(row.get("Symbol", "")).replace(".", "-").strip().upper()
            sec = row.get("GICS Sector")
            if sym and sec:
                out[sym] = sec
        return out if len(out) >= 400 else {}
    except Exception:
        return {}


def _from_wiki() -> list[str]:
    import pandas as pd
    tables = pd.read_html(WIKI_URL)
    return _clean(tables[0]["Symbol"].tolist())


def load_sp500(use_cache: bool = True) -> list[str]:
    """Current S&P 500 tickers (yfinance-style, '.'->'-'). Tries a parser-free
    CSV, then Wikipedia; caches on success. Returns [] on total failure so the
    caller can fall back to DEFAULT_WATCHLIST (never a stale guess as 'live')."""
    if use_cache:
        cached = _read_cache()
        if cached:
            return cached
    for source in (_from_csv, _from_wiki):
        try:
            syms = source()
        except Exception:
            syms = []
        if len(syms) >= 400:
            SP500_CACHE.write_text(json.dumps(
                {"date": date.today().isoformat(), "tickers": syms}))
            return syms
    return []


# --- S&P 400 midcap + S&P 600 smallcap (Wikipedia read_html, same free pattern
#     as the sp500 fallback). Used only by the full-universe discovery scan. ---
WIKI_SP400 = "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"
WIKI_SP600 = "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"


_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def _fetch_html(url: str) -> str:
    """Wikipedia 403s the default urllib user-agent — send a browser-like UA."""
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read().decode("utf-8", "ignore")


def _wiki_constituents(url: str, min_expected: int) -> list[dict]:
    """Return [{ticker, name, sector}] from a Wikipedia constituents table.
    [] on failure (caller degrades; never a stale guess as live)."""
    try:
        import io as _io
        import pandas as pd
        tables = pd.read_html(_io.StringIO(_fetch_html(url)))
        for tbl in tables:
            cols = {str(c).lower(): c for c in tbl.columns}
            sym_col = next((cols[c] for c in cols if "symbol" in c or "ticker" in c), None)
            if sym_col is None:
                continue
            name_col = next((cols[c] for c in cols if "security" in c or "company" in c or "name" in c), None)
            sec_col = next((cols[c] for c in cols if "sector" in c), None)
            out = []
            for _, r in tbl.iterrows():
                sym = str(r[sym_col]).replace(".", "-").strip().upper()
                if not sym or " " in sym or not sym.isascii():
                    continue
                out.append({"ticker": sym,
                            "name": str(r[name_col]) if name_col else "",
                            "sector": str(r[sec_col]) if sec_col else ""})
            if len(out) >= min_expected:
                return out
    except Exception:
        pass
    return []


def load_sp400() -> list[dict]:
    return _wiki_constituents(WIKI_SP400, min_expected=300)


def load_sp600() -> list[dict]:
    return _wiki_constituents(WIKI_SP600, min_expected=450)


def sp500_records() -> list[dict]:
    """S&P 500 as [{ticker, name, sector}] from the datahub CSV."""
    try:
        out = []
        for row in _fetch_rows():
            sym = str(row.get("Symbol", "")).replace(".", "-").strip().upper()
            if sym and sym.isascii() and " " not in sym:
                out.append({"ticker": sym, "name": row.get("Name", ""),
                            "sector": row.get("GICS Sector", "")})
        return out if len(out) >= 400 else []
    except Exception:
        return []


def load_sp1500_records() -> tuple[list[dict], dict]:
    """Union of S&P 500 + 400 + 600 as [{ticker, name, sector}], de-duplicated
    (500/400/600 are mutually exclusive by construction, so overlap is minimal).
    Returns (records, source_counts). Empty list only on total failure."""
    counts = {}
    merged: dict[str, dict] = {}
    for label, loader in (("sp500", sp500_records), ("sp400", load_sp400),
                          ("sp600", load_sp600)):
        recs = loader()
        counts[label] = len(recs)
        for r in recs:
            merged.setdefault(r["ticker"], r)   # first source wins on dup
    # Shared universe (config/unified_universe.json): add names the jarvis screen covers
    # that the index lists do not. Absent file -> plain S&P 1500, as before.
    try:
        shared = json.loads((Path(__file__).resolve().parent.parent / "config"
                             / "unified_universe.json").read_text(encoding="utf-8"))
        extra = 0
        for tk, meta in shared.get("names", {}).items():
            if tk not in merged:
                merged[tk] = {"ticker": tk, "name": meta.get("name", ""),
                              "sector": meta.get("sector", "")}
                extra += 1
        counts["shared_extra"] = extra
    except (OSError, ValueError):
        pass
    return list(merged.values()), counts


def build_universe(refresh: bool = True, price_provider=None) -> dict:
    """Construct the investable universe: S&P 1500 union -> hard liquidity
    filters (price>MIN_PRICE, 20d ADV>MIN_ADV_USD). Writes data/universe.json
    with per-name {ticker,name,sector,market_cap(null until scan),last_refresh}
    and logs how many names each filter removed. `price_provider(tickers)` ->
    {ticker: {"price":float,"adv":float}} is injectable for tests; the live
    default uses batched OHLCV via swing_scanner._download_frames.

    Market cap (and the <MIN_MARKET_CAP exclusion) is deferred to the scan's
    fundamental step where .info is already fetched — for S&P 1500 the floor is
    near-guaranteed by index membership (S&P 600 inclusion floor is ~$1B), so
    this is belt-and-suspenders, not the primary gate."""
    import scanner_config as cfg
    cfg.DATA_DIR.mkdir(exist_ok=True)

    records, source_counts = load_sp1500_records()
    log = {"source_counts": source_counts, "raw_union": len(records)}
    if not records:
        log["error"] = "constituent sourcing failed (network/parse) — no universe built"
        return log

    tickers = [r["ticker"] for r in records]
    if price_provider is None:
        price_provider = _live_price_adv
    pdata = price_provider(tickers)

    kept, removed_price, removed_adv, removed_nodata = [], 0, 0, 0
    for r in records:
        pd_ = pdata.get(r["ticker"])
        if not pd_ or pd_.get("price") is None or pd_.get("adv") is None:
            removed_nodata += 1
            continue
        if pd_["price"] < cfg.MIN_PRICE:
            removed_price += 1
            continue
        if pd_["adv"] < cfg.MIN_ADV_USD:
            removed_adv += 1
            continue
        kept.append({"ticker": r["ticker"], "name": r.get("name", ""),
                     "sector": r.get("sector", ""), "price": round(pd_["price"], 2),
                     "adv20": round(pd_["adv"], 0), "market_cap": None})

    log.update({"removed_no_price_data": removed_nodata,
                "removed_below_min_price": removed_price,
                "removed_below_min_adv": removed_adv,
                "kept": len(kept)})
    blob = {"date": date.today().isoformat(), "count": len(kept),
            "filters": {"min_price": cfg.MIN_PRICE, "min_adv_usd": cfg.MIN_ADV_USD},
            "build_log": log, "names": kept}
    cfg.UNIVERSE_FILE.write_text(json.dumps(blob, indent=2))
    return log


def _live_price_adv(tickers: list[str]) -> dict:
    """Batched last price + 20d average daily DOLLAR volume via the scanner's
    chunked downloader (robust to rate-limited chunks). Live edge only."""
    import scanner_config as cfg
    import swing_scanner as sc
    from datetime import timedelta
    end = date.today()
    start = end - timedelta(days=cfg.ADV_LOOKBACK_DAYS * 3 + 15)
    frames = sc._download_frames(sorted(set(tickers)), start.isoformat(),
                                 end.isoformat(), chunk=cfg.OHLCV_CHUNK)
    out = {}
    for tk, df in frames.items():
        try:
            if df is None or df.empty or "Close" not in df:
                continue
            close = df["Close"].dropna()
            vol = df["Volume"].dropna() if "Volume" in df else None
            if len(close) < 5 or vol is None or len(vol) < 5:
                continue
            n = cfg.ADV_LOOKBACK_DAYS
            adv = float((close.tail(n) * vol.tail(n)).mean())
            out[tk] = {"price": float(close.iloc[-1]), "adv": adv}
        except Exception:
            continue
    return out


def load_universe(warn: bool = True) -> dict:
    """Read data/universe.json. Returns {} if absent. If `warn`, attaches a
    LOUD staleness flag when the constituent build is older than the configured
    max age — never silently trusts an old list."""
    import scanner_config as cfg
    if not cfg.UNIVERSE_FILE.exists():
        return {}
    blob = json.loads(cfg.UNIVERSE_FILE.read_text())
    if warn:
        try:
            age = (date.today() - date.fromisoformat(blob.get("date", "1970-01-01"))).days
            blob["_age_days"] = age
            if age > cfg.UNIVERSE_MAX_AGE_DAYS:
                blob["_stale_warning"] = (
                    f"⚠ UNIVERSE STALE — built {age}d ago (>{cfg.UNIVERSE_MAX_AGE_DAYS}d). "
                    f"Constituents may have changed; run refresh_universe().")
        except Exception:
            pass
    return blob


def refresh_universe() -> dict:
    """Manual/scheduled rebuild of the investable universe. Returns the build log."""
    return build_universe(refresh=True)


if __name__ == "__main__":
    syms = load_sp500()
    print(f"S&P 500: {len(syms)} tickers" if syms
          else "S&P 500 unavailable (network/parse) — caller falls back to DEFAULT_WATCHLIST")
    if syms:
        print("  sample:", ", ".join(syms[:15]), "...")
