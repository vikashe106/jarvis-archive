"""
SEC Form 4 open-market insider-BUYING signal (free, public EDGAR data only).

Why this and not another technical filter: corporate insiders buying their OWN
stock on the open market is one of the few non-price signals with documented
(modest) predictive value — strongest for CLUSTER buys and CEO/CFO purchases in
small/mid-caps. It is slow (drift over weeks-months) and noisy, so it belongs as
CATALYST / CONVICTION CONTEXT, never an automatic trigger.

Honesty rules baked in:
  - Only OPEN-MARKET PURCHASES (transaction code 'P', acquired) count as buying.
    Grants/awards ('A'), option exercises ('M'), tax withholding ('F'), gifts
    ('G') and sales ('S') are explicitly excluded or downweighted.
  - Everything is parsed from the real filing XML. If EDGAR is unreachable,
    rate-limited, or a name has no recent Form 4s, the result is labelled
    unavailable/empty — never fabricated.
  - 10b5-1 plans are NOT reliably machine-detectable from the structured XML, so
    we do not claim to filter them (noted as a caveat) rather than guess.

Data: EDGAR submissions API + filing XML. User-Agent from $EDGAR_USER_AGENT
(SEC requires a contact UA). Polite rate limiting + on-disk cache by accession.

Pure scoring (`score_insider`) is network-free and unit-tested; `analyze` is the
live wrapper.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

# Harden XML parsing against XXE / billion-laughs (we parse remote filings).
try:
    import defusedxml.ElementTree as ET
except ImportError:                       # pragma: no cover
    import xml.etree.ElementTree as ET    # SEC is a trusted HTTPS source; still
    # recommend `pip install defusedxml` for defense-in-depth.

UA = os.environ.get("EDGAR_USER_AGENT", "swing-research-terminal contact@example.com")
CACHE = Path.home() / ".insider_cache"
CIK_CACHE = Path.home() / ".edgar_cik_cache.json"
MIN_MEANINGFUL_USD = 25_000          # below this an open-market buy is symbolic
CLUSTER_WINDOW_DAYS = 45             # distinct insiders buying within this = cluster
_LAST_REQ = [0.0]                    # crude global rate-limit clock


def _get(url: str, timeout: int = 20) -> bytes:
    # SEC asks for <=10 req/s; keep well under and identify ourselves.
    dt = time.time() - _LAST_REQ[0]
    if dt < 0.15:
        time.sleep(0.15 - dt)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    out = urllib.request.urlopen(req, timeout=timeout).read()
    _LAST_REQ[0] = time.time()
    return out


@dataclass
class InsiderTxn:
    owner: str
    title: str
    is_director: bool
    is_officer: bool
    is_ten_pct: bool
    code: str                  # SEC transaction code (P=buy, S=sale, A=grant, ...)
    acquired: bool             # A/D == 'A'
    shares: float
    price: float
    value: float
    date: str
    open_market_buy: bool      # code 'P' and acquired


@dataclass
class InsiderSignal:
    ticker: str
    score: float               # 0-100
    open_market_buys: int
    total_buy_value: float
    distinct_buyers: int
    cluster: bool
    most_senior_buyer: str
    recent_buys: list = field(default_factory=list)   # list[dict]
    data_quality: str = "ok"   # ok | empty | unavailable
    as_of: str = ""
    caveats: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# ticker -> CIK
# --------------------------------------------------------------------------- #
def ticker_to_cik(ticker: str) -> str | None:
    ticker = ticker.upper()
    cache = {}
    if CIK_CACHE.exists() and (time.time() - CIK_CACHE.stat().st_mtime) < 7 * 86400:
        try:
            cache = json.loads(CIK_CACHE.read_text())
        except Exception:
            cache = {}
    if not cache:
        try:
            m = json.loads(_get("https://www.sec.gov/files/company_tickers.json").decode())
            cache = {v["ticker"].upper(): f"{int(v['cik_str']):010d}" for v in m.values()}
            CIK_CACHE.write_text(json.dumps(cache))
        except Exception:
            return None
    return cache.get(ticker)


# --------------------------------------------------------------------------- #
# fetch + parse Form 4 filings
# --------------------------------------------------------------------------- #
def _recent_form4_accessions(cik: str, lookback_days: int, cap: int) -> list[tuple[str, str]]:
    """Return [(accession, filingDate)] for recent Form 4s within lookback."""
    try:
        sub = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik}.json").decode())
    except Exception:
        return []
    rec = sub.get("filings", {}).get("recent", {})
    forms = rec.get("form", [])
    accs = rec.get("accessionNumber", [])
    dates = rec.get("filingDate", [])
    cutoff = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    out = []
    for f, a, d in zip(forms, accs, dates):
        if f == "4" and d >= cutoff:
            out.append((a, d))
        if len(out) >= cap:
            break
    return out


def parse_form4(xml_bytes: bytes) -> list[InsiderTxn]:
    """Parse a Form 4 XML into non-derivative transactions. Pure (testable)."""
    txns = []
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return txns
    owner = root.findtext(".//rptOwnerName") or "?"
    rel = root.find(".//reportingOwnerRelationship")
    is_dir = is_off = is_ten = False
    title = ""
    if rel is not None:
        is_dir = (rel.findtext("isDirector") or "").strip() in ("1", "true")
        is_off = (rel.findtext("isOfficer") or "").strip() in ("1", "true")
        is_ten = (rel.findtext("isTenPercentOwner") or "").strip() in ("1", "true")
        title = (rel.findtext("officerTitle") or "").strip()
    for txn in root.findall(".//nonDerivativeTransaction"):
        code = txn.findtext(".//transactionCode") or ""
        ad = txn.findtext(".//transactionAcquiredDisposedCode/value") or ""
        try:
            shares = float(txn.findtext(".//transactionShares/value") or 0)
        except ValueError:
            shares = 0.0
        try:
            price = float(txn.findtext(".//transactionPricePerShare/value") or 0)
        except ValueError:
            price = 0.0
        date = txn.findtext(".//transactionDate/value") or ""
        acquired = ad == "A"
        txns.append(InsiderTxn(
            owner=owner, title=title, is_director=is_dir, is_officer=is_off,
            is_ten_pct=is_ten, code=code, acquired=acquired, shares=shares,
            price=price, value=shares * price, date=date,
            open_market_buy=(code == "P" and acquired)))
    return txns


def _cached_parse(cik: str, accession: str) -> list[InsiderTxn]:
    CACHE.mkdir(exist_ok=True)
    cf = CACHE / f"{accession}.json"
    if cf.exists():
        try:
            data = json.loads(cf.read_text())
            return [InsiderTxn(**t) for t in data]
        except Exception:
            pass
    accn = accession.replace("-", "")
    try:
        idx = json.loads(_get(
            f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn}/index.json").decode())
        xmls = [d["name"] for d in idx["directory"]["item"] if d["name"].endswith(".xml")]
        if not xmls:
            return []
        raw = _get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn}/{xmls[0]}")
    except Exception:
        return []
    txns = parse_form4(raw)
    try:
        cf.write_text(json.dumps([t.__dict__ for t in txns]))
    except Exception:
        pass
    return txns


# --------------------------------------------------------------------------- #
# scoring (pure)
# --------------------------------------------------------------------------- #
def _seniority(t: InsiderTxn) -> float:
    ti = t.title.lower()
    if any(k in ti for k in ("chief executive", "ceo", "president")) or "chief financial" in ti or "cfo" in ti:
        return 1.0
    if t.is_officer:
        return 0.8
    if t.is_director:
        return 0.65
    if t.is_ten_pct:
        return 0.4          # 10% owners can be passive funds — weakest
    return 0.5


def score_insider(txns: list[InsiderTxn], ticker: str = "?",
                  lookback_days: int = 90, as_of: str | None = None) -> InsiderSignal:
    """Score open-market insider buying. Pure: pass a list of InsiderTxn."""
    as_of = as_of or datetime.now().strftime("%Y-%m-%d")
    buys = [t for t in txns if t.open_market_buy and t.value >= MIN_MEANINGFUL_USD]
    caveats = ["10b5-1 plans not machine-detectable from XML — not filtered.",
               "Insider buying is slow/noisy; treat as weeks-to-months context, "
               "not a timing trigger."]
    if not txns:
        return InsiderSignal(ticker, 0.0, 0, 0.0, 0, False, "", [],
                             data_quality="unavailable", as_of=as_of,
                             caveats=["No Form 4 data fetched (unavailable/rate-limited)."])
    if not buys:
        return InsiderSignal(ticker, 0.0, 0, 0.0, 0, False, "", [],
                             data_quality="empty", as_of=as_of,
                             caveats=["No meaningful open-market insider PURCHASES "
                                      f"(≥${MIN_MEANINGFUL_USD:,.0f}) in the last "
                                      f"{lookback_days}d. (Sales/grants excluded.)"]
                             + caveats)
    distinct = {t.owner for t in buys}
    # cluster: 2+ distinct insiders buying within CLUSTER_WINDOW_DAYS
    dts = sorted(datetime.strptime(t.date, "%Y-%m-%d") for t in buys if t.date)
    cluster = False
    if len(distinct) >= 2 and dts:
        cluster = (dts[-1] - dts[0]).days <= CLUSTER_WINDOW_DAYS
    total_val = sum(t.value for t in buys)
    senior = max(buys, key=lambda t: (_seniority(t), t.value))

    # ---- score 0-100 (transparent additive, capped) ----
    import math
    s = 18.0                                            # base: a real buy exists
    s += min(32, 10 * math.log10(max(total_val, 1) / MIN_MEANINGFUL_USD + 1))  # size
    s += 22 * max(_seniority(t) for t in buys)          # seniority of best buyer
    if cluster:
        s += 20                                         # cluster = strongest signal
    elif len(distinct) >= 2:
        s += 8
    # recency: most recent buy within 30d adds, older fades
    if dts:
        age = (datetime.strptime(as_of, "%Y-%m-%d") - dts[-1]).days
        s += max(0.0, 8 * (1 - age / lookback_days))
    score = float(max(0.0, min(100.0, s)))

    recent = sorted(buys, key=lambda t: t.date, reverse=True)[:6]
    return InsiderSignal(
        ticker=ticker.upper(), score=score, open_market_buys=len(buys),
        total_buy_value=total_val, distinct_buyers=len(distinct), cluster=cluster,
        most_senior_buyer=f"{senior.owner} ({senior.title or ('director' if senior.is_director else 'insider')})",
        recent_buys=[{"owner": t.owner, "title": t.title, "shares": t.shares,
                      "price": t.price, "value": t.value, "date": t.date}
                     for t in recent],
        data_quality="ok", as_of=as_of, caveats=caveats)


def analyze(ticker: str, lookback_days: int = 90, cap: int = 60) -> InsiderSignal:
    """Live: fetch + parse recent Form 4s for `ticker` and score open-market buys."""
    cik = ticker_to_cik(ticker)
    if cik is None:
        return InsiderSignal(ticker.upper(), 0.0, 0, 0.0, 0, False, "", [],
                             data_quality="unavailable",
                             caveats=[f"No CIK found for {ticker} (not in EDGAR map)."])
    accs = _recent_form4_accessions(cik, lookback_days, cap)
    all_txns = []
    for acc, _ in accs:
        all_txns += _cached_parse(cik, acc)
    return score_insider(all_txns, ticker, lookback_days)


def format_signal(s: InsiderSignal) -> str:
    L = [f"  INSIDER (Form 4 open-market buys) — {s.ticker}   score {s.score:.0f}/100"
         f"   [{s.data_quality}]"]
    if s.data_quality == "ok":
        L.append(f"  {s.open_market_buys} buy(s), {s.distinct_buyers} insider(s), "
                 f"${s.total_buy_value:,.0f} total"
                 + ("  ★ CLUSTER BUY" if s.cluster else ""))
        L.append(f"  Most senior buyer: {s.most_senior_buyer}")
        for b in s.recent_buys[:4]:
            L.append(f"    - {b['date']}  {b['owner']} ({b['title'] or 'insider'})  "
                     f"{b['shares']:,.0f}sh @ ${b['price']:,.2f} = ${b['value']:,.0f}")
    for c in s.caveats:
        L.append(f"  ⚠ {c}")
    return "\n".join(L)


def main() -> int:
    import sys
    tk = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    print(format_signal(analyze(tk)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
