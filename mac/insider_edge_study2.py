"""
Survivorship-HARDER insider-buying edge study — EDGAR-native discovery.

The difference from insider_edge_study.py (which started from a hand-picked list
of ~27 names that SURVIVED to today): this study DISCOVERS the universe straight
from EDGAR's quarterly full-index, which lists every Form 4 filing by every
issuer in that quarter — INCLUDING companies that later delisted/went bankrupt.
We pull the `issuerTradingSymbol` out of each filing, so a dead name carries its
ticker. That removes selection bias from the DISCOVERY side.

It does NOT magically price the dead names: yfinance won't serve most delisted
tickers, so the forward-return measurement is still limited to names a price
backend can serve. The honest contribution is that we now MEASURE that gap:
  - how many discovered insider-buy events are on names we CANNOT price, and
  - the edge re-tested on the priceable subset, with the unpriceable count
    reported alongside so the residual survivorship bias is a NUMBER, not a
    hand-wave.
(Plug a delisted-capable backend into price_source — free Tiingo key, or a
revived stooq — and the unpriceable set shrinks toward zero.)

Method (unchanged from the original where it overlaps, so results are comparable):
  - FILING-date entry (public availability), next bar, forward EXCESS vs SPY.
  - open-market PURCHASES only (code 'P', acquired, >= $25k).
  - same pre-declared variations (any / CEO-CFO / large / cluster), same horizons,
    same cluster-bootstrap robustness gauntlet (edge_stats), same OOS halves.

Discovery is SAMPLED (Form 4 is ~125k filings/quarter; most are sales/grants).
We sample up to `cap_per_qtr` filings per quarter, keep the open-market buys, and
cache everything so re-runs are fast. The sample size achieved is reported — if
it's underpowered we SAY SO rather than conclude.
"""

from __future__ import annotations

import io
import json
import random
import re
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

import insider_signal as ins
import insider_edge_study as ies   # reuse BuyEvent, VARIATIONS, run_study, format_study
import edge_stats
import price_source as ps

UA = ins.UA
IDX_CACHE = Path.home() / ".edgar_index_cache"
FILING_CACHE = Path.home() / ".insider_full_cache"      # parsed (symbol, txns) per accession
EVENTS_CACHE = Path.home() / ".insider_events_cache.json"
BULK_CACHE = Path.home() / ".insider_bulk_cache"        # parsed buy events per quarter (bulk path)
# SEC's pre-parsed Form 3/4/5 quarterly data sets: one ZIP holds EVERY insider
# transaction for the quarter (incl. delisted issuers), already structured into
# TSVs joinable by accession. This replaces fetching tens of thousands of filing
# XMLs one-by-one with a SINGLE ~13MB download per quarter — a complete census,
# not a sample, and orders of magnitude faster.
BULK_URL = ("https://www.sec.gov/files/structureddata/data/"
            "insider-transactions-data-sets/{y}q{q}_form345.zip")
# SEC moved the newest quarters (2026Q2 onward, seen 2026-12-09) to a second path
# and left the older ones where they were, so try both.
BULK_URL_ALT = ("https://www.sec.gov/files/datastandardsinnovation/data/"
                "insider-transactions-data-sets/{y}q{q}_form345.zip")


def bulk_urls(year: int, q: int) -> list[str]:
    return [u.format(y=year, q=q) for u in (BULK_URL, BULK_URL_ALT)]
_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
_LAST_REQ = [0.0]
_SYM_RE = re.compile(r"<issuerTradingSymbol>\s*([^<\s]+)\s*</issuerTradingSymbol>", re.I)
_OWN_RE = re.compile(r"<ownershipDocument>.*?</ownershipDocument>", re.S | re.I)


def _get(url: str, timeout: int = 30, retries: int = 1) -> bytes:
    dt = time.time() - _LAST_REQ[0]
    if dt < 0.15:                      # SEC politeness: <10 req/s, stay well under
        time.sleep(0.15 - dt)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    last = None
    for attempt in range(retries + 1):
        try:
            out = urllib.request.urlopen(req, timeout=timeout).read()
            _LAST_REQ[0] = time.time()
            return out
        except Exception as e:         # transient timeouts on the big quarterly
            last = e                   # indices (older quarters are ~50MB) — retry
            time.sleep(1.0 + attempt)
    _LAST_REQ[0] = time.time()
    raise last


# --------------------------------------------------------------------------- #
# pure parsing helpers (network-free, unit-tested)
# --------------------------------------------------------------------------- #
def parse_form_idx(text: str) -> list[tuple[str, str, str]]:
    """Parse an EDGAR form.idx body -> [(cik, filing_date, path)] for Form 4s.
    The file is fixed-ish width with a header; Form-type rows start with '4 '."""
    out = []
    for line in text.splitlines():
        if not line.startswith("4 ") and not line.startswith("4\t"):
            continue
        # columns: Form Type | Company | CIK | Date Filed | File Name
        # split on 2+ spaces is fragile (company names have spaces) — anchor on
        # the path at the end and the date just before it.
        m = re.search(r"(\d{1,10})\s+(\d{4}-\d{2}-\d{2})\s+(edgar/data/\S+\.txt)\s*$", line)
        if m:
            out.append((m.group(1), m.group(2), m.group(3)))
    return out


def extract_form4(txt: str) -> tuple[str | None, list]:
    """From a Form 4 full-submission .txt, return (issuer_symbol, [InsiderTxn]).
    Pure: reuses insider_signal.parse_form4 on the embedded ownership XML."""
    sym = None
    ms = _SYM_RE.search(txt)
    if ms:
        s = ms.group(1).strip().upper()
        if s and s not in ("NONE", "N/A", "-"):
            sym = s
    block = _OWN_RE.search(txt)
    txns = ins.parse_form4(block.group(0).encode()) if block else []
    return sym, txns


def _norm_date(s: str) -> str:
    """SEC bulk dates look like '31-MAR-2016' -> '2016-03-31'. Locale-independent
    (we map the month abbreviation ourselves)."""
    s = (s or "").strip()
    parts = s.split("-")
    if len(parts) == 3 and parts[1].upper() in _MONTHS:
        return f"{parts[2]}-{_MONTHS[parts[1].upper()]:02d}-{int(parts[0]):02d}"
    return s[:10]                                  # already ISO, or unknown — pass through


def _is_ceo_cfo(title: str) -> bool:
    ti = (title or "").lower()
    return any(k in ti for k in ("chief executive", "ceo", "chief financial",
                                 "cfo", "president"))


# --------------------------------------------------------------------------- #
# discovery via SEC's pre-parsed bulk data sets (DEFAULT — fast complete census)
# --------------------------------------------------------------------------- #
def parse_bulk_zip(zbytes: bytes) -> list[dict]:
    """Parse a Form345 quarterly ZIP into open-market BUY events (code 'P',
    acquired, >= MIN_MEANINGFUL_USD), one per filing (accession). Pure: takes the
    raw zip bytes. Joins SUBMISSION (ticker, filing date, Form-4 filter),
    REPORTINGOWNER (name/title), and NONDERIV_TRANS (P-buy value) by accession."""
    import csv
    zf = zipfile.ZipFile(io.BytesIO(zbytes))

    def _reader(name):
        return csv.DictReader(io.TextIOWrapper(zf.open(name), "latin-1"), delimiter="\t")

    subs: dict = {}                                # accession -> (filing_date, ticker)
    for row in _reader("SUBMISSION.tsv"):
        if (row.get("DOCUMENT_TYPE") or "").strip() != "4":
            continue                               # Form 4 only (skip 3/5)
        sym = (row.get("ISSUERTRADINGSYMBOL") or "").strip().upper()
        if sym in ("NONE", "N/A", "-", "NA"):      # placeholder, not a real ticker
            sym = ""
        subs[row["ACCESSION_NUMBER"]] = (_norm_date(row.get("FILING_DATE", "")), sym)

    owners: dict = {}                              # accession -> (name, title)
    for row in _reader("REPORTINGOWNER.tsv"):
        owners[row["ACCESSION_NUMBER"]] = (
            (row.get("RPTOWNERNAME") or "").strip(),
            (row.get("RPTOWNER_TITLE") or "").strip())

    val: dict = {}                                 # accession -> summed P-buy $ value
    for row in _reader("NONDERIV_TRANS.tsv"):
        if (row.get("TRANS_CODE") or "").strip() != "P":
            continue
        if (row.get("TRANS_ACQUIRED_DISP_CD") or "").strip() != "A":
            continue                               # acquired only (a real purchase)
        try:
            v = (float(row.get("TRANS_SHARES") or 0)
                 * float(row.get("TRANS_PRICEPERSHARE") or 0))
        except ValueError:
            continue
        acc = row["ACCESSION_NUMBER"]
        val[acc] = val.get(acc, 0.0) + v

    events = []
    for acc, v in val.items():
        if v < ins.MIN_MEANINGFUL_USD:
            continue
        sub = subs.get(acc)
        if not sub or not sub[1]:                  # must be a Form 4 with a ticker
            continue
        fdate, sym = sub
        name, title = owners.get(acc, ("", ""))
        events.append({"ticker": sym, "cik": "", "filing_date": fdate, "value": v,
                       "owner": name, "title": title, "is_ceo_cfo": _is_ceo_cfo(title)})
    return events


def _bulk_quarter(year: int, q: int) -> list[dict]:
    BULK_CACHE.mkdir(exist_ok=True)
    cf = BULK_CACHE / f"{year}q{q}.json"
    if cf.exists():
        try:
            return json.loads(cf.read_text())
        except Exception:
            pass
    events, err = None, None
    for url in bulk_urls(year, q):
        try:
            events = parse_bulk_zip(_get(url, timeout=180, retries=2))
            break
        except Exception as e:
            err = e
    if events is None:
        print(f"  {year}Q{q}: bulk dataset fetch/parse failed ({type(err).__name__}) — skipped")
        return []
    if events:                                     # never cache a failed/empty quarter
        try:
            cf.write_text(json.dumps(events))
        except Exception:
            pass
    return events


def _attach_cluster_context(events: list[dict], window_days: int = 45) -> None:
    """Annotate each event with `distinct_recent` = the number of DISTINCT insiders
    who bought the same ticker within +/-window_days. Computed over the FULL census
    (before any sampling) so the cluster variation isn't undercounted when the set
    is later downsampled for pricing. Mutates events in place."""
    by_ticker: dict = {}
    for e in events:
        by_ticker.setdefault(e["ticker"], []).append(e)
    for evs in by_ticker.values():
        dated = [(pd.Timestamp(e["filing_date"]), e) for e in evs]
        for d0, e in dated:
            e["distinct_recent"] = len({o["owner"] for d2, o in dated
                                        if abs((d2 - d0).days) <= window_days})


def discover_buys_bulk(quarters: list[tuple[int, int]], max_events: int = 2500,
                       seed: int = 7, fresh: bool = False) -> list[dict]:
    """COMPLETE survivorship-free census of open-market insider buys across the
    quarters, from SEC's bulk data sets. Cluster context is computed over the FULL
    census; THEN, if it exceeds `max_events`, we take a SEEDED RANDOM sample
    (unbiased — unlike a survivor list) so the per-ticker pricing pass stays
    tractable."""
    all_events: list[dict] = []
    for year, q in quarters:
        if fresh:
            (BULK_CACHE / f"{year}q{q}.json").unlink(missing_ok=True)
        qe = _bulk_quarter(year, q)
        if qe:
            print(f"  {year}Q{q}: {len(qe)} open-market buys (>=${ins.MIN_MEANINGFUL_USD//1000}k)")
        all_events.extend(qe)
    _attach_cluster_context(all_events)            # clusters from the FULL census
    n = len(all_events)
    if n > max_events:
        random.Random(seed).shuffle(all_events)
        all_events = all_events[:max_events]
        print(f"  census = {n} buys; randomly sampled {max_events} for pricing "
              f"(unbiased — full census is survivorship-free).")
    return all_events


# --------------------------------------------------------------------------- #
# discovery via EDGAR full-index (LEGACY fallback — slow, sampled per-filing)
# --------------------------------------------------------------------------- #
def _quarter_index(year: int, q: int) -> list[tuple[str, str, str]]:
    IDX_CACHE.mkdir(exist_ok=True)
    cf = IDX_CACHE / f"form_{year}_Q{q}.json"
    if cf.exists():
        try:
            return [tuple(r) for r in json.loads(cf.read_text())]
        except Exception:
            pass
    try:
        # older quarters' form.idx run ~50MB → generous timeout + a retry
        raw = _get(f"https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{q}/form.idx",
                   timeout=180, retries=2)
        rows = parse_form_idx(raw.decode("latin-1"))
    except Exception:
        rows = []
    # Only cache a NON-EMPTY parse. Every quarter has thousands of Form 4s, so an
    # empty result means a transient fetch/parse failure — caching it would poison
    # the cache permanently (no TTL). Don't persist failure.
    if rows:
        try:
            cf.write_text(json.dumps(rows))
        except Exception:
            pass
    return rows


def _cached_extract(cik: str, path: str) -> tuple[str | None, list]:
    FILING_CACHE.mkdir(exist_ok=True)
    acc = path.rsplit("/", 1)[-1].replace(".txt", "")
    cf = FILING_CACHE / f"{acc}.json"
    if cf.exists():
        try:
            blob = json.loads(cf.read_text())
            return blob.get("symbol"), [ins.InsiderTxn(**t) for t in blob.get("txns", [])]
        except Exception:
            pass
    try:
        txt = _get(f"https://www.sec.gov/Archives/{path}").decode("latin-1")
        sym, txns = extract_form4(txt)
    except Exception:
        sym, txns = None, []
    try:
        cf.write_text(json.dumps({"symbol": sym, "txns": [t.__dict__ for t in txns]}))
    except Exception:
        pass
    return sym, txns


def discover_buys(quarters: list[tuple[int, int]], cap_per_qtr: int = 800,
                  seed: int = 7, fresh: bool = False) -> list[dict]:
    """Sample Form 4 filings per quarter, keep open-market buys with a ticker.
    Returns raw event dicts (ticker, cik, filing_date, value, owner, title,
    is_ceo_cfo). Cached per quarter to EVENTS_CACHE."""
    cache = {}
    if EVENTS_CACHE.exists() and not fresh:
        try:
            cache = json.loads(EVENTS_CACHE.read_text())
        except Exception:
            cache = {}
    rng = random.Random(seed)
    events: list[dict] = []
    for year, q in quarters:
        key = f"{year}Q{q}"
        if key in cache:
            events.extend(cache[key])
            continue
        rows = _quarter_index(year, q)
        if not rows:
            # index fetch failed (every real quarter has thousands of Form 4s) —
            # skip WITHOUT caching so the quarter is retried next run, not frozen at 0.
            print(f"  {key}: index unavailable (fetch failed) — skipped, will retry")
            continue
        rng.shuffle(rows)
        rows = rows[:cap_per_qtr]
        qevents = []
        for cik, fdate, path in rows:
            sym, txns = _cached_extract(cik, path)
            if not sym:
                continue
            for t in txns:
                if t.open_market_buy and t.value >= ins.MIN_MEANINGFUL_USD:
                    ti = (t.title or "").lower()
                    qevents.append({
                        "ticker": sym, "cik": cik, "filing_date": fdate,
                        "value": t.value, "owner": t.owner, "title": t.title,
                        "is_ceo_cfo": any(k in ti for k in (
                            "chief executive", "ceo", "chief financial", "cfo",
                            "president"))})
        cache[key] = qevents
        events.extend(qevents)
        print(f"  {key}: {len(rows)} filings sampled -> {len(qevents)} open-market buys")
    try:
        EVENTS_CACHE.write_text(json.dumps(cache))
    except Exception:
        pass
    return events


# --------------------------------------------------------------------------- #
# pricing + coverage (the survivorship-gap measurement)
# --------------------------------------------------------------------------- #
@dataclass
class Coverage:
    n_events: int
    n_priced: int
    n_unpriced: int
    names_total: int
    names_priced: int
    names_unpriced: int
    unpriced_tickers: list

    @property
    def event_gap(self) -> float:
        return self.n_unpriced / self.n_events if self.n_events else float("nan")

    @property
    def name_gap(self) -> float:
        return self.names_unpriced / self.names_total if self.names_total else float("nan")


def price_events(raw_events: list[dict], years: int = 11
                 ) -> tuple[list, Coverage]:
    """Attach forward returns (vs SPY) to each event via price_source. Returns
    (list[ies.BuyEvent] for priceable events, Coverage). Unpriceable names are
    EXCLUDED from the edge stats but COUNTED in Coverage — that count is the
    measured survivorship gap."""
    spy = ps.get_history("SPY", years=years)
    if spy is None:
        raise RuntimeError("could not load SPY benchmark prices")
    spy_close = spy["Close"]
    maxh = max(ies.HORIZONS)

    tickers = sorted({e["ticker"] for e in raw_events})
    hist: dict = {}
    for tk in tickers:
        hist[tk] = ps.get_history(tk, years=years)

    by_name_priced: dict = {}
    out: list = []
    n_priced = n_unpriced = 0
    for e in raw_events:
        tk = e["ticker"]
        df = hist.get(tk)
        if df is None:
            n_unpriced += 1
            by_name_priced.setdefault(tk, False)
            continue
        idx = df.index
        fdate = pd.Timestamp(e["filing_date"])
        pos = idx.searchsorted(fdate)            # enter NEXT bar after filing date
        if pos < 1 or pos >= len(idx) - maxh - 1:
            n_unpriced += 1                       # have prices but not around this date
            by_name_priced.setdefault(tk, False)
            continue
        c = df["Close"]
        spy_al = spy_close.reindex(idx).ffill()
        if pd.isna(spy_al.iloc[pos]):
            n_unpriced += 1
            continue
        fwd = {h: float(c.iloc[pos + h] / c.iloc[pos] - 1) for h in ies.HORIZONS}
        sfwd = {h: float(spy_al.iloc[pos + h] / spy_al.iloc[pos] - 1) for h in ies.HORIZONS}
        # cluster context: prefer the full-census count attached at discovery
        # (accurate); fall back to the in-set recompute for the legacy path, which
        # is sampled and therefore UNDERCOUNTS clusters (noted as a caveat).
        distinct = e.get("distinct_recent")
        if distinct is None:
            distinct = len({o["owner"] for o in raw_events
                            if o["ticker"] == tk
                            and abs((pd.Timestamp(o["filing_date"]) - fdate).days) <= 45})
        out.append(ies.BuyEvent(
            ticker=tk, filing_date=fdate, value=e["value"],
            is_ceo_cfo=e["is_ceo_cfo"], distinct_recent=distinct,
            fwd=fwd, spy_fwd=sfwd))
        n_priced += 1
        by_name_priced[tk] = True

    names_priced = sum(1 for v in by_name_priced.values() if v)
    unpriced_tickers = sorted(tk for tk, ok in by_name_priced.items() if not ok)
    cov = Coverage(
        n_events=len(raw_events), n_priced=n_priced, n_unpriced=n_unpriced,
        names_total=len(by_name_priced), names_priced=names_priced,
        names_unpriced=len(unpriced_tickers), unpriced_tickers=unpriced_tickers)
    return out, cov


def format_coverage(cov: Coverage) -> str:
    enabled = [n for n, _ in ps.BACKENDS]
    L = ["  SURVIVORSHIP-GAP MEASUREMENT (the point of EDGAR-native discovery):",
         f"    discovered buy events ...... {cov.n_events}",
         f"    priceable (in edge test) ... {cov.n_priced}",
         f"    UNPRICEABLE ................ {cov.n_unpriced}  "
         f"({cov.event_gap:.0%} of events)",
         f"    distinct names ............. {cov.names_total} "
         f"({cov.names_priced} priced / {cov.names_unpriced} unpriceable = "
         f"{cov.name_gap:.0%} name gap)",
         f"    price backends enabled ..... {enabled}"]
    if cov.names_unpriced:
        sample = ", ".join(cov.unpriced_tickers[:18])
        L.append(f"    unpriceable tickers (delisted/illiquid, the bias): {sample}"
                 + (" ..." if cov.names_unpriced > 18 else ""))
        L.append("    -> these are exactly the names a survivor-list study never "
                 "sees. Add a delisted-capable")
        L.append("       backend (TIINGO_API_KEY, free) to price them and shrink "
                 "this gap toward zero.")
    return "\n".join(L)


def _log_ledger(res, cov, n_quarters):
    try:
        import final_exam_backtest as fe
        cells = [(v, h, s) for v, byh in res.items() for h, s in byh.items() if s["n"]]
        if not cells:
            return
        v, h, s = max(cells, key=lambda c: c[2]["after_cost"])
        b = s["boot"]
        fe.append_ledger({
            "ts": pd.Timestamp.now().isoformat(),
            "hypothesis_id": "insider_buy_edgar_native",
            "hypothesis_name": f"BEST: {v} @ {h}d (EDGAR-native discovery)",
            "cells_tested": len(cells), "n": s["n"], "n_clusters": b["n_clusters"],
            "excess_after_cost": s["after_cost"], "p_bootstrap": b["p_gt0"],
            "ci_low": b["ci_low"], "h1": s["h1_mean"], "h2": s["h2_mean"],
            "passed_final_exam": bool(edge_stats.is_robust(b, s["after_cost"])
                                      and s["h1_mean"] > 0 and s["h2_mean"] > 0),
            "adopted": False,
            "notes": f"EDGAR-native (survivorship-harder) insider study; "
                     f"{n_quarters} quarters; event survivorship gap "
                     f"{cov.event_gap:.0%}, name gap {cov.name_gap:.0%}; "
                     f"{cov.n_unpriced} unpriceable events excluded; "
                     f"{len(cells)} cells tested"})
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_quarters(spec: str) -> list[tuple[int, int]]:
    """'2016Q1:2022Q4' -> every quarter in the inclusive range."""
    a, b = spec.split(":")
    ya, qa = int(a[:4]), int(a[5])
    yb, qb = int(b[:4]), int(b[5])
    out = []
    y, q = ya, qa
    while (y, q) <= (yb, qb):
        out.append((y, q))
        q += 1
        if q > 4:
            q, y = 1, y + 1
    return out


def main() -> int:
    fresh = "--fresh" in sys.argv
    legacy = "--legacy" in sys.argv          # use the slow per-filing sampled path
    qspec = "2016Q1:2022Q4"
    cap = 800
    max_events = 2500
    for a in sys.argv[1:]:
        if a.startswith("--quarters="):
            qspec = a.split("=", 1)[1]
        elif a.startswith("--cap="):
            cap = int(a.split("=", 1)[1])
        elif a.startswith("--max-events="):
            max_events = int(a.split("=", 1)[1])
    quarters = parse_quarters(qspec)
    if legacy:
        print(f"# EDGAR full-index (LEGACY) discovery: {len(quarters)} quarters "
              f"({qspec}), sampling up to {cap} Form 4s/quarter — SLOW.")
        raw = discover_buys(quarters, cap_per_qtr=cap, fresh=fresh)
    else:
        print(f"# SEC bulk-dataset discovery: {len(quarters)} quarters ({qspec}) — "
              f"COMPLETE survivorship-free census, one ~13MB download/quarter.")
        raw = discover_buys_bulk(quarters, max_events=max_events, fresh=fresh)
    if not raw:
        print("  No open-market insider buys discovered — widen --quarters.")
        return 0
    print(f"# {len(raw)} open-market buy events to price "
          f"({len({e['ticker'] for e in raw})} distinct tickers)...")
    events, cov = price_events(raw)
    print(format_coverage(cov))
    print()
    res = ies.run_study(events)
    if not res:
        print("  No priceable events to test (the entire discovered set is "
              "unpriceable — add a delisted price backend).")
        return 0
    print(ies.format_study(res, len(events), cov.names_priced))
    _log_ledger(res, cov, len(quarters))
    print("\n  NOTE: discovery is survivorship-FREE (EDGAR lists delisted issuers); "
          "the EDGE TEST\n  still omits the unpriceable names above, so the residual "
          "bias is the reported gap,\n  not zero. Cluster counts are undercounted by "
          "sampling (a name's other buys may\n  not be in the sample).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
