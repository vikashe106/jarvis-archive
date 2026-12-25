"""
Insider verdict, RE-RUN on survivorship-complete prices (EODHD).

The 2026-06-14 verdict (insider_verdict.py) rejected insider buying as a
retail-tradable edge on three grounds; the third was that 38% of the sampled
events (755/2,000) could not be priced, and a pessimistic guess about them
erased the pooled edge. EODHD carries delisted and reused-ticker listings, so
those events can now be MEASURED instead of guessed. This module re-prices all
2,000 events from one source and re-applies the same tests.

Rules, fixed BEFORE looking at any result (2026-12-09):

  Sample      the same 2,000 events: discover_buys_bulk(2016Q1:2022Q4, seed=7).
  Listing     every EODHD listing that traded under the ticker, incl. `_old`
              suffixes. Keep the one with a bar strictly before the filing date
              and a bar on/after it. Two such listings = AMBIGUOUS, left out
              (the events carry no CIK or issuer name to break the tie).
  Entry       the listing's first bar on/after the filing date (as before).
  Horizons    5/10/20/40/60/90 sessions on SPY's trading calendar, so a name
              that stops trading still has a defined exit date. Returns use
              EODHD adjusted_close (splits + dividends).
  Delisting   a listing that dies before the exit date exits at its last
              adjusted close, compounded with a delisting return, then holds
              cash to the exit date. Delisting return (Shumway 1997; Shumway &
              Warther 1999), assigned by rule because EODHD gives no reason code:
                DISTRESS = last raw close < $1, or last adjusted close <= 50% of
                           the close 60 sessions earlier
                  -> -30% if the listing's exchange is NYSE/AMEX family,
                     -55% otherwise (Nasdaq, OTC)
                otherwise (likely merger / going private) -> 0%
              plus a sensitivity grid applying 0 / -30 / -55 / -100% to all.
  Costs       cost_model ladder from point-in-time ADV (adjusted close x
              reported volume, as before); the $1 penny floor uses the RAW
              close at entry. The original applied it to adjusted prices,
              which lets a name that later reverse-split look expensive.
  Tests       unchanged: insider_verdict VARIATIONS, _cell (cluster bootstrap
              by filing month), Bonferroni over 24 cells, SPY/QQQ/IWM/IWN.

Added AFTER the first run, and reported as a separate section so the
pre-registered tables above stay as declared: a data-quality screen. The first
run's validation gap (+1.25% vs the old +2.62% @10d on the same events) traced
to ONE event: yfinance fills no-trade days with stale prices, so IGSC
(2018-03-29) was "bought" at $0.035 on a day nothing traded and logged +1,900%.
EODHD has its own defect: names with huge cumulative reverse splits carry an
overflow sentinel adjusted_close = 999999.9999 (with a garbage raw close and
zero volume), which reads as a flat 0% return. `data_defect` drops both kinds.

Network: EODHD only (key EODHD_API_KEY in env or ~/.jarvis.env), raw responses
cached in ~/.eodhd_cache. Read-only research; places nothing.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import cost_model as cm
import insider_edge_study2 as s2
import insider_verdict as iv

CACHE = Path.home() / ".eodhd_cache"
FROM, TO = "2015-06-01", "2023-12-31"
NYSE_FAMILY = {"NYSE", "AMEX", "NYSE MKT", "NYSE ARCA", "NYSE AMERICAN"}
DLRET_NYSE, DLRET_OTHER = -0.30, -0.55
DLRET_GRID = (0.0, -0.30, -0.55, -1.00)
DISTRESS_PRICE, DISTRESS_DROP, DISTRESS_LOOKBACK = 1.0, 0.50, 60
BENCH = iv.BENCHMARKS
_OLD = re.compile(r"_old\d*$", re.IGNORECASE)


# -- EODHD access ------------------------------------------------------------

def _key() -> str:
    k = os.environ.get("EODHD_API_KEY")
    if not k:
        env = Path.home() / ".jarvis.env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("EODHD_API_KEY="):
                    k = line.split("=", 1)[1].strip().strip("\"'")
    if not k:
        raise SystemExit("EODHD_API_KEY not set (env or ~/.jarvis.env)")
    return k


def _get(path: str, **params):
    """GET one EODHD endpoint. 404 -> None. The URL (which holds the key) is
    never printed or raised."""
    q = urllib.parse.urlencode({**params, "fmt": "json", "api_token": _key()})
    url = f"https://eodhd.com/api/{path}?{q}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = f"HTTP {e.code}"
        except Exception as e:  # noqa: BLE001 - transport; message only
            err = type(e).__name__
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"EODHD {path.split('/')[0]} failed: {err}")


def symbol_lists() -> tuple[list[dict], list[dict]]:
    out = []
    for name, extra in (("active", {}), ("delisted", {"delisted": 1})):
        f = CACHE / f"symbols_{name}.json"
        if not f.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(_get("exchange-symbol-list/US", **extra) or []))
        out.append(json.loads(f.read_text()))
    return out[0], out[1]


def _bars_file(code: str, subdir: str = "eod") -> Path:
    """One cached history per (window, listing). A different fetch window must
    use a different `subdir`: the file name carries no dates, so reusing "eod"
    for another window would silently serve the old window's bars."""
    return CACHE / subdir / f"{code}.json"


def fetch_bars(codes, threads: int = 8, start: str = FROM, end: str = TO,
               subdir: str = "eod") -> int:
    """Download missing histories; returns how many calls were spent."""
    todo = [c for c in codes if not _bars_file(c, subdir).exists()]
    _bars_file("x", subdir).parent.mkdir(parents=True, exist_ok=True)

    def one(code):
        data = _get(f"eod/{urllib.parse.quote(code)}.US", **{"from": start, "to": end, "period": "d"})
        _bars_file(code, subdir).write_text(json.dumps(data if isinstance(data, list) else []))

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, todo))
    return len(todo)


def load_bars(code: str, subdir: str = "eod") -> pd.DataFrame | None:
    f = _bars_file(code, subdir)
    if not f.exists():
        return None
    data = json.loads(f.read_text())
    if not isinstance(data, list) or not data or "date" not in data[0]:
        return None
    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.pop("date"))
    df = df.rename(columns={"adjusted_close": "adj"})
    df = df[(df["adj"] > 0) & (df["close"] > 0)]
    return df[["adj", "close", "volume"]].sort_index() if len(df) else None


# -- pure logic (unit-tested) -------------------------------------------------

SENTINEL = 999_999.0


def data_defect(df: pd.DataFrame, i: int, horizon: int = 95) -> str | None:
    """Why an entry at bar `i` cannot be trusted, or None."""
    if (df["adj"].iloc[i:i + horizon] >= SENTINEL).any():
        return "adj_close_sentinel"
    if float(df["volume"].iloc[i]) == 0:
        return "no_trade_on_entry_bar"
    return None


def clean_ticker(t) -> str:
    t = re.sub(r"^[A-Z]+:", "", str(t).upper())
    t = re.sub(r"[\"()]", "", t).strip()
    t = re.split(r"[\s,/]+", t)[0] if t else ""
    return t.replace(".", "-")


@dataclass(frozen=True)
class Listing:
    code: str
    exchange: str
    delisted: bool


def candidate_index(active, delisted) -> dict[str, list[Listing]]:
    idx: dict[str, list[Listing]] = {}
    for rows, dead in ((active, False), (delisted, True)):
        for r in rows:
            code = r.get("Code")
            if code:
                base = _OLD.sub("", code).upper()
                idx.setdefault(base, []).append(Listing(code, str(r.get("Exchange") or ""), dead))
    return idx


def choose_listing(frames: dict, fdate: pd.Timestamp):
    """frames: code -> DataFrame|None. Returns (status, code)."""
    hits = [c for c, df in frames.items()
            if df is not None and 1 <= df.index.searchsorted(fdate) < len(df)]
    if len(hits) == 1:
        return "priced", hits[0]
    return ("ambiguous" if hits else "no_bars_at_date"), None


def delisting_return(df: pd.DataFrame, exchange: str) -> tuple[str, float]:
    """Pre-declared Shumway assignment for a listing that stopped trading."""
    last_raw = float(df["close"].iloc[-1])
    adj = df["adj"]
    then = float(adj.iloc[max(0, len(adj) - 1 - DISTRESS_LOOKBACK)])
    distress = last_raw < DISTRESS_PRICE or float(adj.iloc[-1]) <= DISTRESS_DROP * then
    if not distress:
        return "non-distress", 0.0
    return "distress", DLRET_NYSE if exchange.upper() in NYSE_FAMILY else DLRET_OTHER


def horizon_returns(df: pd.DataFrame, cal: pd.DatetimeIndex, entry: pd.Timestamp,
                    horizons, dlret: float | None):
    """{h: (return, truncated)} on the calendar `cal`.

    dlret=None means the listing is still trading at the end of the data, so a
    horizon beyond its last bar is simply unavailable rather than a delisting.
    """
    i0 = cal.searchsorted(entry)
    if i0 >= len(cal):
        return {}
    p0 = float(df["adj"].loc[entry])
    last_date = df.index[-1]
    out = {}
    for h in horizons:
        if i0 + h >= len(cal):
            continue
        exit_date = cal[i0 + h]
        if exit_date <= last_date:
            j = df.index.searchsorted(exit_date, side="right") - 1
            out[h] = (float(df["adj"].iloc[j]) / p0 - 1.0, False)
        elif dlret is not None:
            out[h] = ((float(df["adj"].iloc[-1]) / p0) * (1.0 + dlret) - 1.0, True)
    return out


def bench_returns(series: pd.Series, entry: pd.Timestamp, cal: pd.DatetimeIndex, horizons):
    i0 = cal.searchsorted(entry)
    s = series.reindex(cal).ffill()
    out = {}
    for h in horizons:
        if i0 + h < len(cal) and s.iloc[i0] > 0:
            out[h] = float(s.iloc[i0 + h] / s.iloc[i0] - 1.0)
    return out


# -- original-run reproduction (which events the 2026-06 verdict priced) -----

def originally_priced(ticker: str, fdate: pd.Timestamp, maxh: int = 90) -> bool:
    f = Path.home() / ".price_cache" / f"{ticker.upper().replace('/', '_').replace('.', '_')}.json"
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return False
    if not d.get("ok") or not d.get("data"):
        return False
    idx = pd.DatetimeIndex(pd.to_datetime([r[0] for r in d["data"]])).sort_values()
    pos = idx.searchsorted(fdate)
    return 1 <= pos < len(idx) - maxh - 1


# -- build -------------------------------------------------------------------

def build(dl_override: float | None = None, quiet: bool = False):
    """Price every sampled event. dl_override replaces the Shumway rule with
    one delisting return for every truncated event (the sensitivity grid)."""
    raw = s2.discover_buys_bulk(iv.QUARTERS, max_events=2000, seed=7)
    events, status = price_events(raw, dl_override=dl_override, quiet=quiet)
    return events, raw, status


def entry_index(df: pd.DataFrame, fdate: pd.Timestamp, lag: int = 0) -> int | None:
    """Bar position of the entry: the first bar on/after the filing date, plus
    `lag` bars. lag=0 is the original rule. It can buy at the close of a day
    whose Form 4 only went public after that close (EDGAR dates Forms 3/4/5
    filed up to 10pm with that day's date), so lag=1, the next session's
    close, is the version a trader working from daily bars could actually do.
    None if that bar does not exist."""
    i = int(df.index.searchsorted(fdate)) + lag
    return i if i < len(df) else None


def price_events(raw, dl_override: float | None = None, quiet: bool = False,
                 start: str = FROM, end: str = TO, subdir: str = "eod",
                 entry_lag: int = 0):
    """Price raw discover_buys_bulk events from EODHD bars fetched over
    [start, end] (cached under `subdir`). Returns (events, status frame).
    entry_lag: see entry_index."""
    active, dead = symbol_lists()
    cidx = candidate_index(active, dead)
    keys = {clean_ticker(e["ticker"]) for e in raw}
    codes = sorted({l.code for k in keys for l in cidx.get(k, [])} | set(BENCH))
    spent = fetch_bars(codes, start=start, end=end, subdir=subdir)
    if not quiet:
        print(f"# EODHD: {len(codes)} listings ({spent} downloaded now, rest cached)")
    frames = {c: load_bars(c, subdir) for c in codes}
    cal = frames["SPY"].index
    bench = {b: frames[b]["adj"] for b in BENCH if frames.get(b) is not None}

    events, status = [], []
    for e in raw:
        k = clean_ticker(e["ticker"])
        fdate = pd.Timestamp(e["filing_date"])
        lst = {l.code: l for l in cidx.get(k, [])}
        st, code = ("not_listed", None) if not lst else choose_listing(
            {c: frames.get(c) for c in lst}, fdate)
        rec = {"ticker": e["ticker"], "filing_date": e["filing_date"], "status": st,
               "code": code, "orig": originally_priced(e["ticker"], fdate)}
        if code is None:
            status.append(rec)
            continue
        df, listing = frames[code], lst[code]
        i_entry = entry_index(df, fdate, entry_lag)
        if i_entry is None:
            rec["status"] = "no_horizon"
            status.append(rec)
            continue
        entry = df.index[i_entry]
        ended = df.index[-1] < cal[-1] - pd.Timedelta(days=10)
        dl_label, dl = ("trading", None)
        if ended:
            dl_label, dl = delisting_return(df, listing.exchange)
            if dl_override is not None:
                dl = dl_override
        hr = horizon_returns(df, cal, entry, iv.HORIZONS, dl)
        if not hr:
            rec["status"] = "no_horizon"
            status.append(rec)
            continue
        fwd = {h: r for h, (r, _) in hr.items()}
        bf_one = {b: bench_returns(s, entry, cal, iv.HORIZONS) for b, s in bench.items()}
        bf = {h: {b: bf_one[b][h] for b in bf_one if h in bf_one[b]} for h in iv.HORIZONS}
        sub = df.rename(columns={"adj": "Close", "volume": "Volume"})
        cost = cm.quote(cm.adv_usd(sub, as_of=entry), float(df["close"].loc[entry]))
        ev = iv.Ev(e["ticker"], fdate, e["value"], e["is_ceo_cfo"], e.get("distinct_recent", 1),
                   fwd, bf, {}, cost, (fdate.year, fdate.month))
        ev.orig = rec["orig"]
        ev.truncated = {h for h, (_, t) in hr.items() if t}
        ev.dl_label = dl_label
        ev.defect = data_defect(df, i_entry)
        rec["defect"] = ev.defect
        ev.adj_entry_reject = cm.quote(cost.adv_usd if cost.adv_usd == cost.adv_usd else None,
                                       float(df["adj"].loc[entry])).reject
        events.append(ev)
        rec["dl_label"] = dl_label
        status.append(rec)
    return events, pd.DataFrame(status)


# -- report ------------------------------------------------------------------

def _line(evs, h, mode="liquidity"):
    c = iv._cell(evs, h, mode)
    if not c:
        return "n=0"
    return (f"n={c['n']:>4}  net SPY-excess {c['net_spy']:>+7.2%}  p={c['p']:.3f}  "
            f"CI>0={'y' if c['ci_low'] > 0 else 'n'}  hit {c['hit']:.0%}")


def report(events, raw, status: pd.DataFrame) -> str:
    L = ["=" * 100, "COVERAGE (EODHD, all 2,000 events from one source)"]
    vc = status["status"].value_counts()
    for k, v in vc.items():
        L.append(f"  {k:<18} {v:>5}")
    orig = sum(e.orig for e in events)
    L.append(f"  priced now {len(events)} = {orig} the 2026-06 run also priced + "
             f"{len(events) - orig} newly priced")
    amb_orig = int(((status.status == "ambiguous") & status.orig).sum())
    L.append(f"  ambiguous events the 2026-06 run DID price (possibly as the wrong company): {amb_orig}")
    for h in (10, 40, 90):
        n_tr = sum(h in e.truncated for e in events)
        L.append(f"  @{h:>2}d: {n_tr} events exit early through a delisting")
    labels = pd.Series([e.dl_label for e in events if e.truncated]).value_counts()
    L.append(f"  delisting classes among those: {dict(labels)}")

    L.append("\n" + "=" * 100)
    L.append("VALIDATION — same events the 2026-06 run priced, re-priced by EODHD (any buy):")
    old = [e for e in events if e.orig]
    for h in (10, 40, 90):
        L.append(f"  @{h:>2}d flat-20bp {_line(old, h, 'flat')}")
    L.append("  (2026-06 reference @10d: +2.62% flat-20bp, +0.46% ADV-liquidity, -0.21% pessimistic)")

    L.append("\n" + "=" * 100)
    L.append("THE NEWLY PRICED EVENTS ALONE (what the old run could not see), any buy:")
    new = [e for e in events if not e.orig]
    for h in (10, 40, 90):
        L.append(f"  @{h:>2}d gross {_line(new, h, 'flat')}")

    L.append("\n" + "=" * 100)
    L.append("FULL SAMPLE — the verdict tables (Shumway delisting rule):")
    L.append(iv.report(events, len(raw) - len(events), raw))

    L.append("\n" + "=" * 100)
    L.append("DATA-QUALITY SCREEN (added after the first run; see module doc):")
    defects = pd.Series([e.defect for e in events if e.defect]).value_counts()
    L.append(f"  dropped: {dict(defects)}")
    clean = [e for e in events if not e.defect]
    for h in (10, 40, 90):
        L.append(f"  clean @{h:>2}d  flat {_line(clean, h, 'flat')}")
        L.append(f"            liquidity {_line(clean, h)}")
    trad = [e for e in clean if not e.cost.reject]
    L.append(f"\nTRADABLE ONLY (clean, ADV >= $1M and raw price >= $1), liquidity costs, n={len(trad)}:")
    for vname, filt in iv.VARIATIONS.items():
        sub_ = [e for e in trad if filt(e)]
        for h in iv.HORIZONS:
            c = iv._cell(sub_, h, "liquidity")
            if c:
                bonf = "  Bonferroni PASS" if c["p"] <= iv.BONF and c["ci_low"] > 0 else ""
                L.append(f"  {vname:<14} @{h:>2}d {_line(sub_, h)}{bonf}")

    rej_raw = sum(e.cost.reject for e in events)
    rej_adj = sum(e.adj_entry_reject for e in events)
    L.append(f"\nPenny/microcap rejects: {rej_raw} using RAW entry price vs {rej_adj} "
             f"if the floor were applied to ADJUSTED price (the original method)")
    return "\n".join(L)


def sensitivity() -> str:
    L = ["\n" + "=" * 100, "DELISTING-RETURN SENSITIVITY (all early exits get the same return), any buy:"]
    for dl in DLRET_GRID:
        evs, _, _ = build(dl_override=dl, quiet=True)
        for h in (10, 40, 90):
            L.append(f"  DLRET {dl:>+5.0%} @{h:>2}d  {_line(evs, h)}")
    return "\n".join(L)


def main() -> int:
    events, raw, status = build()
    print(report(events, raw, status))
    print(sensitivity())
    out = Path.home() / ".insider_verdict_eodhd.csv"
    status.to_csv(out, index=False)
    print(f"\nper-event status -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
