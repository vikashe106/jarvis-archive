"""
Insider-buying edge study — a REAL point-in-time backtest (free SEC data).

This is the most plausible free-data edge. We use the FILING date (public
availability), not the transaction date, enter the next trading day, and measure
forward EXCESS return vs SPY over several horizons. No stops here — we are
measuring the INFORMATION content of an open-market insider purchase, the honest
first question ("does it predict?") before any trade engineering.

Pre-declared variations only (no threshold tuning until one looks good):
  any open-market buy / CEO-CFO buy / large (>=$100k) / cluster (>=2 insiders <=45d).
Horizons: 10/20/40/60/90 trading days.

Honest caveats surfaced: sample is whatever EDGAR's recent-filings window yields
for the chosen universe (insider BUYS are rare, esp. in large caps); buys cluster
in time (market bottoms) so the naive t overstates significance; universe is
survivorship-capped. If the sample is too small, we SAY SO rather than conclude.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

import insider_signal as ins
import swing_backtest as bt
import edge_stats

COST = 0.0020
HORIZONS = (10, 20, 40, 60, 90)
LARGE_USD = 100_000
# Insider-buy-PRONE universe: open-market purchases cluster in financials (bank
# directors buy routinely), energy, and beaten-down value — NOT high-growth tech
# (where insiders only sell/receive grants). This tilt is to maximize the BUY
# sample; it is itself a (mild) selection choice, noted in the writeup.
DEFAULT_UNIVERSE = [
    # regional/large banks + financials (heavy director buying)
    "KEY", "RF", "HBAN", "CFG", "ZION", "CMA", "FITB", "ALLY", "SOFI", "SCHW",
    # energy
    "OXY", "DVN", "APA", "KMI", "ET",
    # beaten-down value / industrials / pharma
    "F", "GM", "INTC", "PYPL", "WBA", "PARA", "BMY", "PFE",
    # small/mid growth that have shown buying
    "UPST", "AFRM", "RKLB", "OPEN"]


@dataclass
class BuyEvent:
    ticker: str
    filing_date: pd.Timestamp
    value: float
    is_ceo_cfo: bool
    distinct_recent: int          # distinct insiders buying within +-45d (for cluster)
    fwd: dict
    spy_fwd: dict


def gather_buys(syms, lookback_days: int = 1825, cap: int = 90) -> list[BuyEvent]:
    raw = bt._download(sorted(set(syms) | {"SPY"}), years=max(2, lookback_days // 365 + 1))
    spyf = bt._frame(raw, "SPY")
    if spyf is None:
        return []
    spy = spyf["Close"]
    events = []
    maxh = max(HORIZONS)
    for s in syms:
        cik = ins.ticker_to_cik(s)
        df = bt._frame(raw, s)
        if cik is None or df is None:
            continue
        accs = ins._recent_form4_accessions(cik, lookback_days, cap)
        # collect this name's open-market buys with filing dates
        name_buys = []
        for acc, fdate in accs:
            for t in ins._cached_parse(cik, acc):
                if t.open_market_buy and t.value >= ins.MIN_MEANINGFUL_USD:
                    name_buys.append((pd.Timestamp(fdate), t))
        if not name_buys:
            continue
        c = df["Close"]
        idx = df.index
        spy_al = spy.reindex(idx).ffill()
        for fdate, t in name_buys:
            pos = idx.searchsorted(fdate)        # enter NEXT bar after filing date
            if pos < 1 or pos >= len(idx) - maxh - 1:
                continue
            # cluster context: distinct insiders buying within +-45d of this filing
            distinct = len({u.owner for d2, u in name_buys
                            if abs((d2 - fdate).days) <= 45})
            fwd = {h: float(c.iloc[pos + h] / c.iloc[pos] - 1) for h in HORIZONS}
            sfwd = {h: float(spy_al.iloc[pos + h] / spy_al.iloc[pos] - 1) for h in HORIZONS}
            ti = (t.title or "").lower()
            events.append(BuyEvent(
                ticker=s, filing_date=fdate, value=t.value,
                is_ceo_cfo=any(k in ti for k in ("chief executive", "ceo",
                                                 "chief financial", "cfo", "president")),
                distinct_recent=distinct, fwd=fwd, spy_fwd=sfwd))
    return events


def _all(e): return True
def _ceo_cfo(e): return e.is_ceo_cfo
def _large(e): return e.value >= LARGE_USD
def _cluster(e): return e.distinct_recent >= 2

VARIATIONS = {
    "any open-market buy": _all,
    "CEO/CFO buy": _ceo_cfo,
    f"large buy (>=${LARGE_USD//1000}k)": _large,
    "cluster (>=2 insiders <=45d)": _cluster,
}


def _stats(excess, months):
    a = np.array([x for x in excess if x == x])
    n = len(a)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "t": float("nan"), "hit": float("nan"),
                "after_cost": float("nan"), "months": 0}
    mean = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "t": (mean / se) if se and se > 0 else float("nan"),
            "hit": float((a > 0).mean()), "after_cost": mean - COST, "months": months}


def run_study(events) -> dict:
    if not events:
        return {}
    dates = sorted(e.filing_date for e in events)
    mid = dates[len(dates) // 2]
    res = {}
    for vname, filt in VARIATIONS.items():
        sel = [e for e in events if filt(e)]
        res[vname] = {}
        for h in HORIZONS:
            exc = [e.fwd[h] - e.spy_fwd[h] for e in sel]
            clusters = [(e.filing_date.year, e.filing_date.month) for e in sel]
            full = _stats(exc, len(set(clusters)))
            full["boot"] = edge_stats.cluster_bootstrap(exc, clusters)
            full["h1_mean"] = _stats([e.fwd[h] - e.spy_fwd[h] for e in sel if e.filing_date < mid], 0)["mean"]
            full["h2_mean"] = _stats([e.fwd[h] - e.spy_fwd[h] for e in sel if e.filing_date >= mid], 0)["mean"]
            res[vname][h] = full
    return res


def format_study(res, n_events, n_names) -> str:
    L = [f"  INSIDER-BUYING edge study — {n_events} open-market buy events "
         f"across {n_names} names",
         f"  Forward EXCESS vs SPY from the bar AFTER the FILING date; after-cost "
         f"− {COST*1e4:.0f}bp.",
         f"  {'variation':<28}{'H':>4}{'n':>5}{'aftCost':>8}{'hit':>6}"
         f"{'pBoot':>7}{'clus':>5}{'H1':>7}{'H2':>7}"]
    L.append("  " + "-" * 86)
    for vname, byh in res.items():
        for h in HORIZONS:
            s = byh[h]
            if s["n"] == 0:
                continue
            b = s["boot"]
            robust = "✓" if (edge_stats.is_robust(b, s["after_cost"])
                             and s["h1_mean"] > 0 and s["h2_mean"] > 0) else ""
            L.append(f"  {vname:<28}{h:>4}{s['n']:>5}{s['after_cost']:>+7.2%}"
                     f"{s['hit']:>5.0%}{b['p_gt0']:>7.2f}{b['n_clusters']:>5}"
                     f"{s['h1_mean']:>+6.2%}{s['h2_mean']:>+6.2%}  {robust}")
    L.append("  " + "-" * 86)
    L.append("  ✓ = after-cost>0, BOTH halves>0, cluster-bootstrap p≤0.05, CI>0, "
             "≥8 independent clusters (months). pBoot = CLUSTER-bootstrap p(mean≤0); "
             "'clus' = distinct months = effective independent bets. Survivorship-capped.")
    return "\n".join(L)


def main() -> int:
    fresh = "--fresh" in sys.argv
    syms = [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT_UNIVERSE
    print(f"# fetching Form 4 history for {len(syms)} names (first run is slow; cached after)...")
    events = gather_buys(syms)
    res = run_study(events)
    if not events:
        print("  No open-market insider buys found in the window — "
              "cannot evaluate (try a longer lookback / different universe).")
        return 0
    print(format_study(res, len(events), len(syms)))
    # log EVERY run incl. underpowered, with multiple-testing count + cluster p
    try:
        import final_exam_backtest as fe
        cells = [(v, h, s) for v, byh in res.items() for h, s in byh.items() if s["n"]]
        best = max(cells, key=lambda c: c[2]["after_cost"]) if cells else None
        if best:
            v, h, s = best
            b = s["boot"]
            fe.append_ledger({
                "ts": pd.Timestamp.now().isoformat(),
                "hypothesis_id": "insider_open_market_buy",
                "hypothesis_name": f"BEST: {v} @ {h}d",
                "cells_tested": len(cells), "n": s["n"], "n_clusters": b["n_clusters"],
                "excess_after_cost": s["after_cost"], "p_bootstrap": b["p_gt0"],
                "ci_low": b["ci_low"], "h1": s["h1_mean"], "h2": s["h2_mean"],
                "passed_final_exam": bool(edge_stats.is_robust(b, s["after_cost"])
                                          and s["h1_mean"] > 0 and s["h2_mean"] > 0),
                "adopted": False,
                "notes": f"insider study; filing-date entry; survivorship-capped; "
                         f"{len(cells)} cells tested; {b['n_clusters']} independent clusters"})
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
