"""
Insider-edge FINAL VERDICT engine.

The survivorship-free study (insider_edge_study2) showed a strong SPY-excess on
the PRICED subset — but that number is SPY-only, flat-cost, and excludes 38% of
events. This module applies the three adjustments that actually decide whether
insider buying is alpha or an artifact, reusing the cached events + prices (no
re-running the slow study):

  (A) FACTOR/SIZE benchmarks — excess vs SPY/QQQ/IWM/IWN(small-value)/sector, to
      answer "insider alpha, or small-cap/value beta?"  (benchmark_attribution)
  (B) LIQUIDITY-AWARE COSTS — ADV-bucket round-trip cost per name, vs the flat
      20bp, since insider buys cluster in micro/small-caps.  (cost_model)
  (C) UNPRICEABLE SCENARIO GRID — the 38% of events we can't price are
      disproportionately delisted/failed names; assign them a range of severe
      negative excess and see if the pooled edge survives.

Everything reconstructs DETERMINISTICALLY (same seed) from cache. No new network
beyond a handful of benchmark/sector ETF history pulls (also cached).

Pre-declared, NOT tuned after seeing results:
  horizons 5/10/20/40/60/90 trading days; entry = bar AFTER the filing date;
  variations = any / CEO-CFO / large(>=$100k) / cluster(>=2 insiders <=45d);
  benchmarks SPY/QQQ/IWM/IWN/sector; costs flat-20bp / ADV-liquidity / pessimistic;
  unpriceable penalties 0 / -25% / -50% / -75% / -100%.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import insider_edge_study2 as s2
import insider_signal as ins
import benchmark_attribution as ba
import cost_model as cm
import edge_stats
import price_source as ps
import sector_resolver as sr

QUARTERS = s2.parse_quarters("2016Q1:2022Q4")
HORIZONS = (5, 10, 20, 40, 60, 90)
BENCHMARKS = ("SPY", "QQQ", "IWM", "IWN")     # IWN = Russell 2000 Value (size+value)
LARGE_USD = 100_000
N_CELLS = 4 * len(HORIZONS)                    # for Bonferroni (24)
BONF = 0.05 / N_CELLS


@dataclass
class Ev:
    ticker: str
    fdate: pd.Timestamp
    value: float
    is_ceo_cfo: bool
    distinct_recent: int
    fwd: dict                                  # horizon -> asset fwd return
    bench_fwd: dict                            # horizon -> {bench -> fwd return}
    sector_fwd: dict                           # horizon -> sector ETF fwd return
    cost: cm.CostQuote
    month: tuple = field(default=())


def _load_benchmarks():
    out = {}
    for b in BENCHMARKS:
        df = ps.get_history(b, years=11)
        out[b] = df["Close"] if df is not None else None
    return out


def build_events(with_sectors: bool = False):
    """Reconstruct the exact sampled events (deterministic) and re-price them from
    cache against the asset and all benchmarks; attach ADV cost. Sector-ETF
    benchmarking is OPT-IN (with_sectors=True) because resolving ~860 tickers via
    yfinance is slow and the IWN/IWM factor benchmarks are the decisive ones."""
    raw = s2.discover_buys_bulk(QUARTERS, max_events=2000, seed=7)   # cache → instant
    bench = _load_benchmarks()
    maxh = max(HORIZONS)
    tickers = sorted({e["ticker"] for e in raw})
    hist = {t: ps.get_history(t, years=11) for t in tickers}
    sec_etf = sr.resolve_many(tickers) if with_sectors else {}      # ticker -> sector ETF
    sec_hist = {}
    for etf in {v for v in sec_etf.values() if v}:
        d = ps.get_history(etf, years=11)
        if d is not None:
            sec_hist[etf] = d["Close"]

    events, n_unpriced = [], 0
    for e in raw:
        df = hist.get(e["ticker"])
        if df is None:
            n_unpriced += 1
            continue
        idx = df.index
        fdate = pd.Timestamp(e["filing_date"])
        pos = idx.searchsorted(fdate)                              # ENTER next bar after filing
        if pos < 1 or pos >= len(idx) - maxh - 1:
            n_unpriced += 1
            continue
        c = df["Close"]
        if c.iloc[pos] <= 0:
            n_unpriced += 1
            continue
        fwd = {h: float(c.iloc[pos + h] / c.iloc[pos] - 1) for h in HORIZONS}
        bf = {}
        for h in HORIZONS:
            bf[h] = {}
            for b, s in bench.items():
                if s is None:
                    continue
                al = s.reindex(idx).ffill()
                if pos + h < len(al) and al.iloc[pos] > 0 and al.iloc[pos] == al.iloc[pos]:
                    bf[h][b] = float(al.iloc[pos + h] / al.iloc[pos] - 1)
        etf = sec_etf.get(e["ticker"])
        sfwd = {}
        if etf and etf in sec_hist:
            al = sec_hist[etf].reindex(idx).ffill()
            for h in HORIZONS:
                if pos + h < len(al) and al.iloc[pos] > 0 and al.iloc[pos] == al.iloc[pos]:
                    sfwd[h] = float(al.iloc[pos + h] / al.iloc[pos] - 1)
        adv = cm.adv_usd(df, as_of=fdate)
        cost = cm.quote(adv, float(c.iloc[pos]))
        events.append(Ev(e["ticker"], fdate, e["value"], e["is_ceo_cfo"],
                         e.get("distinct_recent", 1), fwd, bf, sfwd, cost,
                         (fdate.year, fdate.month)))
    return events, n_unpriced, raw


# variation filters (pre-declared) -------------------------------------------- #
VARIATIONS = {
    "any buy": lambda e: True,
    "CEO/CFO": lambda e: e.is_ceo_cfo,
    "large >=$100k": lambda e: e.value >= LARGE_USD,
    "cluster >=2": lambda e: e.distinct_recent >= 2,
}


def _cell(evs, h, cost_mode):
    """One (variation, horizon) cell: SPY-excess after the chosen cost mode, plus
    excess vs every benchmark, plus the cluster-bootstrap on the net SPY-excess."""
    rows = [e for e in evs if h in e.fwd and "SPY" in e.bench_fwd[h]]
    if not rows:
        return None
    cost = {"flat": lambda e: cm.FLAT_COST,
            "liquidity": lambda e: e.cost.round_trip,
            "pessimistic": lambda e: e.cost.pessimistic}[cost_mode]
    net_spy = [e.fwd[h] - e.bench_fwd[h]["SPY"] - cost(e) for e in rows]
    clusters = [e.month for e in rows]
    boot = edge_stats.cluster_bootstrap(net_spy, clusters)
    # benchmark excesses (GROSS — benchmark choice, not cost, is the question here)
    bx = {}
    for b in BENCHMARKS:
        vals = [e.fwd[h] - e.bench_fwd[h][b] for e in rows if b in e.bench_fwd[h]]
        bx[b] = float(np.mean(vals)) if vals else float("nan")
    sec = [e.fwd[h] - e.sector_fwd[h] for e in rows if h in e.sector_fwd]
    bx["sector"] = float(np.mean(sec)) if sec else float("nan")
    return {"n": len(rows), "net_spy": float(np.mean(net_spy)),
            "p": boot["p_gt0"], "ci_low": boot["ci_low"], "clusters": boot["n_clusters"],
            "hit": float(np.mean([x > 0 for x in net_spy])),
            "bench": bx, "factor_warn": ba.factor_warning(
                {"SPY": bx["SPY"], "IWN": bx["IWN"], "IWM": bx["IWM"]})}


def report(events, n_unpriced, raw):
    n_priced = len(events)
    n_total = len(raw)
    gap = (n_total - n_priced) / n_total
    L = [f"INSIDER VERDICT — {n_priced} priced / {n_total} events "
         f"(unpriceable gap {gap:.0%}); horizons {HORIZONS}; Bonferroni α={BONF:.4f}",
         "=" * 100]

    # (A)+(B) benchmark + cost table, per variation/horizon
    for vname, filt in VARIATIONS.items():
        evs = [e for e in events if filt(e)]
        L.append(f"\n[{vname}]  n≈{len(evs)}")
        L.append(f"  {'H':>3} {'netSPY_liq':>10} {'p':>5} {'CI>0':>5} "
                 f"{'xSPY':>7} {'xQQQ':>7} {'xIWM':>7} {'xIWN':>7} {'xSec':>7} "
                 f"{'Bonf':>5} {'factor?':>7}")
        for h in HORIZONS:
            c = _cell(evs, h, "liquidity")
            if not c:
                continue
            b = c["bench"]
            bonf = "✓" if (c["p"] <= BONF and c["ci_low"] > 0) else ""
            fw = "FLAG" if c["factor_warn"] else ""
            L.append(f"  {h:>3} {c['net_spy']:>+9.2%} {c['p']:>5.2f} "
                     f"{'y' if c['ci_low']>0 else 'n':>5} "
                     f"{b['SPY']:>+6.1%} {b['QQQ']:>+6.1%} {b['IWM']:>+6.1%} "
                     f"{b['IWN']:>+6.1%} {b['sector']:>+6.1%} {bonf:>5} {fw:>7}")

    # cost-mode comparison on the headline cell (any buy @10d)
    L.append("\n" + "-" * 100)
    L.append("COST SENSITIVITY (any buy @10d, SPY-excess):")
    anyb = [e for e in events if VARIATIONS["any buy"](e)]
    for mode in ("flat", "liquidity", "pessimistic"):
        c = _cell(anyb, 10, mode)
        L.append(f"  {mode:>11}: net SPY-excess {c['net_spy']:>+.2%}  p={c['p']:.2f}")
    rej = sum(1 for e in anyb if e.cost.reject)
    L.append(f"  microcap/penny REJECTS among priced 'any buy': {rej}/{len(anyb)} "
             f"({rej/len(anyb):.0%}) — these are untradeable for a retail book")

    # (C) unpriceable scenario grid on any-buy @10d (pooled priced + unpriceable)
    L.append("\n" + "-" * 100)
    L.append("UNPRICEABLE SCENARIO GRID (any buy @10d; pooled priced + the "
             f"{n_total-n_priced} unpriced):")
    priced_gross = [e.fwd[10] - e.bench_fwd[10]["SPY"] for e in anyb
                    if 10 in e.fwd and "SPY" in e.bench_fwd[10]]
    np_count = n_total - n_priced
    base = sum(priced_gross)
    for pen in (0.0, -0.25, -0.50, -0.75, -1.00):
        pooled_mean = (base + np_count * pen) / (len(priced_gross) + np_count)
        L.append(f"  unpriceable assigned {pen:>+5.0%} excess → pooled mean "
                 f"{pooled_mean:>+.2%}" + ("   <-- EDGE GONE" if pooled_mean <= 0 else ""))
    L.append("  (neutral truth: we do NOT know the unpriced names' sign; "
             "acquisitions are +, bankruptcies are -100%.)")
    return "\n".join(L)


def main() -> int:
    with_sectors = "--sectors" in sys.argv
    print("# reconstructing cached events + benchmarks (deterministic, seed=7)...")
    events, n_unpriced, raw = build_events(with_sectors=with_sectors)
    print(report(events, n_unpriced, raw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
