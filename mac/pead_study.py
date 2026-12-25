"""
Post-earnings drift study — a REAL, point-in-time backtest with free data.

Honest scope: free data gives the announcement date, the reported EPS, a
surprise%, and prices. It does NOT give point-in-time consensus estimates with
dispersion, so this is "price-REACTION drift," not textbook SUE-based PEAD. We
measure: conditioned on the post-announcement REACTION (and optionally the
surprise / volume / market trend), does the stock DRIFT in that direction over
the following weeks, in EXCESS of SPY, after costs?

No look-ahead: we enter at the event day's CLOSE (the reaction is fully
observable by then) and measure forward return from there. Events are clustered
in earnings season, so a naive t-stat overstates significance — we report the
number of distinct months as a crude effective-independent-bet count and split
results out-of-sample by calendar half.

Result may be: drift exists / only before costs / not significant / only in one
half. We do not force a positive answer.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import swing_backtest as bt
import edge_stats

CACHE = Path.home() / ".pead_cache"
COST = 0.0020                         # round-trip cost+slippage for tradability check
HORIZONS = (5, 10, 20, 40)


@dataclass
class Event:
    ticker: str
    date: pd.Timestamp
    reaction: float                  # event-day return (observable at close)
    surprise: float | None
    vol_ratio: float
    spy_up: bool                     # SPY > 200dma at event
    fwd: dict                        # horizon -> stock fwd return from event close
    spy_fwd: dict                    # horizon -> SPY fwd return


def _earnings_dates(ticker: str, fresh: bool = False):
    CACHE.mkdir(exist_ok=True)
    cf = CACHE / f"{ticker}.json"
    if cf.exists() and not fresh:
        try:
            d = json.loads(cf.read_text())
            return pd.DataFrame(d["rows"], index=pd.to_datetime(d["index"]))
        except Exception:
            pass
    try:
        import yfinance as yf
        ed = yf.Ticker(ticker).get_earnings_dates(limit=60)
        if ed is None or ed.empty:
            return None
        scol = next((c for c in ed.columns if "surprise" in c.lower()), None)
        rcol = next((c for c in ed.columns if "reported" in c.lower()), None)
        idx = ed.index
        idx = idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx
        out = pd.DataFrame({"surprise": (ed[scol].to_numpy() if scol else np.nan),
                            "reported": (ed[rcol].to_numpy() if rcol else np.nan)},
                           index=idx)
    except Exception:
        return None
    # cache best-effort; never let a serialization issue drop the result
    try:
        rows = [{"surprise": (None if pd.isna(r["surprise"]) else float(r["surprise"])),
                 "reported": (None if pd.isna(r["reported"]) else float(r["reported"]))}
                for r in out.to_dict("records")]
        cf.write_text(json.dumps({"index": [str(x) for x in out.index], "rows": rows}))
    except Exception:
        pass
    return out


def gather_events(syms, years: int = 8, fresh: bool = False) -> list[Event]:
    raw = bt._download(sorted(set(syms) | {"SPY"}), years=years)
    spyf = bt._frame(raw, "SPY")
    if spyf is None:
        return []
    spy = spyf["Close"]
    spy200 = spy.rolling(200).mean()
    events = []
    for s in syms:
        df = bt._frame(raw, s)
        ed = _earnings_dates(s, fresh=fresh)
        if df is None or ed is None:
            continue
        c, v = df["Close"], df.get("Volume", pd.Series(index=df.index, dtype=float))
        avgvol = v.rolling(20).mean()
        idx = df.index
        spy_al = spy.reindex(idx).ffill()
        spy200_al = spy200.reindex(idx).ffill()
        maxh = max(HORIZONS)
        for d, row in ed.iterrows():
            if pd.isna(row.get("reported")):
                continue
            pos = idx.searchsorted(pd.Timestamp(d))
            if pos < 21 or pos >= len(idx) - maxh - 1:
                continue
            reaction = float(c.iloc[pos] / c.iloc[pos - 1] - 1)
            vr = float(v.iloc[pos] / avgvol.iloc[pos]) if avgvol.iloc[pos] else np.nan
            fwd = {h: float(c.iloc[pos + h] / c.iloc[pos] - 1) for h in HORIZONS}
            sfwd = {h: float(spy_al.iloc[pos + h] / spy_al.iloc[pos] - 1) for h in HORIZONS}
            events.append(Event(
                ticker=s, date=idx[pos], reaction=reaction,
                surprise=(float(row["surprise"]) if not pd.isna(row.get("surprise")) else None),
                vol_ratio=vr,
                spy_up=bool(spy_al.iloc[pos] > spy200_al.iloc[pos]) if not np.isnan(spy200_al.iloc[pos]) else False,
                fwd=fwd, spy_fwd=sfwd))
    return events


# --- pre-declared hypothesis filters (callable(Event) -> bool) --------------- #
def _all(e): return True
def _pos_reaction(e): return e.reaction > 0.02
def _pos_surprise_reaction(e): return e.surprise is not None and e.surprise > 0 and e.reaction > 0.02
def _pos_reaction_volume(e): return e.reaction > 0.02 and (not np.isnan(e.vol_ratio)) and e.vol_ratio > 1.5
def _pos_reaction_uptrend(e): return e.reaction > 0.02 and e.spy_up
def _neg_reaction(e): return e.reaction < -0.02      # does bad news keep drifting down?

VARIATIONS = {
    "all events (baseline)": _all,
    "reaction > +2%": _pos_reaction,
    "surprise>0 & reaction>+2%": _pos_surprise_reaction,
    "reaction>+2% & volume>1.5x": _pos_reaction_volume,
    "reaction>+2% & SPY>200dma": _pos_reaction_uptrend,
    "reaction < -2% (drift down?)": _neg_reaction,
}


def _stats(excess: list[float], months: int) -> dict:
    a = np.array([x for x in excess if x == x])
    n = len(a)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "t": float("nan"),
                "hit": float("nan"), "after_cost": float("nan"), "eff_bets": 0}
    mean = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "t": (mean / se) if se and se > 0 else float("nan"),
            "hit": float((a > 0).mean()), "after_cost": mean - COST, "eff_bets": months}


def run_study(events: list[Event]) -> dict:
    """For each variation × horizon: mean EXCESS return vs SPY, t-stat, hit,
    after-cost, plus an out-of-sample calendar-half split."""
    if not events:
        return {}
    dates = sorted(e.date for e in events)
    mid = dates[len(dates) // 2]
    res = {}
    for vname, filt in VARIATIONS.items():
        sel = [e for e in events if filt(e)]
        res[vname] = {}
        for h in HORIZONS:
            exc = [e.fwd[h] - e.spy_fwd[h] for e in sel]
            clusters = [(e.date.year, e.date.month) for e in sel]
            months = len(set(clusters))
            full = _stats(exc, months)
            full["boot"] = edge_stats.cluster_bootstrap(exc, clusters)
            h1 = _stats([e.fwd[h] - e.spy_fwd[h] for e in sel if e.date < mid], 0)
            h2 = _stats([e.fwd[h] - e.spy_fwd[h] for e in sel if e.date >= mid], 0)
            full["h1_mean"], full["h2_mean"] = h1["mean"], h2["mean"]
            res[vname][h] = full
    return res


def format_study(res: dict, n_events: int) -> str:
    L = [f"  PEAD / price-reaction-drift study — {n_events} earnings events",
         f"  EXCESS return vs SPY from event-day close; after-cost subtracts "
         f"{COST*1e4:.0f}bp round trip.",
         f"  {'variation':<30}{'H':>4}{'n':>6}{'aftCost':>8}{'hit':>6}"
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
            L.append(f"  {vname:<30}{h:>4}{s['n']:>6}{s['after_cost']:>+7.2%}"
                     f"{s['hit']:>5.0%}{b['p_gt0']:>7.2f}{b['n_clusters']:>5}"
                     f"{s['h1_mean']:>+6.2%}{s['h2_mean']:>+6.2%}  {robust}")
    L.append("  " + "-" * 86)
    L.append("  ✓ = after-cost>0, BOTH halves>0, cluster-bootstrap p≤0.05, CI>0, "
             "≥8 independent clusters. pBoot = CLUSTER-bootstrap p(mean≤0) — honest "
             "vs the naive t; 'clus' = distinct months = effective independent bets.")
    return "\n".join(L)


def main() -> int:
    fresh = "--fresh" in sys.argv
    syms = [a for a in sys.argv[1:] if not a.startswith("--")] or bt.NEUTRAL_UNIVERSE
    print(f"# gathering earnings events for {len(syms)} names...")
    events = gather_events(syms, fresh=fresh)
    res = run_study(events)
    print(format_study(res, len(events)))
    # log EVERY run (incl. underpowered) with the multiple-testing count, so the
    # ledger shows how many cells were tried — not just a cherry-picked winner.
    try:
        import final_exam_backtest as fe
        cells = [(v, h, s) for v, byh in res.items() for h, s in byh.items() if s["n"]]
        best = max(cells, key=lambda c: c[2]["after_cost"]) if cells else None
        if best:
            v, h, s = best
            b = s["boot"]
            fe.append_ledger({
                "ts": pd.Timestamp.now().isoformat(),
                "hypothesis_id": "pead_price_reaction_drift",
                "hypothesis_name": f"BEST: {v} @ {h}d",
                "cells_tested": len(cells),                # multiple-testing visibility
                "n": s["n"], "n_clusters": b["n_clusters"],
                "excess_after_cost": s["after_cost"], "p_bootstrap": b["p_gt0"],
                "ci_low": b["ci_low"], "h1": s["h1_mean"], "h2": s["h2_mean"],
                "passed_final_exam": bool(edge_stats.is_robust(b, s["after_cost"])
                                          and s["h1_mean"] > 0 and s["h2_mean"] > 0),
                "adopted": False,
                "notes": f"PEAD study; survivorship-capped; {len(cells)} cells tested "
                         "(discount significance accordingly)"})
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
