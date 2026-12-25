"""
Estimate-revision-momentum study — tests whether AlphaVantage's EARNINGS_ESTIMATES
data predicts forward excess return, through the same honesty gauntlet as
pead_study.py (cluster-bootstrap, OOS calendar-half split, after-cost).

THE CAVEAT (read this before trusting a result here): AlphaVantage's
`eps_estimate_average_{7,30,60,90}_days_ago` and `eps_estimate_revision_up/down_
trailing_{7,30}_days` fields are pulled TODAY, but are attached to each
historical fiscal quarter's own row. That LOOKS like real point-in-time revision
history (a materially stronger claim than earnings_revision_engine.py's
current-snapshot-only signal, or pead_study.py's price-reaction proxy) -- but it
has NOT been independently verified against AlphaVantage's own documentation or
a second source, and could plausibly be a survivorship-flattered replay rather
than genuinely time-stamped data. Treat a passing result as a real LEAD to
verify further (e.g. cross-check one ticker's trajectory against an archived
snapshot), not a proven point-in-time edge, until that's confirmed.

Reuses: pead_study._earnings_dates (real report dates, cached), swing_backtest.
_download/_frame (prices), edge_stats.cluster_bootstrap/is_robust (same
statistical gauntlet as every other study in this project).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import swing_backtest as bt
import pead_study as ps
import edge_stats

CACHE = Path.home() / ".revision_estimates_cache"
AV_URL = "https://www.alphavantage.co/query"
HORIZONS = (5, 10, 20, 40)
COST = 0.0020                     # round-trip cost+slippage for tradability check
MAX_REPORT_LAG_DAYS = 75          # a fiscal quarter's report should follow period-end within this


def fetch_estimates(ticker: str, api_key: str | None = None,
                    fresh: bool = False) -> list[dict] | None:
    """Pull AlphaVantage EARNINGS_ESTIMATES for `ticker`, disk-cached (never
    re-spend a call on a ticker already fetched -- the key's rate limit/tier is
    unverified). Returns the raw `estimates` list, or None on failure/no key."""
    CACHE.mkdir(exist_ok=True)
    cf = CACHE / f"{ticker}.json"
    if cf.exists() and not fresh:
        try:
            return json.loads(cf.read_text())
        except Exception:
            pass
    api_key = api_key or os.environ.get("ALPHAVANTAGE_API_KEY")
    if not api_key:
        return None
    try:
        r = requests.get(AV_URL, params={"function": "EARNINGS_ESTIMATES",
                                         "symbol": ticker, "apikey": api_key},
                         timeout=15)
        data = r.json()
        estimates = data.get("estimates")
        if not estimates:
            return None
        cf.write_text(json.dumps(estimates))
        return estimates
    except Exception:
        return None


def _quarterly_rows(estimates: list[dict]) -> list[dict]:
    return [e for e in estimates if e.get("horizon") == "fiscal quarter"]


def revision_signal(row: dict) -> dict | None:
    """Pure: net trailing-30d revision count + % move in the estimate from
    90-days-ago to current, for one fiscal-quarter row. None if unusable."""
    try:
        up = float(row.get("eps_estimate_revision_up_trailing_30_days") or 0)
        down = float(row.get("eps_estimate_revision_down_trailing_30_days") or 0)
        cur = row.get("eps_estimate_average")
        ago90 = row.get("eps_estimate_average_90_days_ago")
        if cur is None or ago90 is None:
            return None
        cur, ago90 = float(cur), float(ago90)
        if ago90 == 0:
            return None
        pct_move = (cur - ago90) / abs(ago90)
    except (TypeError, ValueError):
        return None
    return {"net_revisions": up - down, "total_revisions": up + down, "pct_move": pct_move}


@dataclass
class RevisionEvent:
    ticker: str
    period_end: pd.Timestamp
    report_date: pd.Timestamp
    net_revisions: float
    pct_move: float
    fwd: dict
    spy_fwd: dict


def gather_events(syms, api_key: str | None = None, years: int = 8,
                  fresh: bool = False) -> list[RevisionEvent]:
    """For each ticker: pull estimates + real report dates, match each fiscal
    quarter's revision signal to the first real report date that follows its
    period-end (the date the signal would plausibly have been observable), then
    measure forward excess return vs SPY from THAT report's close -- identical
    no-look-ahead entry rule to pead_study.gather_events, so results are directly
    comparable."""
    raw = bt._download(sorted(set(syms) | {"SPY"}), years=years)
    spyf = bt._frame(raw, "SPY")
    if spyf is None:
        return []
    spy = spyf["Close"]
    events: list[RevisionEvent] = []
    for s in syms:
        df = bt._frame(raw, s)
        estimates = fetch_estimates(s, api_key=api_key, fresh=fresh)
        ed = ps._earnings_dates(s, fresh=fresh)
        if df is None or not estimates or ed is None:
            continue
        c = df["Close"]
        idx = df.index
        spy_al = spy.reindex(idx).ffill()
        maxh = max(HORIZONS)
        reported = sorted(d for d, row in ed.iterrows() if not pd.isna(row.get("reported")))
        for row in _quarterly_rows(estimates):
            sig = revision_signal(row)
            if sig is None:
                continue
            try:
                period_end = pd.Timestamp(row["date"])
            except Exception:
                continue
            cand = [d for d in reported
                   if d >= period_end and (d - period_end).days <= MAX_REPORT_LAG_DAYS]
            if not cand:
                continue
            report_date = min(cand)
            pos = idx.searchsorted(report_date)
            if pos < 21 or pos >= len(idx) - maxh - 1:
                continue
            fwd = {h: float(c.iloc[pos + h] / c.iloc[pos] - 1) for h in HORIZONS}
            sfwd = {h: float(spy_al.iloc[pos + h] / spy_al.iloc[pos] - 1) for h in HORIZONS}
            events.append(RevisionEvent(s, period_end, idx[pos], sig["net_revisions"],
                                        sig["pct_move"], fwd, sfwd))
    return events


# --- pre-declared hypothesis filters (callable(RevisionEvent) -> bool) ------- #
def _all(e): return True
def _any_up(e): return e.net_revisions > 0
def _strong_up(e): return e.net_revisions >= 3 or e.pct_move > 0.02
def _any_down(e): return e.net_revisions < 0
def _strong_down(e): return e.net_revisions <= -3 or e.pct_move < -0.02

VARIATIONS = {
    "all events (baseline)": _all,
    "any net-up revisions": _any_up,
    "strong net-up (>=3 or est +2%)": _strong_up,
    "any net-down revisions": _any_down,
    "strong net-down (<=-3 or est -2%)": _strong_down,
}


def _stats(excess: list[float]) -> dict:
    a = np.array([x for x in excess if x == x])
    n = len(a)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "after_cost": float("nan"), "hit": float("nan")}
    mean = float(a.mean())
    return {"n": n, "mean": mean, "after_cost": mean - COST, "hit": float((a > 0).mean())}


def run_study(events: list[RevisionEvent]) -> dict:
    """For each variation x horizon: mean EXCESS return vs SPY, cluster-bootstrap
    significance, after-cost, plus an out-of-sample calendar-half split."""
    if not events:
        return {}
    dates = sorted(e.report_date for e in events)
    mid = dates[len(dates) // 2]
    res = {}
    for vname, filt in VARIATIONS.items():
        sel = [e for e in events if filt(e)]
        res[vname] = {}
        for h in HORIZONS:
            exc = [e.fwd[h] - e.spy_fwd[h] for e in sel]
            clusters = [(e.report_date.year, e.report_date.month) for e in sel]
            full = _stats(exc)
            full["boot"] = edge_stats.cluster_bootstrap(exc, clusters)
            h1 = _stats([e.fwd[h] - e.spy_fwd[h] for e in sel if e.report_date < mid])
            h2 = _stats([e.fwd[h] - e.spy_fwd[h] for e in sel if e.report_date >= mid])
            full["h1_mean"], full["h2_mean"] = h1["mean"], h2["mean"]
            res[vname][h] = full
    return res


def format_study(res: dict, n_events: int) -> str:
    L = [f"  REVISION-MOMENTUM study — {n_events} fiscal-quarter events "
         f"(AlphaVantage EARNINGS_ESTIMATES)",
         "  ⚠ point-in-time-ness of the underlying data is UNVERIFIED — see module docstring.",
         f"  EXCESS return vs SPY from report-day close; after-cost subtracts "
         f"{COST*1e4:.0f}bp round trip.",
         f"  {'variation':<32}{'H':>4}{'n':>6}{'aftCost':>8}{'hit':>6}"
         f"{'pBoot':>7}{'clus':>5}{'H1':>7}{'H2':>7}"]
    L.append("  " + "-" * 88)
    for vname, byh in res.items():
        for h in HORIZONS:
            s = byh[h]
            if s["n"] == 0:
                continue
            b = s["boot"]
            robust = "✓" if (edge_stats.is_robust(b, s["after_cost"])
                             and s["h1_mean"] > 0 and s["h2_mean"] > 0) else ""
            L.append(f"  {vname:<32}{h:>4}{s['n']:>6}{s['after_cost']:>+7.2%}"
                     f"{s['hit']:>5.0%}{b['p_gt0']:>7.2f}{b['n_clusters']:>5}"
                     f"{s['h1_mean']:>+6.2%}{s['h2_mean']:>+6.2%}  {robust}")
    L.append("  " + "-" * 88)
    L.append("  ✓ = after-cost>0, BOTH halves>0, cluster-bootstrap p<=0.05, CI>0, "
             ">=8 independent clusters. pBoot = cluster-bootstrap p(mean<=0).")
    return "\n".join(L)


def main() -> int:
    fresh = "--fresh" in sys.argv
    syms = [a for a in sys.argv[1:] if not a.startswith("--")] or bt.NEUTRAL_UNIVERSE
    print(f"# gathering revision events for {len(syms)} names...")
    events = gather_events(syms, fresh=fresh)
    res = run_study(events)
    print(format_study(res, len(events)))
    try:
        import final_exam_backtest as fe
        cells = [(v, h, s) for v, byh in res.items() for h, s in byh.items() if s["n"]]
        best = max(cells, key=lambda c: c[2]["after_cost"]) if cells else None
        if best:
            v, h, s = best
            b = s["boot"]
            fe.append_ledger({
                "ts": pd.Timestamp.now().isoformat(),
                "hypothesis_id": "revision_momentum_av_estimates",
                "hypothesis_name": f"BEST: {v} @ {h}d",
                "cells_tested": len(cells),
                "n": s["n"], "n_clusters": b["n_clusters"],
                "excess_after_cost": s["after_cost"], "p_bootstrap": b["p_gt0"],
                "ci_low": b["ci_low"], "h1": s["h1_mean"], "h2": s["h2_mean"],
                "passed_final_exam": bool(edge_stats.is_robust(b, s["after_cost"])
                                          and s["h1_mean"] > 0 and s["h2_mean"] > 0),
                "adopted": False,
                "notes": f"Revision-momentum study via AV EARNINGS_ESTIMATES; "
                        f"point-in-time-ness UNVERIFIED; {len(cells)} cells tested "
                        "(discount significance accordingly)"})
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
