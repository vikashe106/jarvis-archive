"""
Swing Setup Score calibration.

The full-score backtest found a positive broad edge but the 75+ bucket did NOT
clearly beat 65-74. This module diagnoses *why* and proposes — but never
silently applies — weight changes.

Method (no look-ahead; uses the same point-in-time backtest):
  - Score-bucket monotonicity: does higher score => higher forward expectancy?
  - Per-component usefulness: split trades into high/low halves by each
    component's value and compare mean forward return. A component that
    separates winners from losers is "useful"; one that doesn't is "noisy".
  - Outputs a SUGGESTED weight nudge (versioned to disk) only when evidence is
    strong AND the sample is large enough. Otherwise: "insufficient evidence".

Refuses to overfit: minimum sample sizes, no single-ticker tuning, suggestions
only. Run: python3 swing_calibration.py [--apply-suggestion]
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import swing_backtest as bt

MIN_TRADES = 150               # below this -> insufficient evidence
MIN_HALF = 40                  # per-half minimum for component test
USEFUL_MARGIN = 0.004          # 0.4%/trade separation to call a component useful
WEIGHTS_FILE = Path.home() / ".swing_score_weights.json"

BASE_WEIGHTS = {"market_regime": 15, "sector": 10, "momentum": 20,
                "rel_strength": 15, "volume": 10, "entry_quality": 10,
                "catalyst": 10, "risk_reward": 10}
# The backtest now scores via the SHARED live scorer, so its component keys ARE
# the live component names. sector / risk_reward / market_regime are now real
# (no longer hardcoded), so all of them are calibratable. catalyst stays a
# constant 0.5 historically (no point-in-time news), so it reports "insufficient"
# — honestly un-calibratable, not faked.
COMP_MAP = {k: k for k in BASE_WEIGHTS}


def _gather_trades(syms: list[str]) -> list[dict]:
    import swing_scanner as sc
    sec_etfs = {sc.SECTOR_FOR[s] for s in syms if s in sc.SECTOR_FOR}
    raw = bt._download(sorted(set(syms) | {"SPY"} | sec_etfs))
    spy = bt._frame(raw, "SPY")
    if spy is None:
        return []
    sec_close = {e: bt._frame(raw, e)["Close"]
                 for e in sec_etfs if bt._frame(raw, e) is not None}
    trades = []
    for s in syms:
        df = bt._frame(raw, s)
        if df is not None:
            sec = sec_close.get(sc.SECTOR_FOR.get(s))
            trades += bt.backtest_full_score(df, spy["Close"], sector_close=sec)
    return trades


def component_usefulness(trades: list[dict]) -> dict:
    """For each component, compare mean forward return of the high-value half
    vs the low-value half. Returns {component: {sep, verdict, n}}."""
    out = {}
    for bt_key, live_key in COMP_MAP.items():
        vals = np.array([t["comps"][bt_key] for t in trades])
        rets = np.array([t["ret"] for t in trades])
        med = np.median(vals)
        hi = rets[vals > med]; lo = rets[vals <= med]
        if len(hi) < MIN_HALF or len(lo) < MIN_HALF:
            out[live_key] = {"sep": np.nan, "verdict": "insufficient", "n": len(rets)}
            continue
        sep = float(hi.mean() - lo.mean())
        verdict = ("useful" if sep > USEFUL_MARGIN else
                   "noisy" if sep < -USEFUL_MARGIN else "weak")
        out[live_key] = {"sep": round(sep, 4), "verdict": verdict, "n": len(rets)}
    return out


def bucket_monotonicity(trades: list[dict]) -> dict:
    b75 = [t["ret"] for t in trades if t["score"] >= 75]
    b65 = [t["ret"] for t in trades if 65 <= t["score"] < 75]
    res = {"n_75plus": len(b75), "n_65_74": len(b65),
           "exp_75plus": float(np.mean(b75)) if b75 else np.nan,
           "exp_65_74": float(np.mean(b65)) if b65 else np.nan}
    res["monotonic"] = (len(b75) >= MIN_HALF and len(b65) >= MIN_HALF
                        and res["exp_75plus"] > res["exp_65_74"])
    return res


def suggest_weights(usefulness: dict) -> dict:
    """Nudge weights toward useful components, away from noisy ones (±3 pts),
    keeping the total at 100. Suggestion only."""
    w = dict(BASE_WEIGHTS)
    for comp, info in usefulness.items():
        if info["verdict"] == "useful":
            w[comp] = w[comp] + 3
        elif info["verdict"] == "noisy":
            w[comp] = max(2, w[comp] - 3)
    total = sum(w.values())
    return {k: round(v * 100 / total, 1) for k, v in w.items()}


def calibrate(syms: list[str]) -> dict:
    trades = _gather_trades(syms)
    n = len(trades)
    report = {"n_trades": n, "n_symbols": len(syms),
              "generated": datetime.now().isoformat(timespec="seconds")}
    if n < MIN_TRADES or len(syms) < 3:
        report["status"] = "insufficient_evidence"
        report["note"] = (f"Only {n} trades across {len(syms)} names "
                          f"(need ≥{MIN_TRADES} and ≥3 names). No suggestion.")
        return report
    report["status"] = "ok"
    report["usefulness"] = component_usefulness(trades)
    report["monotonicity"] = bucket_monotonicity(trades)
    report["suggested_weights"] = suggest_weights(report["usefulness"])
    report["base_weights"] = BASE_WEIGHTS
    return report


def format_report(r: dict) -> str:
    L = [f"  SWING SCORE CALIBRATION ({r.get('n_trades',0)} trades, "
         f"{r.get('n_symbols',0)} names)"]
    if r["status"] == "insufficient_evidence":
        L.append(f"  INSUFFICIENT EVIDENCE: {r['note']}")
        return "\n".join(L)
    m = r["monotonicity"]
    L.append(f"  Bucket discrimination: 75+ exp {m['exp_75plus']:+.2%} "
             f"(n={m['n_75plus']}) vs 65-74 {m['exp_65_74']:+.2%} "
             f"(n={m['n_65_74']}) -> "
             + ("monotonic ✓" if m["monotonic"] else "NOT monotonic ✗"))
    L.append("  Component usefulness (high-half minus low-half forward return):")
    for comp, info in r["usefulness"].items():
        L.append(f"    {comp:<14} sep {info['sep'] if not (isinstance(info['sep'],float) and np.isnan(info['sep'])) else 'n/a':>8}  {info['verdict']}")
    L.append("  Suggested weights (NOT auto-applied):")
    for k in r["base_weights"]:
        L.append(f"    {k:<14} {r['base_weights'][k]:>4} -> {r['suggested_weights'][k]}")
    L.append("  Apply with --apply-suggestion (writes a versioned weights file).")
    return "\n".join(L)


def apply_suggestion(r: dict) -> Path:
    if r.get("status") != "ok":
        raise ValueError("cannot apply: insufficient evidence")
    version = 1
    if WEIGHTS_FILE.exists():
        try:
            version = json.loads(WEIGHTS_FILE.read_text()).get("version", 0) + 1
        except Exception:
            pass
    payload = {"version": version, "generated": r["generated"],
               "weights": r["suggested_weights"], "basis_trades": r["n_trades"]}
    WEIGHTS_FILE.write_text(json.dumps(payload, indent=2))
    return WEIGHTS_FILE


def main() -> int:
    syms = [a for a in sys.argv[1:] if not a.startswith("--")] or \
        ["NVDA", "AMD", "META", "AVGO", "SMH", "MSFT", "AAPL", "GOOGL", "QQQ"]
    r = calibrate(syms)
    print(format_report(r))
    if "--apply-suggestion" in sys.argv and r.get("status") == "ok":
        p = apply_suggestion(r)
        print(f"\n  Wrote suggested weights -> {p} (versioned). "
              f"The live scanner reads this file on its next run "
              f"(swing_scanner.load_score_weights); delete it to revert to base.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
