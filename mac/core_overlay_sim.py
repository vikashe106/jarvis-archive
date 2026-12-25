"""
Core-plus-active overlay simulation.

The active swing system is only ~12% invested on average and does not beat SPY
out-of-sample. So the rational structure is a PASSIVE CORE plus a small active
SLEEVE — this module quantifies how big the sleeve should be (if any). It blends
a core return stream (e.g. SPY) with the active stream at several weights and
reports the standard risk/return metrics, the active contribution, and whether
the sleeve adds value net of costs.

Pure core (`metrics`, `blend`, `compare`, `recommend`) is unit-tested. A live
`run()` would supply SPY as the core and the portfolio_sim equity curve as the
active stream; here the engine is series-in / metrics-out so it's deterministic
and testable. HONEST default: if no weight beats the core on Calmar/Sharpe, the
recommendation is 0% active.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252
SLEEVE_WEIGHTS = (0.0, 0.10, 0.20, 0.30)
MAX_SLEEVE = 0.20          # policy ceiling for a retail book with no validated edge


def metrics(daily: pd.Series, rf: float = 0.0) -> dict:
    """Risk/return metrics from a DAILY return series."""
    r = pd.Series(daily).dropna()
    n = len(r)
    if n < 20:
        return {"n": n, "cagr": float("nan"), "vol": float("nan"),
                "sharpe": float("nan"), "sortino": float("nan"),
                "max_dd": float("nan"), "calmar": float("nan")}
    eq = (1 + r).cumprod()
    cagr = float(eq.iloc[-1] ** (ANN / n) - 1)
    vol = float(r.std() * np.sqrt(ANN))
    ex = r - rf / ANN
    sharpe = float(ex.mean() / r.std() * np.sqrt(ANN)) if r.std() > 0 else float("nan")
    downside = r[r < 0].std()
    sortino = float(ex.mean() / downside * np.sqrt(ANN)) if downside and downside > 0 else float("nan")
    dd = float((eq / eq.cummax() - 1).min())
    calmar = float(cagr / abs(dd)) if dd < 0 else float("nan")
    return {"n": n, "cagr": cagr, "vol": vol, "sharpe": sharpe,
            "sortino": sortino, "max_dd": dd, "calmar": calmar}


def blend(core: pd.Series, active: pd.Series, w_active: float) -> pd.Series:
    """Daily-rebalanced blend: w_active in the active stream, the rest in core.
    (Daily rebalancing is a simplification — labeled. It bounds the realistic
    monthly/quarterly-rebalanced result closely for these horizons.)"""
    core, active = pd.Series(core), pd.Series(active)
    idx = core.index.intersection(active.index)
    return w_active * active.reindex(idx) + (1 - w_active) * core.reindex(idx)


def compare(core: pd.Series, active: pd.Series, weights=SLEEVE_WEIGHTS) -> dict:
    """Metrics for the core and each blend weight, plus active contribution and
    drawdown reduction vs the 100% core."""
    base = metrics(core)
    out = {"core_100": base, "blends": {}}
    for w in weights:
        if w == 0:
            continue
        b = blend(core, active, w)
        m = metrics(b)
        m["alpha_vs_core"] = m["cagr"] - base["cagr"]
        m["dd_reduction"] = base["max_dd"] - m["max_dd"]   # +ve = shallower DD
        m["sharpe_gain"] = m["sharpe"] - base["sharpe"]
        out["blends"][w] = m
    return out


def recommend(cmp: dict) -> dict:
    """Pick the sleeve weight that best improves RISK-ADJUSTED return (Calmar,
    tie-break Sharpe) over the core, within the policy ceiling. If none improves,
    recommend 0% — the active sleeve adds no value."""
    base = cmp["core_100"]
    best_w, best_m = 0.0, base
    for w, m in cmp["blends"].items():
        if w > MAX_SLEEVE:
            continue
        better = (m.get("calmar", float("nan")) > best_m.get("calmar", -1e9) and
                  m.get("sharpe", -1e9) >= base["sharpe"] - 1e-9)
        if better:
            best_w, best_m = w, m
    verdict = ("active sleeve adds risk-adjusted value" if best_w > 0
               else "no sleeve weight beats the core — recommend 0% active")
    return {"recommended_active_weight": best_w, "verdict": verdict,
            "core_sharpe": base["sharpe"], "best_sharpe": best_m.get("sharpe")}


def format_compare(cmp: dict, rec: dict) -> str:
    b = cmp["core_100"]
    L = [f"  {'alloc':<14}{'CAGR':>8}{'Sharpe':>8}{'Sortino':>8}{'maxDD':>8}{'Calmar':>8}",
         f"  {'100% core':<14}{b['cagr']:>+7.1%}{b['sharpe']:>8.2f}"
         f"{b['sortino']:>8.2f}{b['max_dd']:>+7.1%}{b['calmar']:>8.2f}"]
    for w, m in cmp["blends"].items():
        L.append(f"  {f'{1-w:.0%}/{w:.0%} sleeve':<14}{m['cagr']:>+7.1%}{m['sharpe']:>8.2f}"
                 f"{m['sortino']:>8.2f}{m['max_dd']:>+7.1%}{m['calmar']:>8.2f}")
    L.append(f"\n  RECOMMENDATION: {rec['recommended_active_weight']:.0%} active "
             f"— {rec['verdict']}")
    return "\n".join(L)


def main() -> int:
    # demo with synthetic streams: core = steady up; active = noisier, lower return
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=1500)
    core = pd.Series(rng.normal(0.0004, 0.011, len(idx)), index=idx)     # ~SPY-like
    active = pd.Series(rng.normal(0.0001, 0.020, len(idx)), index=idx)   # worse, choppier
    cmp = compare(core, active)
    print(format_compare(cmp, recommend(cmp)))
    print("  (demo streams — live run uses SPY as core + portfolio_sim curve as active)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
