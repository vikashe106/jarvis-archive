"""
Underperformance decomposition — WHY the active system trails SPY.

The frozen final exam says the swing system underperforms SPY, and exposure
tracking says it's only ~12% invested. This module attributes the return gap so
the cause is explicit: is it that the picks were BAD (selection), or that the
system was simply OUT OF THE MARKET (cash drag), or that COSTS ate the edge?

Exact daily identity (cash earns ~0):
    active_t = exposure_t * r_invested_t
    gap_t    = active_t - spy_t
             = exposure_t*(r_invested_t - spy_t)   [SELECTION/timing]
               - (1 - exposure_t)*spy_t            [CASH DRAG]
So gap_t = selection_t + cash_drag_t exactly. If a GROSS (pre-cost) active stream
is supplied, COST DRAG = gross - net is split out of selection.

Pure + unit-tested. Live `run()` would feed the portfolio_sim net curve, its
exposure series, and SPY.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def decompose(active_daily, spy_daily, exposure_daily, gross_active_daily=None) -> dict:
    """Attribute the active-vs-SPY daily return gap into cash drag, selection, and
    (if a gross stream is given) cost drag. Components sum EXACTLY to the gap."""
    a = pd.Series(active_daily)
    m = pd.Series(spy_daily)
    e = pd.Series(exposure_daily)
    idx = a.index.intersection(m.index).intersection(e.index)
    a, m, e = a.reindex(idx), m.reindex(idx), e.reindex(idx)
    if len(idx) == 0:
        return {}
    gap = a - m
    cash_drag = -(1 - e) * m
    selection = gap - cash_drag
    cost_drag = pd.Series(0.0, index=idx)
    if gross_active_daily is not None:
        g = pd.Series(gross_active_daily).reindex(idx)
        cost_drag = (g - a)                       # >=0 cost reduces net
        selection = selection - cost_drag         # move cost out of selection
    out = {
        "avg_exposure": float(e.mean()),
        "gap_daily": float(gap.mean()),
        "cash_drag_daily": float(cash_drag.mean()),
        "selection_daily": float(selection.mean()),
        "cost_drag_daily": float(cost_drag.mean()),
        # annualized approximations (×252)
        "gap_ann": float(gap.mean() * ANN),
        "cash_drag_ann": float(cash_drag.mean() * ANN),
        "selection_ann": float(selection.mean() * ANN),
        "cost_drag_ann": float(cost_drag.mean() * ANN),
        "n": len(idx),
    }
    # share of the (negative) gap explained by each component
    g = out["gap_daily"]
    if abs(g) > 1e-12:
        out["pct_cash_drag"] = out["cash_drag_daily"] / g
        out["pct_selection"] = out["selection_daily"] / g
        out["pct_cost_drag"] = out["cost_drag_daily"] / g
    return out


def verdict(d: dict) -> str:
    """Plain-language answer to 'why does it underperform?'."""
    if not d:
        return "no data"
    parts = []
    if d["gap_daily"] < 0:
        cd, se = d["cash_drag_daily"], d["selection_daily"]
        driver = ("CASH DRAG (out of the market)" if abs(cd) >= abs(se)
                  else "SELECTION/timing (the picks)")
        parts.append(f"Underperforms by ~{d['gap_ann']:+.1%}/yr; the dominant cause is "
                     f"{driver}.")
        parts.append(f"  cash drag {d['cash_drag_ann']:+.1%}/yr (avg exposure only "
                     f"{d['avg_exposure']:.0%}), selection {d['selection_ann']:+.1%}/yr, "
                     f"cost {d['cost_drag_ann']:+.1%}/yr.")
        if abs(cd) >= abs(se):
            parts.append("  => the names weren't mainly bad; the system was OUT OF THE "
                         "MARKET. A passive core + small sleeve fixes most of the gap.")
        else:
            parts.append("  => selection actually hurt; more exposure would NOT fix it.")
    else:
        parts.append(f"Active matched/beat SPY by {d['gap_ann']:+.1%}/yr in this window.")
    return "\n".join(parts)


def main() -> int:
    # demo: 12%-invested active stream vs a rising SPY -> cash drag should dominate
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2019-01-01", periods=1000)
    spy = pd.Series(rng.normal(0.0005, 0.011, len(idx)), index=idx)
    exposure = pd.Series(0.12, index=idx)
    r_inv = spy + rng.normal(0.0, 0.004, len(idx))      # picks ≈ market, slight noise
    active = exposure * r_inv
    d = decompose(active, spy, exposure)
    print(verdict(d))
    chk = d["cash_drag_daily"] + d["selection_daily"] + d["cost_drag_daily"]
    print(f"  (identity check: components sum to gap? {abs(chk - d['gap_daily']) < 1e-12})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
