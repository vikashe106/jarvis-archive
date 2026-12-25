"""
Aggressive Growth / High-Upside allocation generator.

Philosophy: "higher upside, controlled downside." This builds a deliberately
more aggressive taxable allocation than the Balanced strategic target —
growth/quality, small-cap value, a *limited* sector sleeve, and a low cash
floor — but every weight is checked against the active risk profile's caps
(single-stock 25%, sector cap, speculative-sleeve cap, cash floor). It then
shows the real cost: higher historical volatility AND deeper stress drawdowns.

Returns are HISTORICAL (trailing realized), explicitly NOT a forecast. The
stress drawdowns are real crisis-period results (via documented proxies).

Nothing here trades. Output ends with a human-review requirement.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

import investing_config as cfg
import stress_test as st

TRADING_DAYS = cfg.TRADING_DAYS

# Curated Aggressive Growth taxable target. All ETFs (single-stock cap moot),
# single names diversified, sector/thematic sleeve limited, cash at the floor.
AGGRESSIVE_GROWTH_TARGET = {
    "QQQM": 0.20,   # Nasdaq-100 growth core (cheaper QQQ share class)
    "SCHG": 0.15,   # large-cap growth factor
    "AVUV": 0.15,   # small-cap VALUE factor (diversifier vs growth)
    "VEA":  0.10,   # international developed (diversification)
    "SMH":  0.10,   # semiconductors — the limited high-upside sector tilt
    "XLE":  0.10,   # energy / cyclical value (low corr to growth)
    "VTV":  0.10,   # large value ballast
    "SGOV": 0.10,   # cash floor (reduced from 15% strategic)
}


def check_caps(weights: dict[str, float], profile: cfg.RiskProfile) -> list[str]:
    """Return cap violations for a candidate allocation under a profile."""
    issues = []
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        issues.append(f"weights sum to {sum(weights.values()):.3f}, not 1.0")
    for t, w in weights.items():
        cap = profile.max_etf_weight if t not in cfg.CAP_EXEMPT else 1.0
        if w > cap + 1e-9:
            issues.append(f"{t} {w:.0%} exceeds ETF cap {cap:.0%}")
    # speculative sleeve
    spec = sum(w for t, w in weights.items() if t in cfg.SPECULATIVE_TICKERS)
    if spec > profile.max_speculative_weight + 1e-9:
        issues.append(f"speculative sleeve {spec:.0%} exceeds cap "
                      f"{profile.max_speculative_weight:.0%}")
    # cash floor/ceiling
    cash = sum(w for t, w in weights.items() if cfg.SECTOR_MAP.get(t) == "Cash")
    if cash < profile.cash_floor - 1e-9:
        issues.append(f"cash {cash:.0%} below floor {profile.cash_floor:.0%}")
    if cash > profile.cash_ceiling + 1e-9:
        issues.append(f"cash {cash:.0%} above ceiling {profile.cash_ceiling:.0%}")
    # sector cap (using SECTOR_MAP buckets)
    sect: dict[str, float] = {}
    for t, w in weights.items():
        sect[cfg.SECTOR_MAP.get(t, "Other")] = sect.get(cfg.SECTOR_MAP.get(t, "Other"), 0) + w
    for s, w in sect.items():
        if s in cfg.CONCENTRATED_SECTORS and w > profile.max_sector_weight + 1e-9:
            issues.append(f"sector {s} {w:.0%} exceeds cap {profile.max_sector_weight:.0%}")
    return issues


def _hist_metrics(weights: dict[str, float], use_proxies: bool = True,
                  years: int = 6) -> dict:
    """Real trailing return/vol/Sharpe + stress drawdowns. Proxies labeled."""
    w = dict(weights)
    notes = {}
    if use_proxies:
        w, notes = st.resolve_universe(weights)
    px = st.download(list(w.keys()))
    if px.empty:
        return {"error": "no data"}
    wealth = st.portfolio_series(px, w)
    recent = wealth.loc[wealth.index >= (datetime.today() - timedelta(days=years*365))]
    rets = recent.pct_change().dropna()
    ann_ret = float((1 + rets.mean()) ** TRADING_DAYS - 1)
    ann_vol = float(rets.std() * np.sqrt(TRADING_DAYS))
    downside = rets[rets < 0].std() * np.sqrt(TRADING_DAYS)
    sharpe = (ann_ret - cfg.RISK_FREE_FALLBACK) / ann_vol if ann_vol > 0 else np.nan
    sortino = (ann_ret - cfg.RISK_FREE_FALLBACK) / downside if downside > 0 else np.nan
    # crisis drawdowns
    crises = {}
    for name, s, e in st.CRISES:
        m = st.window_metrics(wealth, s, e)
        if m:
            crises[name] = m["max_dd"]
    return {"ann_ret_hist": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe,
            "sortino": sortino, "proxies": notes, "crises": crises,
            "data_start": wealth.index[0].date()}


def compare(base: dict[str, float] | None = None,
            profile_key: str = "aggressive_growth") -> int:
    base = base or cfg.TAXABLE.targets
    profile = cfg.PROFILES[profile_key]
    agg = AGGRESSIVE_GROWTH_TARGET

    print("=" * 76)
    print(f"  AGGRESSIVE GROWTH MODE — profile: {profile.name}")
    print("=" * 76)
    print(f"  {profile.description}")
    print("\n  *** Higher-risk/high-reward mode increases upside potential AND")
    print("      drawdown risk. This is NOT a guarantee of higher returns. ***")

    # 1. cap compliance
    issues = check_caps(agg, profile)
    print("\n[1] CAP COMPLIANCE (active profile)")
    if issues:
        for i in issues:
            print("  VIOLATION:", i)
        print("  -> Aggressive target rejected. Fix weights before use.")
        return 1
    print("  OK — aggressive target respects all profile caps "
          "(single-stock 25%, sector, speculative sleeve, cash floor).")

    # 2. allocation table
    print("\n[2] ALLOCATION: base (strategic) vs aggressive growth")
    allt = sorted(set(base) | set(agg))
    print(f"  {'Ticker':<7}{'Base':>8}{'AggGrow':>9}{'Diff':>8}  Role")
    for t in allt:
        b, a = base.get(t, 0.0), agg.get(t, 0.0)
        role = ("spec/sector" if t in cfg.SPECULATIVE_TICKERS else
                "factor" if t in cfg.FACTOR_TICKERS else
                "cash" if cfg.SECTOR_MAP.get(t) == "Cash" else "core")
        print(f"  {t:<7}{b:>7.0%}{a:>9.0%}{(a-b)*100:>+7.0f}%  {role}")

    # 3. historical + stress comparison (REAL data, labeled)
    print("\n[3] RISK/RETURN IMPACT (trailing 6y HISTORICAL — not a forecast)")
    mb = _hist_metrics(base)
    ma = _hist_metrics(agg)
    if "error" in mb or "error" in ma:
        print("  Data unavailable (yfinance rate limit?). Retry shortly.")
        return 1
    if ma["proxies"]:
        print("  Proxies used for aggressive sleeve (labeled, not exact):")
        for p, note in ma["proxies"].items():
            print(f"    {p}: {note}")
    print(f"  {'Metric':<26}{'Base':>12}{'AggGrowth':>12}   Δ")
    rows = [
        ("Hist. annual return*", mb["ann_ret_hist"], ma["ann_ret_hist"], "pp"),
        ("Annual volatility",    mb["ann_vol"],      ma["ann_vol"], "pp"),
        ("Sharpe (hist.)",       mb["sharpe"],       ma["sharpe"], "x"),
        ("Sortino (hist.)",      mb["sortino"],      ma["sortino"], "x"),
    ]
    for label, b, a, kind in rows:
        if kind == "pp":
            print(f"  {label:<26}{b:>11.1%}{a:>12.1%}   {(a-b)*100:+.1f}pp")
        else:
            print(f"  {label:<26}{b:>11.2f}{a:>12.2f}   {a-b:+.2f}")
    print("  *Historical realized return, NOT an expected-return forecast.")

    print("\n[4] STRESS DRAWDOWNS (real crisis periods; * = proxy-extended)")
    print(f"  {'Crisis':<20}{'Base maxDD':>12}{'AggGrowth maxDD':>17}")
    for name in mb["crises"]:
        b = mb["crises"].get(name)
        a = ma["crises"].get(name)
        if b is None or a is None:
            continue
        worse = "  <-- deeper" if a < b - 0.005 else ""
        print(f"  {name:<20}{b:>11.1%}{a:>16.1%}{worse}")
    if ma.get("crises"):
        worst = min(ma["crises"].values())
        if worst < profile.max_drawdown_warn:
            print(f"\n  ⚠ WARNING: worst aggressive drawdown {worst:.0%} is beyond "
                  f"this profile's {profile.max_drawdown_warn:.0%} tolerance line.")

    # 5. implementation plan
    print("\n[5] IMPLEMENTATION PLAN")
    pref = ("new-cash-first (avoid taxable gains)"
            if not profile.allow_taxable_selling else "selling permitted")
    print(f"  Preference: {pref}. Deploy via weekly deposits toward the largest")
    print(f"  underweights first; use the 5/25 bands in weekly_update.py.")
    print(f"  Sector/thematic sleeve (SMH) capped at "
          f"{profile.max_speculative_weight:.0%}; do not exceed on a dip.")
    print("\n  HUMAN REVIEW REQUIRED. This is decision support, not an order.")
    print("  Main accounts are manual-execution only; no autonomous trading.")
    return 0


def main() -> int:
    return compare()


if __name__ == "__main__":
    sys.exit(main())
