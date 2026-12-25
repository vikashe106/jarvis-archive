"""
Cross-sectional Alpha Rank — decide WHAT to pay attention to, before timing.

This ranks a universe by a blend of factors. It is NOT a trade trigger and NOT a
technical entry score; it answers "which names deserve a closer look this week."

THE HONESTY THAT MATTERS MOST — backtestability per factor:
  - PRICE factors (momentum, low-risk) are POINT-IN-TIME: computable historically,
    genuinely backtestable for free.
  - FUNDAMENTAL factors (quality, value), REVISION context, and the INSIDER
    snapshot are CURRENT-SNAPSHOT on free data — yfinance gives today's values,
    not a point-in-time history. So the COMBINED rank is `current_snapshot_only`
    and CANNOT be honestly backtested as-is. A real historical test of the full
    blend needs paid point-in-time fundamentals/estimates (see paid_data_decision).

So: use this live to prioritize attention; do NOT claim its historical alpha
until the fundamental factors are point-in-time. Missing factors are labelled,
never silently filled with fake neutral values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# frozen v1 weights (declared before any tuning)
FROZEN_WEIGHTS = {"momentum": 0.25, "quality": 0.20, "value": 0.15,
                  "insider": 0.15, "revision": 0.15, "low_risk": 0.10}
MODEL_VERSION = "alpha_rank_v1"
# which buckets are point-in-time backtestable on FREE data
PIT_BACKTESTABLE = {"momentum": True, "low_risk": True, "quality": False,
                    "value": False, "insider": False, "revision": False}
WINSOR_Z = 3.0
HIGH_CORR = 0.85


@dataclass
class AlphaRankResult:
    table: pd.DataFrame                # ranked, with z-scores + AlphaRank
    weights: dict
    model_version: str
    completeness: dict                 # factor -> fraction of names present
    correlated_pairs: list             # [(a, b, rho)] flagged duplicates
    backtestable: str
    notes: list = field(default_factory=list)


def _winsorize_z(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    mu, sd = s.mean(), s.std(ddof=0)
    if not sd or sd != sd or sd == 0:
        return pd.Series(np.nan, index=s.index)
    z = (s - mu) / sd
    return z.clip(-WINSOR_Z, WINSOR_Z)


def rank_from_factors(raw: pd.DataFrame, weights: dict = None,
                      sectors: dict | None = None) -> AlphaRankResult:
    """Pure core. `raw`: index=ticker, columns=factor buckets (already oriented so
    HIGHER = better). Sector-neutralizes (demean z within sector) when `sectors`
    is given. Missing values stay NaN (never faked) and are renormalized per name.
    """
    weights = weights or FROZEN_WEIGHTS
    factors = [c for c in raw.columns if c in weights]
    notes = []
    # cross-sectional winsorized z per factor
    z = pd.DataFrame(index=raw.index)
    for c in factors:
        zc = _winsorize_z(raw[c])
        if sectors:
            sec = pd.Series({t: sectors.get(t, "?") for t in raw.index})
            zc = zc.groupby(sec).transform(lambda x: x - x.mean())   # sector-neutral
        z[c + "_z"] = zc
    # correlated-factor warning (avoid double-counting)
    correlated = []
    zc_only = z.dropna(how="all")
    for i, a in enumerate(factors):
        for b in factors[i + 1:]:
            ca, cb = a + "_z", b + "_z"
            if ca in z and cb in z:
                pair = z[[ca, cb]].dropna()
                if len(pair) >= 5:
                    rho = pair[ca].corr(pair[cb])
                    if rho == rho and abs(rho) >= HIGH_CORR:
                        correlated.append((a, b, round(float(rho), 2)))
    if correlated:
        notes.append("⚠ correlated factors (double-counting risk): "
                     + ", ".join(f"{a}~{b} ρ={r}" for a, b, r in correlated))
    # weighted blend, renormalizing weights over present factors per name
    score = pd.Series(0.0, index=raw.index)
    wsum = pd.Series(0.0, index=raw.index)
    for c in factors:
        zc = z[c + "_z"]
        present = zc.notna()
        score[present] += weights[c] * zc[present]
        wsum[present] += weights[c]
    blended = (score / wsum).where(wsum > 0)
    # AlphaRank 0-100 = cross-sectional percentile of the blended z
    rank = blended.rank(pct=True) * 100
    completeness = {c: float(raw[c].notna().mean()) for c in factors}
    out = raw.copy()
    out = out.join(z)
    out["blended_z"] = blended
    out["AlphaRank"] = rank
    out["data_completeness"] = (out[factors].notna().sum(axis=1) / len(factors)).round(2)
    out = out.sort_values("AlphaRank", ascending=False)
    bt = ("current_snapshot_only — fundamental/insider/revision factors are NOT "
          "point-in-time; only momentum+low_risk are PIT-backtestable on free data")
    notes.append("AlphaRank decides WHAT to scan, not whether to trade now.")
    return AlphaRankResult(out, weights, MODEL_VERSION, completeness, correlated,
                           bt, notes)


# --------------------------------------------------------------------------- #
# live factor computation (network at edge; price factors are PIT, rest snapshot)
# --------------------------------------------------------------------------- #
def compute_factors(syms, with_insider: bool = False, with_revision: bool = True):
    """Build the raw factor table from live data. Oriented so higher=better.
    Returns (raw_df, sectors). Slow (fundamentals per name); price factors free."""
    import valuation as val
    import swing_backtest as bt
    raw = bt._download(sorted(set(syms) | {"SPY"}), years=2)
    rows, sectors = {}, {}
    for s in syms:
        df = bt._frame(raw, s, min_rows=200)
        f = val.fetch_fundamentals(s)
        rec = {}
        if df is not None and len(df) > 252:
            c = df["Close"]
            rec["momentum"] = float(c.iloc[-21] / c.iloc[-252] - 1)      # 12-1 month
            ret = c.pct_change().dropna()
            rec["low_risk"] = -float(ret.tail(126).std() * np.sqrt(252))  # neg vol
        if f is not None:
            if f.roe is not None or f.profit_margin is not None:
                rec["quality"] = float((f.roe or 0) * 0.5 + (f.profit_margin or 0))
            ey = (1 / f.trailing_pe) if f.trailing_pe else None
            fcfy = (f.fcf / f.market_cap) if (f.fcf and f.market_cap and f.fcf > 0) else None
            if ey is not None or fcfy is not None:
                rec["value"] = float((ey or 0) + (fcfy or 0))
            if with_revision and f.eps_up_30d is not None:
                rec["revision"] = float((f.eps_up_30d or 0) - (f.eps_down_30d or 0))
        if with_insider:
            try:
                import insider_signal as ins
                rec["insider"] = float(ins.analyze(s, lookback_days=120, cap=40).score)
            except Exception:
                pass
        if rec:
            rows[s] = rec
    return pd.DataFrame(rows).T, sectors


def format_rank(r: AlphaRankResult, top: int = 12) -> str:
    L = [f"  CROSS-SECTIONAL ALPHA RANK ({r.model_version})  [{r.backtestable.split('—')[0].strip()}]",
         f"  weights: " + ", ".join(f"{k} {v:.0%}" for k, v in r.weights.items()),
         f"  completeness: " + ", ".join(f"{k} {v:.0%}" for k, v in r.completeness.items())]
    cols = [c for c in ("AlphaRank", "data_completeness", "momentum", "quality",
                        "value", "revision", "insider", "low_risk") if c in r.table]
    head = r.table[cols].head(top)
    L.append("  " + "  ".join(f"{c[:9]:>9}" for c in ["ticker"] + cols))
    for tk, row in head.iterrows():
        L.append("  " + f"{tk:>9}" + "  " + "  ".join(
            f"{row[c]:>9.2f}" if isinstance(row[c], (int, float)) and row[c] == row[c]
            else f"{'n/a':>9}" for c in cols))
    for n in r.notes:
        L.append(f"  {n}")
    return "\n".join(L)


def main() -> int:
    import sys
    import swing_backtest as bt
    syms = [a for a in sys.argv[1:] if not a.startswith("--")] or bt.NEUTRAL_UNIVERSE[:15]
    wi = "--insider" in sys.argv
    print(f"# computing factors for {len(syms)} names (snapshot; slow)...")
    raw, sectors = compute_factors(syms, with_insider=wi)
    if raw.empty:
        print("  no factor data."); return 1
    print(format_rank(rank_from_factors(raw, sectors=sectors or None)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
