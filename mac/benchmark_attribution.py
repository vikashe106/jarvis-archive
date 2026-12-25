"""
Factor / size / sector / beta-matched benchmark attribution.

WHY: excess-vs-SPY is the WRONG yardstick for insider open-market buys. Those
buys cluster in small-cap value names, so "beats SPY" can be nothing but
small-cap + value + low-liquidity FACTOR EXPOSURE, not insider alpha. The honest
question is: does the effect survive when measured against a SIZE/VALUE/SECTOR-
matched benchmark and after removing market beta? This module answers that.

Pure core (`attribute`, `beta_adjusted_alpha`, `factor_warning`) is unit-tested.
`estimate_beta` is point-in-time (trailing window, no look-ahead).

Benchmark menu (all free, liquid ETFs):
  SPY  broad market        QQQ  large-cap growth/tech
  IWM  small-cap (size)    IWN  small-cap VALUE (size+value)   VBR  alt small-value
Plus the name's sector ETF (passed by the caller via sector_resolver).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# the size/value-matched benchmark is the decisive one for insider buys
SIZE_VALUE_PROXY = "IWN"        # iShares Russell 2000 Value
SIZE_PROXY = "IWM"             # iShares Russell 2000 (size only)
BROAD = "SPY"
GROWTH = "QQQ"

# if SPY-excess is positive but the SIZE/VALUE-excess is this much weaker, the
# "edge" is mostly factor beta, not alpha.
FACTOR_COLLAPSE_FRAC = 0.5     # size/value excess < 50% of SPY excess -> warn


@dataclass
class Attribution:
    asset_fwd: float
    excess: dict                       # benchmark -> excess return
    beta_alpha: float | None           # market-beta-adjusted alpha vs SPY
    beta: float | None
    suitability: str                   # which benchmark is most appropriate
    factor_warning: str | None         # set when the SPY-excess is likely factor beta
    notes: list = field(default_factory=list)


def estimate_beta(asset_close: pd.Series, mkt_close: pd.Series, as_of=None,
                  window: int = 120) -> float | None:
    """Trailing OLS beta of asset daily returns on market daily returns over the
    `window` bars ENDING AT `as_of`. Point-in-time: never uses data past `as_of`.
    None if insufficient overlap."""
    a, m = asset_close.dropna(), mkt_close.dropna()
    idx = a.index.intersection(m.index)
    if as_of is not None:
        idx = idx[idx <= pd.Timestamp(as_of)]
    idx = idx[-(window + 1):]
    if len(idx) < max(30, window // 3):
        return None
    ra = a.reindex(idx).pct_change().dropna()
    rm = m.reindex(idx).pct_change().dropna()
    j = ra.index.intersection(rm.index)
    if len(j) < 30:
        return None
    ra, rm = ra.reindex(j).values, rm.reindex(j).values
    var = float(np.var(rm))
    if var <= 0:
        return None
    return float(np.cov(ra, rm)[0, 1] / var)


def beta_adjusted_alpha(asset_fwd: float, mkt_fwd: float, beta: float | None
                        ) -> float | None:
    """alpha = asset_return - beta * market_return over the SAME forward window.
    Strips out the portion of the move explained by market beta. None if beta is
    unavailable (we do NOT silently assume beta=1)."""
    if beta is None:
        return None
    return asset_fwd - beta * mkt_fwd


def suitability_label(market_cap: float | None, is_value: bool | None) -> str:
    """Which benchmark is the FAIR comparison for this name."""
    if market_cap is None:
        return "size unknown — compare to IWM (small) AND SPY; trust the weaker excess"
    if market_cap < 2e9:
        return (f"small-cap (${market_cap/1e9:.1f}B) — fair benchmark is "
                f"{SIZE_VALUE_PROXY}/{SIZE_PROXY}, NOT SPY")
    if market_cap < 10e9:
        return f"mid-cap (${market_cap/1e9:.1f}B) — compare to IWM and a sector ETF"
    return f"large-cap (${market_cap/1e9:.1f}B) — SPY/QQQ are reasonable benchmarks"


def factor_warning(excess: dict) -> str | None:
    """If the SPY-excess looks like small-cap/value beta rather than alpha, say so.
    Triggered when SPY-excess is positive but the size/value-matched excess is
    much weaker (or negative)."""
    spy_x = excess.get(BROAD)
    sv_x = excess.get(SIZE_VALUE_PROXY, excess.get(SIZE_PROXY))
    if spy_x is None or sv_x is None or spy_x <= 0:
        return None
    if sv_x <= 0:
        return ("FACTOR EXPOSURE: positive vs SPY but NEGATIVE vs small-value "
                f"({SIZE_VALUE_PROXY}) — the 'edge' is small-cap/value beta, not alpha.")
    if sv_x < FACTOR_COLLAPSE_FRAC * spy_x:
        return (f"FACTOR EXPOSURE likely: SPY-excess {spy_x:+.2%} but only "
                f"{sv_x:+.2%} vs {SIZE_VALUE_PROXY} — most of it is size/value beta.")
    return None


def attribute(asset_fwd: float, bench_fwd: dict, *, beta: float | None = None,
              market_cap: float | None = None, is_value: bool | None = None
              ) -> Attribution:
    """Core attribution for ONE event/position over a forward window.
      asset_fwd  : the name's forward return over the window
      bench_fwd  : {benchmark_symbol: forward return over the SAME window}
    Computes excess vs every supplied benchmark, market-beta-adjusted alpha vs
    SPY (if beta given), a suitability label, and a factor-exposure warning."""
    excess = {b: asset_fwd - r for b, r in bench_fwd.items() if r is not None}
    ba = beta_adjusted_alpha(asset_fwd, bench_fwd[BROAD], beta) \
        if BROAD in bench_fwd and bench_fwd[BROAD] is not None else None
    notes = []
    if BROAD not in excess:
        notes.append("no SPY benchmark supplied")
    if SIZE_VALUE_PROXY not in excess and SIZE_PROXY not in excess:
        notes.append("no size/value benchmark — cannot rule out factor exposure")
    return Attribution(
        asset_fwd=asset_fwd, excess=excess, beta_alpha=ba, beta=beta,
        suitability=suitability_label(market_cap, is_value),
        factor_warning=factor_warning(excess), notes=notes)


def aggregate_factor_verdict(attrs: list[Attribution]) -> dict:
    """Across many events: mean excess vs each benchmark + mean beta-alpha + the
    share of events flagged as factor exposure. This is the population-level
    answer to 'insider alpha or factor beta?'."""
    if not attrs:
        return {}
    benches = sorted({b for a in attrs for b in a.excess})
    out = {b: float(np.nanmean([a.excess.get(b, np.nan) for a in attrs]))
           for b in benches}
    bas = [a.beta_alpha for a in attrs if a.beta_alpha is not None]
    out["beta_alpha_mean"] = float(np.mean(bas)) if bas else None
    out["pct_flagged_factor"] = float(np.mean([a.factor_warning is not None
                                               for a in attrs]))
    out["n"] = len(attrs)
    return out


def main() -> int:
    # demo: a name up +8% while SPY +2%, IWM +6%, IWN +7% over the window
    a = attribute(0.08, {"SPY": 0.02, "QQQ": 0.03, "IWM": 0.06, "IWN": 0.07},
                  beta=1.4, market_cap=1.2e9)
    print("  excess:", {k: f"{v:+.2%}" for k, v in a.excess.items()})
    print("  beta-alpha vs SPY:", f"{a.beta_alpha:+.2%}")
    print("  suitability:", a.suitability)
    print("  factor warning:", a.factor_warning)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
