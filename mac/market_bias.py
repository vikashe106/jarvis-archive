"""
Market trend-bias engine for swing trading.

"Understand the market first." Before any single-name setup, this decides
whether the tape supports long swings, short swings, or no new risk at all —
from real index trends, VIX, and the yield curve. It gates everything: the
scanner and proposal generator refuse aggressive long framing when this says
the market is breaking down.

Pure `assess()` takes already-fetched data so it is fully testable; `fetch()`
pulls live data via yfinance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import swing_indicators as ind

INDEXES = ["SPY", "QQQ", "IWM"]
SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLI", "SMH"]

# Empirical timing-edge file written by swing_backtest.py (--full). When the
# swing rule's historical alpha in the CURRENT regime is ≈0 (the bull-regime
# finding), advise riding trends over churning new entries. Absent -> no advice.
REGIME_ALPHA_FILE = Path.home() / ".swing_regime_alpha.json"
MIN_REGIME_N = 50               # need this many trades before trusting the bucket
TIMING_EDGE_THRESH = 0.001      # alpha ≤ +0.1%/trade => timing adds ~nothing


def load_regime_alpha(path: Path | None = None) -> dict | None:
    """Return {regime: {alpha, n}} from the persisted backtest, or None."""
    path = Path(path or REGIME_ALPHA_FILE)
    try:
        d = json.loads(path.read_text())
    except Exception:
        return None
    return d.get("by_regime", d) or None


@dataclass
class MarketBias:
    bias: str                       # bullish|bearish|neutral|choppy
    risk_regime: str                # risk-on|risk-off|mixed
    long_permission: str            # allowed|reduced|blocked
    short_permission: str           # allowed|reduced|blocked
    aggressive_permission: str      # normal|reduced|paused
    reason: str
    vix: float
    breadth_idx_above_50dma: int    # of the 3 indexes
    curve_spread_pp: float
    data_as_of: str
    fresh: bool
    sources: list[str] = field(default_factory=list)
    timing_advisory: str = ""       # empirical: "timing adds little in this regime"


def _index_trend(px: pd.Series) -> dict:
    last = float(px.dropna().iloc[-1])
    s20, s50, s200 = ind.sma(px, 20), ind.sma(px, 50), ind.sma(px, 200)
    above = {"20": last > s20, "50": last > s50, "200": last > s200}
    rising_short = (not np.isnan(s20) and not np.isnan(s50) and s20 > s50)
    score = sum(above.values()) + (1 if rising_short else 0)   # 0..4
    return {"last": last, "above": above, "score": score,
            "rising_short": rising_short}


def assess(index_prices: dict[str, pd.Series], vix: float,
           curve_spread_pp: float, as_of: datetime,
           sector_prices: dict[str, pd.Series] | None = None,
           regime_alpha: dict | None = None) -> MarketBias:
    fresh = (datetime.today().date() - as_of.date()).days <= 4

    trends = {sym: _index_trend(px) for sym, px in index_prices.items()
              if px is not None and not px.dropna().empty}
    n_idx = max(len(trends), 1)
    breadth = sum(1 for t in trends.values() if t["above"]["50"])
    avg_score = np.mean([t["score"] for t in trends.values()]) if trends else 0

    # sector breadth (optional)
    sec_up = 0
    if sector_prices:
        for px in sector_prices.values():
            if px is not None and not px.dropna().empty:
                t = _index_trend(px)
                sec_up += int(t["above"]["50"])

    high_vix = vix >= 25
    very_high_vix = vix >= 30

    # Core bias from index trend strength.
    if avg_score >= 3 and breadth >= 2 and not high_vix:
        bias, risk = "bullish", "risk-on"
    elif avg_score <= 1 and breadth == 0:
        bias, risk = "bearish", "risk-off"
    elif high_vix or (1 < avg_score < 3):
        bias, risk = "choppy", "mixed"
    else:
        bias, risk = "neutral", "mixed"

    # Permissions.
    if bias == "bullish":
        long_perm, short_perm = "allowed", "blocked"
        agg = "reduced" if high_vix else "normal"
    elif bias == "bearish":
        long_perm = "blocked" if very_high_vix else "reduced"
        short_perm, agg = "allowed", "paused"
    elif bias == "choppy":
        long_perm, short_perm, agg = "reduced", "reduced", "paused"
    else:
        long_perm, short_perm, agg = "reduced", "reduced", "reduced"

    if high_vix and agg == "normal":
        agg = "reduced"

    reason_bits = [f"{breadth}/{n_idx} indexes >50dma",
                   f"avg trend score {avg_score:.1f}/4",
                   f"VIX {vix:.0f}",
                   f"curve {curve_spread_pp:+.2f}pp"]
    if sector_prices:
        reason_bits.append(f"{sec_up}/{len(sector_prices)} sectors >50dma")
    if not fresh:
        reason_bits.append("STALE DATA — no buy-now framing")
        if long_perm == "allowed":
            long_perm = "reduced"
        agg = "paused"

    # Empirical timing advisory: the backtest persists alpha by regime. The
    # backtest's regime is SPY vs its 200dma ("bull"/"bear"); map our bias onto
    # that bucket and warn when the swing rule historically earned ~no alpha.
    timing_advisory = ""
    if regime_alpha:
        reg_key = "bull" if bias in ("bullish", "neutral") else "bear"
        info = regime_alpha.get("by_regime", regime_alpha).get(reg_key)
        if (info and info.get("n", 0) >= MIN_REGIME_N
                and info.get("alpha", 1.0) <= TIMING_EDGE_THRESH):
            timing_advisory = (
                f"Swing-timing alpha in {reg_key} regimes is historically "
                f"{info['alpha']:+.2%}/trade (n={info['n']}) — the rule barely "
                f"beats just being in the market here. Prefer riding existing "
                f"trend trades over initiating new swings.")

    return MarketBias(
        bias=bias, risk_regime=risk, long_permission=long_perm,
        short_permission=short_perm, aggressive_permission=agg,
        reason="; ".join(reason_bits), vix=vix,
        breadth_idx_above_50dma=breadth, curve_spread_pp=curve_spread_pp,
        data_as_of=as_of.date().isoformat(), fresh=fresh,
        sources=["yfinance:SPY/QQQ/IWM", "yfinance:^VIX", "yfinance:^TNX/^IRX"],
        timing_advisory=timing_advisory,
    )


def fetch(years: int = 2) -> MarketBias:
    import yfinance as yf
    syms = INDEXES + SECTORS + ["^VIX", "^TNX", "^IRX"]
    end = datetime.today()
    start = end - timedelta(days=years * 365)
    raw = yf.download(syms, start=start, end=end, auto_adjust=True,
                      progress=False, threads=False, group_by="ticker")

    def close(sym):
        try:
            return raw[sym]["Close"].dropna()
        except Exception:
            return pd.Series(dtype=float)

    idx = {s: close(s) for s in INDEXES}
    sec = {s: close(s) for s in SECTORS}
    vix = float(close("^VIX").iloc[-1]) if not close("^VIX").empty else float("nan")
    tnx = close("^TNX"); irx = close("^IRX")
    curve = (float(tnx.iloc[-1]) - float(irx.iloc[-1])
             if not tnx.empty and not irx.empty else float("nan"))
    as_of = max((v.index[-1] for v in idx.values() if not v.empty),
                default=datetime.today())
    as_of = pd.Timestamp(as_of).to_pydatetime()
    return assess(idx, vix, curve, as_of, sector_prices=sec,
                  regime_alpha=load_regime_alpha())


def format_bias(b: MarketBias) -> str:
    lines = [
        f"  MARKET BIAS: {b.bias.upper()}  |  regime: {b.risk_regime}  "
        f"|  as of {b.data_as_of}{'' if b.fresh else '  (STALE)'}",
        f"  Long: {b.long_permission}  |  Short: {b.short_permission}  "
        f"|  Aggressive: {b.aggressive_permission}",
        f"  {b.reason}",
    ]
    if b.timing_advisory:
        lines.append(f"  ⓘ {b.timing_advisory}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_bias(fetch()))
