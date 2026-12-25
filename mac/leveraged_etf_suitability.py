#!/usr/bin/env python3
"""
leveraged_etf_suitability.py — Leveraged-ETF Suitability Score (0-100) for Jarvis.

Leveraged ETFs reset DAILY: over multi-day holds, compounding + volatility drag +
path dependency + tracking error make them diverge from the stated 2x/3x multiple.
So suitability is NOT just "is the trend up" — it is "is the trend up AND clean AND
liquid AND not choppy AND not extended, such that a SHORT tactical hold survives the
decay tax." This module scores exactly that and enforces the house rules:

  * 3x requires a STRONGER setup than 2x: a 3x ETF must score >= 80 (else downgrade
    to the 2x sibling, an unlevered ETF, or an individual stock).
  * Choppy / neutral / risk-off regime  -> leveraged exposure cut or blocked.
  * Worst-case loss is shown MAGNIFIED by the leverage multiple.

Data: yfinance OHLCV (the research-layer source). Regime: market_bias.py. The score
is decision-support, NOT alpha — timing edge in bull regimes is ~0 (honest ledger).
Live spread/L2/execution-quality is a SEPARATE Phase-2 (RTH) check, layered on later.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

# Leveraged-ETF reference table: multiple + underlying proxy for relative-strength.
# (Underlying proxy is the unlevered index/sector ETF the leveraged fund tracks.)
LETF_TABLE = {
    "TQQQ": (3, "QQQ", "Nasdaq-100"),     "QLD": (2, "QQQ", "Nasdaq-100"),
    "UPRO": (3, "SPY", "S&P 500"),        "SSO": (2, "SPY", "S&P 500"),
    "SOXL": (3, "SOXX", "Semiconductors"),"USD": (2, "SOXX", "Semiconductors"),
    "TECL": (3, "XLK", "Technology"),     "ROM": (2, "XLK", "Technology"),
    "FNGU": (3, "QQQ", "FANG+"),          "LABU": (3, "XBI", "Biotech"),
    "TNA": (3, "IWM", "Small-cap R2000"), "UWM": (2, "IWM", "Small-cap R2000"),
    "NAIL": (3, "XHB", "Homebuilders"),   "ERX": (2, "XLE", "Energy"),
    "DPST": (3, "KRE", "Regional banks"),
}


@dataclass
class LetfScore:
    symbol: str
    leverage: int
    underlying: str
    sector: str
    last: float | None
    score: int                       # 0-100 suitability
    verdict: str                     # ACCEPTABLE | SMALLER_SIZE | WATCH | AVOID
    components: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)
    blocks: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Technicals (self-contained; no external TA dependency surprises)
# --------------------------------------------------------------------------- #
def _rsi(close: pd.Series, n: int = 14) -> float:
    d = close.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    rs = up / dn.replace(0, np.nan)
    return float((100 - 100 / (1 + rs)).iloc[-1])


def _atr_pct(df: pd.DataFrame, n: int = 14) -> float:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.rolling(n).mean().iloc[-1] / c.iloc[-1] * 100)


def _adx(df: pd.DataFrame, n: int = 14) -> float:
    h, l, c = df["High"], df["Low"], df["Close"]
    up, dn = h.diff(), -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = pd.Series(tr).rolling(n).mean()
    pdi = 100 * pd.Series(plus, index=df.index).rolling(n).mean() / atr
    mdi = 100 * pd.Series(minus, index=df.index).rolling(n).mean() / atr
    dx = (100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan))
    return float(dx.rolling(n).mean().iloc[-1])


def _fetch(sym: str, period: str = "1y") -> pd.DataFrame | None:
    try:
        import yfinance as yf
        df = yf.Ticker(sym).history(period=period, auto_adjust=False)
        if df is None or len(df) < 60:
            return None
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_letf(sym: str, regime_bias: str = "bullish", vix: float | None = None) -> LetfScore:
    sym = sym.upper()
    lev, under, sector = LETF_TABLE.get(sym, (None, None, "unknown"))
    df = _fetch(sym)
    if df is None or lev is None:
        return LetfScore(sym, lev or 0, under or "?", sector, None, 0, "AVOID",
                         reasons=["no data / not in leveraged-ETF table"],
                         blocks=["unscoreable"])

    c = df["Close"]
    last = float(c.iloc[-1])
    sma20 = float(c.rolling(20).mean().iloc[-1])
    sma50 = float(c.rolling(50).mean().iloc[-1])
    sma200 = float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else float(c.rolling(100).mean().iloc[-1])
    rsi = _rsi(c)
    atrp = _atr_pct(df)
    adx = _adx(df)
    ext20 = (last / sma20 - 1) * 100                       # % above 20DMA (extension)
    advd = float((df["Close"] * df["Volume"]).rolling(20).mean().iloc[-1]) / 1e6  # $M ADV
    # relative strength vs underlying (20d)
    und = _fetch(under, "3mo")
    rs20 = None
    if und is not None and len(und) > 21:
        rs20 = ((c.iloc[-1] / c.iloc[-21]) - (und["Close"].iloc[-1] / und["Close"].iloc[-21])) * 100

    comp = {}
    # 1) Regime alignment (0-25) — the dominant gate for leveraged longs
    if regime_bias == "bullish":
        comp["regime"] = 25
    elif regime_bias in ("neutral", "choppy", "mixed"):
        comp["regime"] = 8
    else:
        comp["regime"] = 0
    # 2) Trend strength / structure (0-25): ADX + price > SMAs stack
    trend = 0
    trend += min(15, max(0, (adx - 15) / 25 * 15)) if not np.isnan(adx) else 0
    trend += 5 if last > sma20 else 0
    trend += 3 if last > sma50 else 0
    trend += 2 if last > sma200 else 0
    comp["trend"] = round(trend)
    # 3) Momentum quality (0-15): RSI in the constructive 50-68 band, RS positive
    mom = 0
    if 50 <= rsi <= 68: mom += 9
    elif 45 <= rsi < 50 or 68 < rsi <= 72: mom += 5
    elif rsi > 75: mom += 0           # overbought -> decay risk on a leveraged name
    else: mom += 2
    if rs20 is not None and rs20 > 0: mom += 6
    comp["momentum"] = mom
    # 4) NOT-extended (0-15): leveraged ETFs punish chasing extension hardest
    if ext20 <= 4: comp["extension"] = 15
    elif ext20 <= 8: comp["extension"] = 10
    elif ext20 <= 12: comp["extension"] = 5
    else: comp["extension"] = 0
    # 5) Liquidity / tradability (0-10): ADV in $M
    if advd >= 300: comp["liquidity"] = 10
    elif advd >= 100: comp["liquidity"] = 8
    elif advd >= 30: comp["liquidity"] = 5
    elif advd >= 10: comp["liquidity"] = 2
    else: comp["liquidity"] = 0
    # 6) Volatility / decay penalty (0-10): high ATR% + higher leverage = more drag
    vol_pen = 10
    if atrp > 6: vol_pen -= 5
    elif atrp > 4: vol_pen -= 3
    elif atrp > 3: vol_pen -= 1
    if vix and vix >= 22: vol_pen -= 3
    if lev == 3: vol_pen -= 2          # 3x carries structurally more decay
    comp["vol_decay"] = max(0, vol_pen)

    score = int(sum(comp.values()))

    reasons, blocks = [], []
    # Hard blocks / regime rules
    if regime_bias in ("risk-off", "bearish"):
        blocks.append("risk-off/bearish regime — no leveraged long ETFs")
    if regime_bias in ("neutral", "choppy", "mixed"):
        reasons.append("non-trending regime — leveraged exposure capped/cut")
    if advd < 30:
        blocks.append(f"liquidity thin (${advd:.0f}M ADV) — execution/decay risk")
    if ext20 > 12:
        reasons.append(f"extended {ext20:.1f}% over 20DMA — chase risk magnified by {lev}x")
    if rsi > 75:
        reasons.append(f"RSI {rsi:.0f} overbought — leveraged mean-reversion risk")

    # Verdict bands
    if blocks:
        verdict = "AVOID"
    elif score >= 85:
        verdict = "ACCEPTABLE"
    elif score >= 70:
        verdict = "SMALLER_SIZE"
    elif score >= 50:
        verdict = "WATCH"
    else:
        verdict = "AVOID"

    # 3x extra rule: must clear 80 or it is NOT acceptable as a 3x
    if lev == 3 and verdict == "ACCEPTABLE" and score < 80:
        verdict = "SMALLER_SIZE"
    if lev == 3 and score < 80 and verdict in ("ACCEPTABLE", "SMALLER_SIZE"):
        reasons.append(f"3x rule: score {score} < 80 — prefer 2x sibling/unlevered/stock")

    return LetfScore(
        sym, lev, under, sector, round(last, 2), score, verdict,
        components=comp,
        metrics={"rsi": round(rsi, 1), "adx": round(adx, 1), "atr_pct": round(atrp, 2),
                 "ext_vs_sma20_pct": round(ext20, 1), "adv_usd_m": round(advd, 0),
                 "rs20_vs_underlying_pct": None if rs20 is None else round(rs20, 1),
                 "sma20": round(sma20, 2), "sma50": round(sma50, 2)},
        reasons=reasons, blocks=blocks,
    )


def worst_case(entry: float, stop: float, leverage: int, dollars: float) -> dict:
    """Magnified worst-case: ETF stop distance, implied underlying move, $ risk, and
    a gap-down scenario (2x the stop distance) to show leveraged tail risk."""
    stop_pct = (entry - stop) / entry * 100
    under_move = stop_pct / leverage            # approx underlying move to hit ETF stop
    qty = dollars / entry
    risk = qty * (entry - stop)
    gap = qty * entry * (2 * stop_pct / 100)    # if it gaps ~2x the stop against you
    return {"etf_stop_pct": round(stop_pct, 2), "implied_underlying_move_pct": round(under_move, 2),
            "max_dollar_risk": round(risk, 2), "gap_2x_loss": round(gap, 2)}


def rank_universe(symbols=None, regime_bias="bullish", vix=None) -> list[LetfScore]:
    symbols = symbols or list(LETF_TABLE)
    out = [score_letf(s, regime_bias, vix) for s in symbols]
    return sorted(out, key=lambda x: x.score, reverse=True)


if __name__ == "__main__":
    import sys
    bias = "bullish"
    try:
        import market_bias as mb
        b = mb.market_bias()
        bias = getattr(b, "bias", bias)
    except Exception:
        pass
    syms = sys.argv[1:] or None
    print(f"=== LEVERAGED-ETF SUITABILITY  (regime={bias}) ===")
    print(f"{'sym':5} {'lev':>3} {'score':>5} {'verdict':12} {'last':>8} {'adx':>5} {'rsi':>5} "
          f"{'ext%':>6} {'adv$M':>6} {'rs20':>6}  underlying")
    for r in rank_universe(syms, bias):
        m = r.metrics
        print(f"{r.symbol:5} {r.leverage:>2}x {r.score:>5} {r.verdict:12} "
              f"{(r.last or 0):>8.2f} {m.get('adx',0):>5.1f} {m.get('rsi',0):>5.1f} "
              f"{m.get('ext_vs_sma20_pct',0):>6.1f} {m.get('adv_usd_m',0):>6.0f} "
              f"{str(m.get('rs20_vs_underlying_pct')):>6}  {r.sector}")
        if r.blocks:
            print(f"        BLOCK: {'; '.join(r.blocks)}")
