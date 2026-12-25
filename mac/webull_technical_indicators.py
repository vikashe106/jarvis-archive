#!/usr/bin/env python3
"""
webull_technical_indicators.py — local technical-indicator engine.

Webull OpenAPI/MCP exposes NO native indicator endpoint (only bars/snapshot, both
quote-gated). So ALL indicators are computed LOCALLY and reproducibly from OHLCV.
Primary source is Webull bars when the Advanced Quotes subscription is active; today
it falls back to yfinance OHLCV (source is always labeled in the output).

Input: a pandas DataFrame indexed by date with columns Open/High/Low/Close/Volume.
Never fabricates missing bars — if data is too short, fields are None.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field


def _ema(s, n):  return s.ewm(span=n, adjust=False).mean()
def _sma(s, n):  return s.rolling(n).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd(close, fast=12, slow=26, sig=9):
    line = _ema(close, fast) - _ema(close, slow)
    signal = _ema(line, sig)
    return line, signal, line - signal


def atr(df, n=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()


def adx(df, n=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    up, dn = h.diff(), -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1/n, adjust=False).mean()
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1/n, adjust=False).mean() / atr_
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1/n, adjust=False).mean() / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False).mean()


def bollinger(close, n=20, k=2):
    mid = _sma(close, n); sd = close.rolling(n).std()
    return mid + k * sd, mid, mid - k * sd


def keltner(df, n=20, k=1.5):
    mid = _ema(df["Close"], n); a = atr(df, n)
    return mid + k * a, mid, mid - k * a


def stochastic(df, n=14, d=3):
    low_n = df["Low"].rolling(n).min(); high_n = df["High"].rolling(n).max()
    k = 100 * (df["Close"] - low_n) / (high_n - low_n).replace(0, np.nan)
    return k, k.rolling(d).mean()


def mfi(df, n=14):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    rmf = tp * df["Volume"]
    pos = rmf.where(tp > tp.shift(), 0.0).rolling(n).sum()
    neg = rmf.where(tp < tp.shift(), 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / neg.replace(0, np.nan))


def obv(df):
    return (np.sign(df["Close"].diff()).fillna(0) * df["Volume"]).cumsum()


def vwap(df):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    return (tp * df["Volume"]).cumsum() / df["Volume"].cumsum().replace(0, np.nan)


# --- indicators matching the Webull screener "Technical Signals" set ---
def cci(df, n=20):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    sma = tp.rolling(n).mean()
    md = (tp - sma).abs().rolling(n).mean()
    return (tp - sma) / (0.015 * md.replace(0, np.nan))


def williams_r(df, n=14):
    hh = df["High"].rolling(n).max(); ll = df["Low"].rolling(n).min()
    return -100 * (hh - df["Close"]) / (hh - ll).replace(0, np.nan)


def momentum(close, n=10):
    return close - close.shift(n)


def roc(close, n=12):
    return (close / close.shift(n) - 1) * 100


def kst(close):
    """Know Sure Thing: smoothed sum of four ROCs (Pring)."""
    r1 = roc(close, 10).rolling(10).mean()
    r2 = roc(close, 15).rolling(10).mean()
    r3 = roc(close, 20).rolling(10).mean()
    r4 = roc(close, 30).rolling(15).mean()
    line = r1 + 2 * r2 + 3 * r3 + 4 * r4
    return line, line.rolling(9).mean()


@dataclass
class TechSnapshot:
    symbol: str
    source: str
    last: float | None = None
    indicators: dict = field(default_factory=dict)
    trend_state: str = "unknown"
    momentum_state: str = "unknown"
    entry_quality: str = "unknown"
    chase_risk: bool = False
    support: float | None = None
    resistance: float | None = None
    stop_reference: float | None = None
    pattern_notes: list = field(default_factory=list)
    caveats: list = field(default_factory=list)


def _last(s):
    try:
        v = float(s.iloc[-1]); return v if np.isfinite(v) else None
    except Exception:
        return None


def technical_snapshot(df: pd.DataFrame, symbol: str = "?", source: str = "yfinance") -> TechSnapshot:
    snap = TechSnapshot(symbol, source)
    if df is None or len(df) < 50:
        snap.caveats.append("insufficient bars (<50) — indicators withheld, NOT fabricated")
        return snap
    c = df["Close"]; snap.last = _last(c)
    ind = snap.indicators
    for n in (5, 10, 20, 50, 100, 200):
        ind[f"sma{n}"] = _last(_sma(c, n))
    for n in (8, 9, 12, 21, 26, 50):
        ind[f"ema{n}"] = _last(_ema(c, n))
    ind["rsi14"] = _last(rsi(c))
    ml, sl, hist = macd(c); ind["macd"], ind["macd_signal"], ind["macd_hist"] = _last(ml), _last(sl), _last(hist)
    ind["atr14"] = _last(atr(df))
    ind["adx14"] = _last(adx(df))
    bu, bm, bl = bollinger(c); ind["bb_upper"], ind["bb_mid"], ind["bb_lower"] = _last(bu), _last(bm), _last(bl)
    ku, km, kl = keltner(df); ind["kc_upper"], ind["kc_lower"] = _last(ku), _last(kl)
    k, dd = stochastic(df); ind["stoch_k"], ind["stoch_d"] = _last(k), _last(dd)
    ind["mfi14"] = _last(mfi(df))
    ind["obv"] = _last(obv(df))
    ind["vwap_session"] = _last(vwap(df.tail(1))) if len(df) else None
    # Webull-screener signal set
    ind["cci20"] = _last(cci(df))
    ind["williams_r14"] = _last(williams_r(df))
    ind["momentum10"] = _last(momentum(c))
    ind["roc12"] = _last(roc(c))
    kl, ks = kst(c); ind["kst"], ind["kst_signal"] = _last(kl), _last(ks)
    # volume / structure
    avgvol = c.index.size and float(df["Volume"].tail(20).mean())
    ind["rel_volume"] = round(float(df["Volume"].iloc[-1]) / avgvol, 2) if avgvol else None
    ind["avg_dollar_vol"] = round(float((c * df["Volume"]).tail(20).mean()), 0)
    hi52, lo52 = float(c.tail(252).max()), float(c.tail(252).min())
    ind["dist_from_52w_high_pct"] = round((snap.last - hi52) / hi52 * 100, 1) if hi52 else None
    ind["dist_from_52w_low_pct"] = round((snap.last - lo52) / lo52 * 100, 1) if lo52 else None
    ind["gap_pct"] = round((df["Open"].iloc[-1] - c.iloc[-2]) / c.iloc[-2] * 100, 2) if len(c) > 1 else None
    # extension from 20EMA in ATR units
    if ind["ema21"] and ind["atr14"]:
        ind["ext_atr_from_ema21"] = round((snap.last - ind["ema21"]) / ind["atr14"], 2)
    # squeeze: BB inside KC
    ind["squeeze"] = bool(ind["bb_upper"] and ind["kc_upper"] and
                          ind["bb_upper"] < ind["kc_upper"] and ind["bb_lower"] > ind["kc_lower"])
    # trend slope of 20SMA (% over 10 bars)
    s20 = _sma(c, 20)
    if len(s20.dropna()) > 10:
        ind["trend_slope_pct"] = round((s20.iloc[-1] - s20.iloc[-11]) / s20.iloc[-11] * 100, 2)

    # --- interpretation ---
    above = sum(1 for n in (20, 50, 200) if ind.get(f"sma{n}") and snap.last > ind[f"sma{n}"])
    snap.trend_state = {3: "strong_uptrend", 2: "uptrend", 1: "mixed", 0: "downtrend"}[above]
    r = ind["rsi14"]
    snap.momentum_state = ("overbought" if r and r >= 70 else "weak" if r and r < 45
                           else "firm" if r and r >= 55 else "neutral")
    ext = ind.get("ext_atr_from_ema21")
    snap.chase_risk = bool((r and r >= 72) or (ext is not None and ext >= 3.0))
    snap.entry_quality = ("chase" if snap.chase_risk else
                          "clean" if snap.trend_state in ("uptrend", "strong_uptrend")
                          and r and 48 <= r <= 65 else "mixed")
    # support/resistance + stop reference
    snap.support = round(min(ind.get("sma20") or snap.last, float(df["Low"].tail(10).min())), 2)
    snap.resistance = round(hi52, 2)
    if ind["atr14"]:
        snap.stop_reference = round(snap.last - 1.5 * ind["atr14"], 2)
    if ind["squeeze"]:
        snap.pattern_notes.append("volatility squeeze (BB inside KC) — breakout watch")
    if ind.get("macd_hist") and ind["macd_hist"] > 0:
        snap.pattern_notes.append("MACD histogram positive")
    return snap


def format_snapshot(s: TechSnapshot) -> str:
    i = s.indicators
    L = [f"  TA {s.symbol}  [src={s.source}]  last={s.last}",
         f"    trend={s.trend_state}  momentum={s.momentum_state}  entry={s.entry_quality}  chase={s.chase_risk}",
         f"    RSI={i.get('rsi14') and round(i['rsi14'],1)}  ADX={i.get('adx14') and round(i['adx14'],1)}  "
         f"ATR={i.get('atr14') and round(i['atr14'],2)}  ext={i.get('ext_atr_from_ema21')}ATR  relVol={i.get('rel_volume')}",
         f"    sup={s.support}  res={s.resistance}  stop_ref={s.stop_reference}  squeeze={i.get('squeeze')}"]
    if s.pattern_notes: L.append("    " + "; ".join(s.pattern_notes))
    for c in s.caveats: L.append(f"    ⓘ {c}")
    return "\n".join(L)


if __name__ == "__main__":
    import sys, warnings; warnings.filterwarnings("ignore")
    import webull_market_data as md
    sym = sys.argv[1] if len(sys.argv) > 1 else "CRWD"
    r = md.get_stock_bars_single(sym, "1d", 250)
    if r.ok:
        print(format_snapshot(technical_snapshot(r.data, sym, r.source)))
    else:
        print(f"bars unavailable: {r.status} ({'; '.join(r.caveats)})")
