"""
Lightweight technical indicators for the swing engine. Pure functions on
pandas Series/DataFrames so everything downstream is testable without network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> float:
    s = s.dropna()
    return float(s.tail(n).mean()) if len(s) >= n else float("nan")


def ema_series(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> float:
    s = s.dropna()
    if len(s) < n + 1:
        return float("nan")
    delta = s.diff().dropna()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return float(out.iloc[-1])


def macd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
    s = s.dropna()
    if len(s) < slow + signal:
        return {"macd": float("nan"), "signal": float("nan"), "hist": float("nan")}
    macd_line = ema_series(s, fast) - ema_series(s, slow)
    sig = ema_series(macd_line, signal)
    return {"macd": float(macd_line.iloc[-1]), "signal": float(sig.iloc[-1]),
            "hist": float(macd_line.iloc[-1] - sig.iloc[-1])}


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> float:
    df = pd.concat([high, low, close], axis=1).dropna()
    if len(df) < n + 1:
        return float("nan")
    h, l, c = df.iloc[:, 0], df.iloc[:, 1], df.iloc[:, 2]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / n, adjust=False).mean().iloc[-1])


def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> float:
    df = pd.concat([high, low, close], axis=1).dropna()
    if len(df) < 2 * n:
        return float("nan")
    h, l, c = df.iloc[:, 0], df.iloc[:, 1], df.iloc[:, 2]
    up = h.diff()
    dn = -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1 / n, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return float(dx.ewm(alpha=1 / n, adjust=False).mean().iloc[-1])


def trailing_return(s: pd.Series, days: int) -> float:
    s = s.dropna()
    if len(s) <= days:
        return float("nan")
    return float(s.iloc[-1] / s.iloc[-1 - days] - 1)


def dist_from_high(s: pd.Series, lookback: int = 252) -> float:
    s = s.dropna().tail(lookback)
    if s.empty:
        return float("nan")
    return float(s.iloc[-1] / s.max() - 1)


def relative_strength(stock: pd.Series, bench: pd.Series, days: int = 63) -> float:
    """Stock return minus benchmark return over `days` (positive = leader)."""
    rs_stock = trailing_return(stock, days)
    rs_bench = trailing_return(bench, days)
    if np.isnan(rs_stock) or np.isnan(rs_bench):
        return float("nan")
    return rs_stock - rs_bench


def volume_ratio(volume: pd.Series, n: int = 20) -> float:
    v = volume.dropna()
    if len(v) < n + 1:
        return float("nan")
    avg = v.tail(n).mean()
    return float(v.iloc[-1] / avg) if avg > 0 else float("nan")
