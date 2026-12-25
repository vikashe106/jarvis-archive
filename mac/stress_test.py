"""
Historical stress tests for the static Signal Hunter target portfolio.

The walk-forward backtest only reaches ~2020 because SGOV is young. Here we
swap short-history ETFs for documented proxies (investing_config.PROXY_MAP,
e.g. SGOV -> BIL) so the SAME target weights can be replayed through real
crisis regimes back to 2008.

Every result that relies on a proxy is labeled. A proxy is economically
similar, not identical — we never present proxied numbers as the real fund's.

Reported per crisis window: total return, max drawdown, annualized vol,
Sharpe, and recovery time (trading days from the trough back to the pre-crisis
peak, if it recovered within the data).

Usage: python3 stress_test.py
"""

from __future__ import annotations

import sys
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

import investing_config as cfg

TRADING_DAYS = cfg.TRADING_DAYS

# Named crisis windows (real, dated regimes).
CRISES = [
    ("2008 GFC",          "2008-09-01", "2009-03-31"),
    ("2018 Q4 selloff",   "2018-10-01", "2018-12-24"),
    ("2020 COVID crash",  "2020-02-19", "2020-04-30"),
    ("2022 rate shock",   "2022-01-01", "2022-10-12"),
    ("2025-26 recent",    "2025-01-01", "2026-06-10"),
]


def resolve_universe(targets: dict[str, float]) -> tuple[dict[str, float], dict[str, str]]:
    """Replace short-history tickers with proxies. Returns (proxied_weights,
    proxy_notes) where proxy_notes maps proxy_ticker -> 'stands in for X'."""
    w, notes = {}, {}
    for tkr, weight in targets.items():
        if tkr in cfg.PROXY_MAP:
            proxy, why = cfg.PROXY_MAP[tkr]
            w[proxy] = w.get(proxy, 0.0) + weight
            notes[proxy] = f"proxy for {tkr} ({why})"
        else:
            w[tkr] = w.get(tkr, 0.0) + weight
    return w, notes


def download(tickers: list[str]) -> pd.DataFrame:
    raw = yf.download(tickers, start="2007-01-01", end=datetime.today(),
                      auto_adjust=True, progress=False, threads=False,
                      group_by="ticker")
    if isinstance(raw.columns, pd.MultiIndex):
        px = pd.DataFrame({t: raw[t]["Close"] for t in tickers
                           if t in raw.columns.levels[0]})
    else:
        px = raw[["Close"]].rename(columns={"Close": tickers[0]})
    return px.dropna(how="all")


def portfolio_series(px: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    cols = [t for t in weights if t in px.columns]
    w = np.array([weights[t] for t in cols])
    w = w / w.sum()
    rets = px[cols].pct_change().dropna()
    daily = rets @ w
    return (1 + daily).cumprod()


def window_metrics(wealth: pd.Series, start: str, end: str) -> dict | None:
    seg = wealth.loc[(wealth.index >= start) & (wealth.index <= end)]
    if len(seg) < 5:
        return None
    rets = seg.pct_change().dropna()
    total = seg.iloc[-1] / seg.iloc[0] - 1
    vol = rets.std() * np.sqrt(TRADING_DAYS)
    sharpe = (rets.mean() * TRADING_DAYS - cfg.RISK_FREE_FALLBACK) / vol if vol > 0 else np.nan
    dd_series = seg / seg.cummax() - 1
    max_dd = dd_series.min()

    # Recovery: from the pre-crisis peak, days until wealth regains it.
    peak_val = seg.iloc[0]
    trough_idx = seg.idxmin()
    after = wealth.loc[wealth.index >= trough_idx]
    recovered = after[after >= peak_val]
    if len(recovered):
        rec_days = wealth.loc[(wealth.index >= trough_idx) &
                              (wealth.index <= recovered.index[0])].shape[0]
        rec = f"{rec_days}d"
    else:
        rec = "not yet"
    return {"total": total, "max_dd": max_dd, "vol": vol,
            "sharpe": sharpe, "recovery": rec}


def main() -> int:
    targets = cfg.TAXABLE.targets
    proxied, notes = resolve_universe(targets)

    print("=" * 74)
    print("  STRESS TEST — static Signal Hunter taxable target portfolio")
    print("=" * 74)
    print(f"  Strategic weights: {targets}")
    if notes:
        print("  Proxy substitutions (results labeled):")
        for proxy, note in notes.items():
            print(f"    {proxy}: {note}")

    px = download(list(proxied.keys()))
    if px.empty:
        print("ERROR: no price data (yfinance rate limit?). Retry shortly.",
              file=sys.stderr)
        return 1
    wealth = portfolio_series(px, proxied)
    data_start = wealth.index[0].date()
    used_proxy = bool(notes)
    tag = " *" if used_proxy else ""

    print(f"  Data available from: {data_start}"
          f"{'  (* = proxy-extended history)' if used_proxy else ''}")
    print(f"\n  {'Crisis':<20}{'Return':>9}{'MaxDD':>9}{'Vol':>9}"
          f"{'Sharpe':>8}{'Recovery':>10}")
    print("  " + "-" * 66)
    for name, s, e in CRISES:
        m = window_metrics(wealth, s, e)
        if m is None:
            print(f"  {name:<20}{'— no data in window (pre-inception) —':>46}")
            continue
        print(f"  {name+tag:<20}{m['total']:>8.1%}{m['max_dd']:>9.1%}"
              f"{m['vol']:>9.1%}{m['sharpe']:>8.2f}{m['recovery']:>10}")

    print("\n  Notes:")
    print("  - '*' rows use the SGOV->BIL proxy; BIL is a near-identical 0-3mo")
    print("    T-bill fund, so the cash sleeve's behavior is representative,")
    print("    not exact. Equity sleeves (QQQ/VTV/VBR/XLE) are the real funds.")
    print("  - Sharpe uses a flat 4% rf across all eras (simplification).")
    print("  - This is regime stress context, not a forecast.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
