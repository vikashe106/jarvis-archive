"""
One-screen market context snapshot for weekly investing decisions.

Pulls everything from Yahoo in one pass and prints:

  [1] Index health  — SPY/QQQ vs 50/200-day MAs, drawdown from all-time high
  [2] Volatility    — VIX level vs its common regime buckets
  [3] Rates         — 13-wk and 10-yr yields, curve spread (inversion check)
  [4] Momentum      — 1/3/6/12-month total returns for the target universe
  [5] Verdict       — simple rules-based regime read (trend + vol + curve)

This is context, not a timing signal: the weekly plan deploys cash on
schedule regardless. The verdict exists to set expectations (and to inform
the separate agentic sandbox), not to skip a deposit buy.

Usage: python3 market_context.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from weekly_update import ROBINHOOD_TARGETS

INDEXES = ["SPY", "QQQ"]
RATES = {"^IRX": "13-week T-bill", "^TNX": "10-year Treasury"}
VIX = "^VIX"


def fetch(tickers: list[str], days: int = 420) -> pd.DataFrame:
    end = datetime.today()
    start = end - timedelta(days=days)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=False, group_by="ticker")
    if isinstance(raw.columns, pd.MultiIndex):
        out = pd.DataFrame({t: raw[t]["Close"] for t in tickers
                            if t in raw.columns.levels[0]})
    else:
        out = raw[["Close"]].rename(columns={"Close": tickers[0]})
    return out.dropna(how="all")


def trailing_return(s: pd.Series, days: int) -> float:
    s = s.dropna()
    if len(s) <= days:
        return np.nan
    return float(s.iloc[-1] / s.iloc[-1 - days] - 1)


def main() -> int:
    universe = list(ROBINHOOD_TARGETS.keys())
    px = fetch(INDEXES + universe + list(RATES.keys()) + [VIX])
    asof = px.index[-1].date()

    print("=" * 70)
    print(f"  MARKET CONTEXT — {asof}")
    print("=" * 70)

    # [1] index trend health
    print("\n[1] INDEX TREND")
    trend_score = 0
    for t in INDEXES:
        s = px[t].dropna()
        last, ma50, ma200 = s.iloc[-1], s.tail(50).mean(), s.tail(200).mean()
        dd = last / s.max() - 1
        above50, above200 = last > ma50, last > ma200
        trend_score += int(above50) + int(above200)
        print(f"  {t}: ${last:,.2f}  | {'>' if above50 else '<'}50dma "
              f"{'>' if above200 else '<'}200dma | drawdown {dd:+.1%} from 1y high")

    # [2] volatility
    print("\n[2] VOLATILITY")
    vix = float(px[VIX].dropna().iloc[-1])
    if vix < 15:
        vix_read, vol_calm = "calm/complacent", True
    elif vix < 20:
        vix_read, vol_calm = "normal", True
    elif vix < 28:
        vix_read, vol_calm = "elevated — choppy tape", False
    else:
        vix_read, vol_calm = "stressed — expect large swings", False
    print(f"  VIX: {vix:.1f}  ({vix_read})")

    # [3] rates / curve
    print("\n[3] RATES")
    irx = float(px["^IRX"].dropna().iloc[-1])
    tnx = float(px["^TNX"].dropna().iloc[-1])
    spread = tnx - irx
    print(f"  13-wk T-bill: {irx:.2f}%   10-yr: {tnx:.2f}%   "
          f"10y-3m spread: {spread:+.2f}pp "
          f"({'inverted — historical recession signal' if spread < 0 else 'normal slope'})")
    print(f"  (SGOV currently yields ~{irx:.1f}% — your cash sleeve's hurdle rate)")

    # [4] universe momentum
    print("\n[4] TARGET UNIVERSE MOMENTUM (total return)")
    print(f"  {'Ticker':<7}{'1mo':>8}{'3mo':>8}{'6mo':>8}{'12mo':>8}")
    for t in universe:
        s = px[t]
        r = [trailing_return(s, d) for d in (21, 63, 126, 252)]
        cells = "".join(f"{x:>8.1%}" if not np.isnan(x) else f"{'n/a':>8}" for x in r)
        print(f"  {t:<7}{cells}")

    # [4b] fundamentals (context, not a signal)
    print("\n[4b] FUNDAMENTAL CONTEXT (expense ratio / yield / tilt)")
    try:
        from fundamentals import get_etf_fundamentals, format_panel
        funds = get_etf_fundamentals(universe)
        print(format_panel(funds))
    except Exception as e:
        print(f"  [unavailable] fundamentals layer error: {e}")

    # [5] verdict
    print("\n[5] REGIME READ (rules-based, for expectations only)")
    if trend_score >= 3 and vol_calm:
        verdict = "Risk-on: uptrend intact, vol contained."
    elif trend_score >= 3:
        verdict = "Uptrend but volatile: expect chop; stick to schedule."
    elif trend_score <= 1 and not vol_calm:
        verdict = "Risk-off: downtrend + elevated vol. DCA keeps buying cheaper."
    else:
        verdict = "Mixed/transitional: no clean trend. Schedule > opinion."
    if spread < 0:
        verdict += " Curve inverted: late-cycle caution on 12-24mo horizon."
    print(f"  {verdict}")
    print(f"  Reminder: weekly deposits go in regardless — this read is for")
    print(f"  expectations and the agentic sandbox, not for timing the plan.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
