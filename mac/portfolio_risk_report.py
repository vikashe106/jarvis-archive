"""
Risk decomposition report for the Signal Hunter target portfolio.

Dollar weights are NOT risk weights: a 15% sleeve of a volatile, correlated
asset can drive more of the portfolio's variance than a 25% sleeve of a calm
one. This report shows where the risk actually lives:

  - correlation matrix (shrunk) of the target universe
  - per-asset risk contribution:  RC_i = w_i * (Sigma w)_i / (w' Sigma w)
    (these sum to 100% of portfolio variance by Euler decomposition)
  - diversification ratio:  DR = (w'sigma) / sqrt(w'Sigma w)
    (1.0 = no diversification benefit; higher = more)
  - historical weekly 95% VaR / CVaR of the target-weighted portfolio

Usage: python3 portfolio_risk_report.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from weekly_update import ROBINHOOD_TARGETS, TRADING_DAYS
from markowitz_optimizer import shrink_covariance_daily


def load_returns(years: int = 5) -> pd.DataFrame:
    tickers = list(ROBINHOOD_TARGETS.keys())
    end = datetime.today()
    start = end - timedelta(days=years * 365)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=False, group_by="ticker")
    if isinstance(raw.columns, pd.MultiIndex):
        prices = pd.DataFrame({t: raw[t]["Close"] for t in tickers
                               if t in raw.columns.levels[0]}).dropna()
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]}).dropna()
    if prices.empty:
        raise RuntimeError("No price data (yfinance rate limit?). Retry shortly.")
    return prices.pct_change().dropna()


def main() -> int:
    rets = load_returns()
    syms = list(rets.columns)
    w = np.array([ROBINHOOD_TARGETS[s] for s in syms])
    w = w / w.sum()

    cov_d, delta = shrink_covariance_daily(rets)
    cov = cov_d.values * TRADING_DAYS
    vols = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vols, vols)

    port_var = float(w @ cov @ w)
    port_vol = np.sqrt(port_var)
    mctr = cov @ w                       # marginal contribution to variance
    rc = w * mctr / port_var             # Euler shares, sum to 1
    dr = float(w @ vols) / port_vol

    print("=" * 70)
    print(f"  RISK DECOMPOSITION — Signal Hunter target portfolio")
    print(f"  Window: {rets.index[0].date()} -> {rets.index[-1].date()}  "
          f"(LW shrink delta={delta:.3f})")
    print("=" * 70)

    print("\n[1] CORRELATION MATRIX (annualized, shrunk)")
    cdf = pd.DataFrame(corr, index=syms, columns=syms)
    print(cdf.round(2).to_string())

    print(f"\n[2] RISK CONTRIBUTIONS   (portfolio vol: {port_vol:.2%}/yr)")
    print(f"  {'Asset':<7}{'$ weight':>10}{'asset vol':>11}{'risk share':>12}")
    print("  " + "-" * 40)
    order = np.argsort(-rc)
    for i in order:
        print(f"  {syms[i]:<7}{w[i]:>9.1%}{vols[i]:>10.1%}{rc[i]:>11.1%}")
    print(f"\n  Diversification ratio: {dr:.2f} "
          f"(weighted avg vol {float(w @ vols):.2%} vs portfolio {port_vol:.2%})")

    # Historical weekly VaR/CVaR of the fixed-weight portfolio
    weekly = (1 + rets @ w).resample("W-FRI").prod() - 1
    weekly = weekly.dropna()
    var95 = float(np.percentile(weekly, 5))
    cvar95 = float(weekly[weekly <= var95].mean())
    print(f"\n[3] TAIL RISK (historical weekly, {len(weekly)} weeks)")
    print(f"  95% VaR : {var95:.2%}   (1-in-20 bad week is at least this bad)")
    print(f"  95% CVaR: {cvar95:.2%}   (average of those worst weeks)")
    print(f"  On a $1,000 balance: VaR ${-var95*1000:.0f}, "
          f"CVaR ${-cvar95*1000:.0f} in a bad week.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
