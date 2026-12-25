"""
Monte Carlo projection of a taxable account with weekly deposits.

Models the REAL cash-flow schedule — current settled cash invested now, plus
weekly deposits — then lets the portfolio ride to the
12- and 24-month horizons (matching the sub-portfolio's stated 12-24 mo
horizon) with no further contributions.

Method: stationary block bootstrap of HISTORICAL WEEKLY RETURNS of the
Signal-Hunter-weighted target portfolio (QQQ/VTV/VBR/XLE/SGOV). Resampling
real return blocks (default 4 weeks) preserves fat tails, volatility
clustering, and short-run autocorrelation that a normal-distribution Monte
Carlo would erase. The cost: the simulation can only produce regimes that
exist somewhere in the lookback window.

Usage:
  python3 monte_carlo_summer.py [--start-cash 1000] [--weekly 100]
                                [--weeks 8] [--paths 10000] [--block 4]
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from weekly_update import ROBINHOOD_TARGETS

TRADING_DAYS = 252
WEEKS_PER_YEAR = 52


def weekly_portfolio_returns(years: int = 6) -> pd.Series:
    """Historical weekly returns of the fixed-weight target portfolio."""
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
    w = np.array([ROBINHOOD_TARGETS[t] for t in prices.columns])
    w = w / w.sum()                     # renormalize in case a ticker dropped
    weekly_px = prices.resample("W-FRI").last().dropna()
    rets = (weekly_px.pct_change().dropna() @ w)
    return rets


def block_bootstrap(rets: np.ndarray, n_weeks: int, n_paths: int,
                    block: int, rng: np.random.Generator) -> np.ndarray:
    """Sample (n_paths, n_weeks) weekly returns in contiguous blocks."""
    n = len(rets)
    n_blocks = int(np.ceil(n_weeks / block))
    starts = rng.integers(0, n - block, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :])
    return rets[idx.reshape(n_paths, -1)[:, :n_weeks]]


def simulate(rets_hist: pd.Series, start_cash: float, weekly_dep: float,
             dep_weeks: int, horizon_weeks: int, n_paths: int,
             block: int, seed: int = 42) -> np.ndarray:
    """Wealth paths: invest start_cash at t=0, add weekly_dep for dep_weeks,
    then coast. Returns (n_paths, horizon_weeks+1) wealth array."""
    rng = np.random.default_rng(seed)
    R = block_bootstrap(rets_hist.values, horizon_weeks, n_paths, block, rng)
    wealth = np.empty((n_paths, horizon_weeks + 1))
    wealth[:, 0] = start_cash
    for t in range(horizon_weeks):
        dep = weekly_dep if t < dep_weeks else 0.0
        wealth[:, t + 1] = (wealth[:, t] + dep) * (1.0 + R[:, t])
    return wealth


def describe(wealth_at: np.ndarray, contributed: float, label: str) -> None:
    pct = np.percentile(wealth_at, [5, 25, 50, 75, 95])
    p_loss = float((wealth_at < contributed).mean())
    print(f"\n  {label}  (total contributed: ${contributed:,.2f})")
    print(f"    5th pct : ${pct[0]:>9,.2f}   (bad-luck case)")
    print(f"    25th pct: ${pct[1]:>9,.2f}")
    print(f"    median  : ${pct[2]:>9,.2f}")
    print(f"    75th pct: ${pct[3]:>9,.2f}")
    print(f"    95th pct: ${pct[4]:>9,.2f}   (good-luck case)")
    print(f"    P(below contributions): {p_loss:.1%}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start-cash", type=float, default=1000)
    p.add_argument("--weekly", type=float, default=100.0,
                   help="Weekly deposit to taxable ")
    p.add_argument("--weeks", type=int, default=8,
                   help="weekly deposits remaining")
    p.add_argument("--paths", type=int, default=10000)
    p.add_argument("--block", type=int, default=4,
                   help="Bootstrap block length in weeks")
    args = p.parse_args()

    print(f"Target portfolio: {ROBINHOOD_TARGETS}")
    rets = weekly_portfolio_returns()
    mu_w, sd_w = rets.mean(), rets.std()
    print(f"History: {len(rets)} weeks  |  weekly mu={mu_w:.3%}, sd={sd_w:.3%} "
          f"(ann. ~{mu_w*WEEKS_PER_YEAR:.1%} / {sd_w*np.sqrt(WEEKS_PER_YEAR):.1%})")
    print(f"Plan: ${args.start_cash:.2f} now + ${args.weekly:.0f}/wk x "
          f"{args.weeks} deposits, {args.paths:,} bootstrap paths, "
          f"block={args.block}w")

    horizon = WEEKS_PER_YEAR * 2
    wealth = simulate(rets, args.start_cash, args.weekly, args.weeks,
                      horizon, args.paths, args.block)
    contributed = args.start_cash + args.weekly * args.weeks

    describe(wealth[:, args.weeks],       contributed, f"End of summer (wk {args.weeks})")
    describe(wealth[:, WEEKS_PER_YEAR],   contributed, "12 months")
    describe(wealth[:, horizon],          contributed, "24 months")

    print("\nNotes:")
    print("  - Bootstrap resamples 2020-2026 history: outcomes outside that")
    print("    regime (e.g. a 2008-style crash) are underrepresented.")
    print("  - Taxes on dividends/gains and deposit-timing slippage ignored.")
    print("  - During the deposit phase, dollar-cost averaging means early")
    print("    drawdowns barely dent terminal wealth — most dollars arrive late.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
