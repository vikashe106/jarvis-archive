"""
Walk-forward backtest for the summer 2026 Robinhood taxable strategy.

Compares four weighting schemes on the Signal Hunter target universe
(QQQ, VTV, VBR, XLE, SGOV), rebalanced monthly, with NO look-ahead:
each month's weights are computed only from the trailing estimation window.

  1. target      — static Signal Hunter weights (the plan you're following)
  2. equal       — 1/N (the classic hard-to-beat benchmark, DeMiguel 2009)
  3. naive_ms    — max-Sharpe on raw sample mean/cov (what the old optimizer did)
  4. shrunk_ms   — max-Sharpe on Ledoit-Wolf cov + Bayes-Stein means

Reports CAGR, annual vol, Sharpe, max drawdown, and average monthly turnover.
Turnover matters even commission-free: it proxies estimation-noise churn and,
in a taxable account, realized short-term gains.

Usage: python3 backtest_strategies.py [--window 756] [--start 2021-01-01]
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

from weekly_update import ROBINHOOD_TARGETS, RISK_FREE_RATE, TRADING_DAYS, MAX_WEIGHT
from markowitz_optimizer import shrink_covariance_daily, shrink_returns_bayes_stein

UNIVERSE = list(ROBINHOOD_TARGETS.keys())


def download(tickers: list[str], years: int = 8) -> pd.DataFrame:
    end = datetime.today()
    start = end - timedelta(days=years * 365)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=False, group_by="ticker")
    if isinstance(raw.columns, pd.MultiIndex):
        prices = pd.DataFrame({t: raw[t]["Close"] for t in tickers
                               if t in raw.columns.levels[0]})
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    return prices.dropna()


def max_sharpe_weights(ann_ret: np.ndarray, ann_cov: np.ndarray) -> np.ndarray:
    n = len(ann_ret)

    def neg_sharpe(w):
        r = float(w @ ann_ret)
        v = float(np.sqrt(w @ ann_cov @ w))
        return -(r - RISK_FREE_RATE) / v if v > 1e-12 else 1e6

    res = minimize(neg_sharpe, np.full(n, 1.0 / n), method="SLSQP",
                   bounds=[(0.0, MAX_WEIGHT)] * n,
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0},),
                   options={"ftol": 1e-10, "maxiter": 500})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def walk_forward(prices: pd.DataFrame, window: int) -> dict[str, pd.DataFrame]:
    """Monthly-rebalanced walk-forward. Returns per-strategy DataFrames of
    (date, portfolio return) plus a turnover series."""
    rets = prices.pct_change().dropna()
    month_ends = rets.groupby(rets.index.to_period("M")).tail(1).index

    target_w = np.array([ROBINHOOD_TARGETS[t] for t in prices.columns])
    equal_w = np.full(len(prices.columns), 1.0 / len(prices.columns))

    strategies = ["target", "equal", "naive_ms", "shrunk_ms"]
    port_rets = {s: [] for s in strategies}
    dates = []
    prev_w = {s: None for s in strategies}
    turnover = {s: [] for s in strategies}

    for i, me in enumerate(month_ends[:-1]):
        est = rets.loc[:me].tail(window)
        if len(est) < window:
            continue
        nxt = month_ends[i + 1]
        # Out-of-sample slice: strictly after the estimation cut
        oos = rets.loc[(rets.index > me) & (rets.index <= nxt)]
        if oos.empty:
            continue

        # Weights decided at month-end, from trailing data only
        naive_ret = est.mean().values * TRADING_DAYS
        naive_cov = est.cov().values * TRADING_DAYS
        w_naive = max_sharpe_weights(naive_ret, naive_cov)

        cov_d, _ = shrink_covariance_daily(est)
        bs_ret, _ = shrink_returns_bayes_stein(est, cov_d)
        w_shrunk = max_sharpe_weights(bs_ret.values, cov_d.values * TRADING_DAYS)

        month_w = {"target": target_w, "equal": equal_w,
                   "naive_ms": w_naive, "shrunk_ms": w_shrunk}

        for s, w in month_w.items():
            pr = oos.values @ w
            port_rets[s].extend(pr)
            if prev_w[s] is not None:
                turnover[s].append(0.5 * np.abs(w - prev_w[s]).sum())
            prev_w[s] = w
        dates.extend(oos.index)

    out = {}
    for s in strategies:
        out[s] = pd.Series(port_rets[s], index=dates, name=s)
    return out, {s: float(np.mean(v)) if v else 0.0 for s, v in turnover.items()}


def metrics(r: pd.Series) -> dict:
    cum = (1 + r).prod()
    yrs = len(r) / TRADING_DAYS
    cagr = cum ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = (r.mean() * TRADING_DAYS - RISK_FREE_RATE) / vol if vol > 0 else np.nan
    wealth = (1 + r).cumprod()
    dd = (wealth / wealth.cummax() - 1).min()
    return {"CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": dd}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=TRADING_DAYS * 3,
                   help="Estimation window in trading days (default 3y)")
    args = p.parse_args()

    print(f"Universe: {UNIVERSE}  |  window: {args.window}d  |  monthly rebalance")
    prices = download(UNIVERSE)
    if prices.empty or len(prices) < args.window + TRADING_DAYS:
        print("ERROR: not enough price history (yfinance may be rate-limited).",
              file=sys.stderr)
        return 1
    print(f"Data: {prices.index[0].date()} -> {prices.index[-1].date()} "
          f"({len(prices)} days; OOS starts after first {args.window}d window)")

    series, turnover = walk_forward(prices, args.window)

    print(f"\n{'Strategy':<12}{'CAGR':>9}{'Vol':>9}{'Sharpe':>9}{'MaxDD':>9}"
          f"{'Turnover/mo':>13}")
    print("-" * 61)
    for s, r in series.items():
        m = metrics(r)
        print(f"{s:<12}{m['CAGR']:>8.2%}{m['Vol']:>9.2%}{m['Sharpe']:>9.3f}"
              f"{m['MaxDD']:>9.2%}{turnover[s]:>12.1%}")

    print("\nNotes:")
    print("  - All weights use only trailing data (no look-ahead).")
    print("  - SGOV inception ~May 2020 limits how far back the test reaches.")
    print("  - Short OOS windows are noisy; treat ordering, not exact numbers,")
    print("    as the signal. High naive_ms turnover = estimation-error churn.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
