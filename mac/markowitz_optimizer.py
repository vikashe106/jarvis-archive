"""
Markowitz mean-variance portfolio optimizer tailored to a Robinhood portfolio.

Risk profile: Moderate
  - Risk-free rate:        4.0%
  - Target annual return:  9.5%   (midpoint of 8%-11% band)
  - Max single-asset wt:   30%
  - Min single-asset wt:   0%
  - No short selling
  - Optimization priority: maximize risk-adjusted return

Universe = current Robinhood holdings (NVDA, PLTR, TSLA) + broad-market ETFs
(SPY, QQQ, AGG, BND) so the optimizer has room to diversify when new capital
is deployed.

Outputs:
  - Console tables (holdings, current metrics, optimized allocation, side-by-side)
  - efficient_frontier.png
  - optimized_allocation.csv
  - plain-English summary printed at the end
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")  # headless-safe; remove if running interactively
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

RISK_PROFILE = "Moderate"
RISK_FREE_RATE = 0.04
TARGET_RETURN = 0.095          # midpoint of 8%-11% Moderate band
MAX_WEIGHT = 0.30
MIN_WEIGHT = 0.00
ALLOW_SHORTS = False

# Shrinkage of the Markowitz inputs. Raw 5y sample means + covariances are
# extremely noisy, and the optimizer "error-maximizes" by piling into whatever
# had the best trailing run (here: NVDA/PLTR/TSLA). Shrinkage pulls those
# inputs toward a structured prior so the weights are stabler and far less of a
# pure momentum bet. Set False to see the naive (overfit) result for comparison.
USE_SHRINKAGE = True

LOOKBACK_YEARS = 5
END_DATE = datetime.today()
START_DATE = END_DATE - timedelta(days=LOOKBACK_YEARS * 365)

# Current holdings: fill in, or leave empty.
ROBINHOOD_HOLDINGS: list[dict] = []
CASH_BALANCE = 1000.0   # example

# Additional tickers added to the optimization universe (zero current weight,
# but eligible for allocation when new capital is deployed). This is the
# Signal Hunter target universe for the taxable account, plus SPY/AGG as
# diversifying references the optimizer may prefer.
ADDITIONAL_TICKERS = [
    {"symbol": "QQQ",  "name": "Invesco QQQ (Nasdaq-100)"},
    {"symbol": "VTV",  "name": "Vanguard Value ETF"},
    {"symbol": "VBR",  "name": "Vanguard Small-Cap Value"},
    {"symbol": "XLE",  "name": "Energy Select Sector SPDR"},
    {"symbol": "SGOV", "name": "iShares 0-3 Month Treasury"},
    {"symbol": "SPY",  "name": "SPDR S&P 500 ETF"},
    {"symbol": "AGG",  "name": "iShares Core US Aggregate Bond"},
]

TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# Data ingestion
# --------------------------------------------------------------------------- #

def fetch_live_risk_free(default: float = RISK_FREE_RATE) -> float:
    """
    Live 13-week T-bill yield (^IRX, quoted in %) as the risk-free rate.
    A stale hardcoded rf silently distorts every Sharpe ratio and the CML
    tangency point, so refresh it each run; fall back to `default` if Yahoo
    is unavailable or returns something implausible.
    """
    try:
        d = yf.download("^IRX", period="5d", progress=False,
                        auto_adjust=False, threads=False)
        y = float(np.asarray(d["Close"]).ravel()[-1]) / 100.0
        if 0.0 <= y <= 0.10:
            return y
    except Exception:
        pass
    return default


def get_robinhood_holdings() -> pd.DataFrame:
    """Return current Robinhood holdings as a DataFrame with market values + weights."""
    cols = ["symbol", "name", "shares", "price", "market_value", "weight"]
    if not ROBINHOOD_HOLDINGS:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(ROBINHOOD_HOLDINGS)
    df["market_value"] = df["shares"] * df["price"]
    total_equity = df["market_value"].sum()
    df["weight"] = df["market_value"] / total_equity if total_equity > 0 else 0.0
    return df[cols]


def build_universe(holdings: pd.DataFrame) -> pd.DataFrame:
    """Combine RH holdings with additional ETFs into the optimization universe."""
    held = holdings[["symbol", "name"]].copy()
    held["held"] = True
    extra = pd.DataFrame(ADDITIONAL_TICKERS)
    extra["held"] = False
    return pd.concat([held, extra], ignore_index=True)


def download_price_data(tickers: list[str],
                        start: datetime,
                        end: datetime) -> tuple[pd.DataFrame, list[str]]:
    """
    Fetch daily adjusted close prices via yfinance.

    Returns (prices_df, dropped_tickers). Drops any ticker with fewer than
    2 years of usable data (i.e. asset is too new, delisted, or unavailable).
    """
    print(f"Downloading {len(tickers)} tickers "
          f"from {start.date()} to {end.date()}...")

    def _download(tlist):
        return yf.download(
            tlist, start=start, end=end,
            auto_adjust=True, progress=False,
            group_by="ticker", threads=False,
        )

    raw = _download(tickers)

    if isinstance(raw.columns, pd.MultiIndex):
        prices = {}
        missing = []
        for t in tickers:
            try:
                series = raw[t]["Close"].dropna()
            except KeyError:
                series = pd.Series(dtype=float)
            if series.empty:
                missing.append(t)
            else:
                prices[t] = series
        # Retry any that came back empty (yfinance cache locks are transient)
        for t in list(missing):
            retry = yf.download(t, start=start, end=end,
                                auto_adjust=True, progress=False, threads=False)
            if not retry.empty:
                col = "Close" if "Close" in retry.columns else retry.columns[0]
                prices[t] = retry[col].dropna()
                missing.remove(t)
        prices = pd.DataFrame(prices)
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.dropna(how="all")

    # Drop tickers without enough history (< 2 years of trading days)
    min_obs = int(TRADING_DAYS * 2)
    dropped = []
    for t in list(prices.columns):
        if prices[t].dropna().shape[0] < min_obs:
            dropped.append(t)
            prices = prices.drop(columns=[t])

    # Align on common dates so the covariance matrix is computed consistently
    prices = prices.dropna()
    return prices, dropped


# --------------------------------------------------------------------------- #
# Return & risk calculations
# --------------------------------------------------------------------------- #

def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns."""
    return prices.pct_change().dropna()


def annualize(returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Return (annual mean returns, annual cov matrix, correlation matrix)."""
    annual_returns = returns.mean() * TRADING_DAYS
    annual_cov = returns.cov() * TRADING_DAYS
    corr = returns.corr()
    return annual_returns, annual_cov, corr


def shrink_covariance_daily(returns: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """
    Ledoit-Wolf (2004) shrinkage of the sample covariance toward a scaled
    identity target F = mu * I, where mu = average sample variance.

        Sigma_hat = delta * F + (1 - delta) * S

    The optimal intensity `delta` is estimated in closed form from the data:
    it rises when the sample covariance is noisy (few observations relative to
    assets) and falls when the sample is well-conditioned. Returns the DAILY
    shrunk covariance (annualize by * TRADING_DAYS) and the chosen intensity.
    """
    X = returns.values
    t, n = X.shape
    Xc = X - X.mean(axis=0)
    S = (Xc.T @ Xc) / t                      # MLE sample covariance (daily)
    mu = np.trace(S) / n
    F = mu * np.eye(n)

    # d2 = ||S - F||^2 (Frobenius); b2 = mean dispersion of per-obs cov estimates
    d2 = np.sum((S - F) ** 2)
    b2_sum = 0.0
    for i in range(t):
        xi = Xc[i][:, None]
        b2_sum += np.sum((xi @ xi.T - S) ** 2)
    b2 = min(b2_sum / (t * t), d2)           # b2 cannot exceed d2
    delta = b2 / d2 if d2 > 0 else 0.0
    delta = float(min(max(delta, 0.0), 1.0))

    shrunk = delta * F + (1.0 - delta) * S
    return pd.DataFrame(shrunk, index=returns.columns, columns=returns.columns), delta


def shrink_returns_bayes_stein(returns: pd.DataFrame,
                               cov_daily: pd.DataFrame) -> tuple[pd.Series, float]:
    """
    Bayes-Stein (Jorion 1986) shrinkage of the mean-return vector toward the
    grand mean implied by the global minimum-variance portfolio:

        mu_bs = (1 - phi) * mu_hat + phi * mu_0 * 1

    with intensity phi = (N + 2) / ((N + 2) + T * (mu - mu0)' Sigma^-1 (mu - mu0)).

    This is the input that matters most: sample means are the noisiest piece of
    the Markowitz recipe, so pulling extreme trailing returns toward a common
    anchor is what stops the optimizer from chasing the last hot name. Returns
    the ANNUALIZED shrunk mean vector and the chosen intensity.
    """
    mu_d = returns.mean().values             # daily sample means
    cov = cov_daily.values
    t, n = returns.shape
    inv = np.linalg.pinv(cov)
    ones = np.ones(n)

    w_gmv = inv @ ones / (ones @ inv @ ones)
    mu0 = float(w_gmv @ mu_d)                 # GMV-implied grand mean (daily)

    diff = mu_d - mu0
    quad = float(diff @ inv @ diff)
    phi = (n + 2) / ((n + 2) + t * quad) if quad > 0 else 1.0
    phi = float(min(max(phi, 0.0), 1.0))

    mu_bs_daily = (1.0 - phi) * mu_d + phi * mu0
    return pd.Series(mu_bs_daily * TRADING_DAYS, index=returns.columns), phi


def estimate_inputs(returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, dict]:
    """
    Produce the (annual_returns, annual_cov) the optimizer consumes, applying
    Ledoit-Wolf + Bayes-Stein shrinkage when USE_SHRINKAGE is on. Returns the
    annualized estimates plus a diagnostics dict (intensities) for reporting.
    """
    if not USE_SHRINKAGE:
        ann_ret = returns.mean() * TRADING_DAYS
        ann_cov = returns.cov() * TRADING_DAYS
        return ann_ret, ann_cov, {"cov_shrink": 0.0, "mean_shrink": 0.0}

    cov_daily, delta = shrink_covariance_daily(returns)
    ann_ret, phi = shrink_returns_bayes_stein(returns, cov_daily)
    ann_cov = cov_daily * TRADING_DAYS
    return ann_ret, ann_cov, {"cov_shrink": delta, "mean_shrink": phi}


def calculate_portfolio_metrics(weights: np.ndarray,
                                annual_returns: pd.Series,
                                annual_cov: pd.DataFrame,
                                risk_free_rate: float) -> dict:
    """Standard Markowitz portfolio statistics."""
    w = np.asarray(weights, dtype=float)
    port_return = float(w @ annual_returns.values)
    port_variance = float(w @ annual_cov.values @ w)
    port_vol = float(np.sqrt(port_variance))
    sharpe = (port_return - risk_free_rate) / port_vol if port_vol > 0 else np.nan
    return {
        "return": port_return,
        "variance": port_variance,
        "volatility": port_vol,
        "sharpe": sharpe,
    }


# --------------------------------------------------------------------------- #
# Optimization primitives
# --------------------------------------------------------------------------- #

@dataclass
class OptResult:
    weights: np.ndarray
    metrics: dict
    success: bool
    message: str


def _bounds(n: int) -> list[tuple[float, float]]:
    lo = -1.0 if ALLOW_SHORTS else MIN_WEIGHT
    return [(lo, MAX_WEIGHT) for _ in range(n)]


def _equal_weight_seed(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def optimize_max_sharpe(annual_returns, annual_cov, rf) -> OptResult:
    """Maximize Sharpe ratio (minimize negative Sharpe)."""
    n = len(annual_returns)

    def neg_sharpe(w):
        m = calculate_portfolio_metrics(w, annual_returns, annual_cov, rf)
        return -m["sharpe"]

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    res = minimize(neg_sharpe, _equal_weight_seed(n), method="SLSQP",
                   bounds=_bounds(n), constraints=cons,
                   options={"ftol": 1e-10, "maxiter": 500})
    w = res.x
    return OptResult(w,
                     calculate_portfolio_metrics(w, annual_returns, annual_cov, rf),
                     res.success, res.message)


def optimize_min_variance(annual_returns, annual_cov, rf) -> OptResult:
    """Find the global minimum-variance portfolio."""
    n = len(annual_returns)

    def var_fn(w):
        return float(w @ annual_cov.values @ w)

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    res = minimize(var_fn, _equal_weight_seed(n), method="SLSQP",
                   bounds=_bounds(n), constraints=cons,
                   options={"ftol": 1e-10, "maxiter": 500})
    w = res.x
    return OptResult(w,
                     calculate_portfolio_metrics(w, annual_returns, annual_cov, rf),
                     res.success, res.message)


def optimize_target_return(annual_returns, annual_cov, rf, target) -> OptResult:
    """Minimum-volatility portfolio that achieves the target annual return."""
    n = len(annual_returns)

    def var_fn(w):
        return float(w @ annual_cov.values @ w)

    cons = (
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "eq", "fun": lambda w: float(w @ annual_returns.values) - target},
    )
    res = minimize(var_fn, _equal_weight_seed(n), method="SLSQP",
                   bounds=_bounds(n), constraints=cons,
                   options={"ftol": 1e-10, "maxiter": 500})
    w = res.x
    return OptResult(w,
                     calculate_portfolio_metrics(w, annual_returns, annual_cov, rf),
                     res.success, res.message)


def generate_efficient_frontier(annual_returns, annual_cov, rf,
                                n_points: int = 60) -> pd.DataFrame:
    """
    Sweep a range of target returns and solve min-variance at each. Returns
    a DataFrame with columns: target_return, achieved_return, volatility, sharpe.
    """
    # Use achievable bounds: the max achievable return under the per-asset cap
    # may be less than max(annual_returns), so we cap the sweep accordingly.
    # Lower bound: GMV portfolio's return; upper bound: max-return portfolio.
    gmv = optimize_min_variance(annual_returns, annual_cov, rf)
    r_min = gmv.metrics["return"]

    # Solve for the maximum-return feasible portfolio under the cap
    n = len(annual_returns)

    def neg_ret(w):
        return -float(w @ annual_returns.values)

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    res_max = minimize(neg_ret, _equal_weight_seed(n), method="SLSQP",
                       bounds=_bounds(n), constraints=cons,
                       options={"ftol": 1e-10, "maxiter": 500})
    r_max = -res_max.fun

    targets = np.linspace(r_min, r_max, n_points)
    rows = []
    for t in targets:
        r = optimize_target_return(annual_returns, annual_cov, rf, t)
        if r.success:
            rows.append({
                "target_return": t,
                "achieved_return": r.metrics["return"],
                "volatility": r.metrics["volatility"],
                "sharpe": r.metrics["sharpe"],
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #

def plot_efficient_frontier(frontier: pd.DataFrame,
                            current: dict,
                            min_var: OptResult,
                            max_sharpe: OptResult,
                            target: OptResult | None,
                            rf: float,
                            outfile: str = "efficient_frontier.png") -> None:
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6.5))

    ax.plot(frontier["volatility"], frontier["achieved_return"],
            color="#2b6cb0", linewidth=2, label="Efficient frontier")

    # Capital-market-line for context
    if max_sharpe.metrics["volatility"] > 0:
        slope = (max_sharpe.metrics["return"] - rf) / max_sharpe.metrics["volatility"]
        xs = np.linspace(0, frontier["volatility"].max() * 1.1, 50)
        ax.plot(xs, rf + slope * xs, "--", color="#888", alpha=0.6,
                label=f"Capital market line (rf={rf:.1%})")

    pts = [
        ("Current Robinhood", current["volatility"], current["return"], "o", "#e53e3e"),
        ("Min Variance",      min_var.metrics["volatility"], min_var.metrics["return"], "s", "#38a169"),
        ("Max Sharpe",        max_sharpe.metrics["volatility"], max_sharpe.metrics["return"], "*", "#d69e2e"),
    ]
    if target and target.success:
        pts.append(("Target Return", target.metrics["volatility"],
                    target.metrics["return"], "D", "#805ad5"))

    for label, x, y, marker, color in pts:
        ax.scatter(x, y, marker=marker, s=180, color=color,
                   edgecolors="black", linewidth=0.8, zorder=5, label=label)

    ax.set_xlabel("Annual volatility (std dev)")
    ax.set_ylabel("Expected annual return")
    ax.set_title(f"Markowitz Efficient Frontier  —  {RISK_PROFILE} Profile")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(loc="best", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(outfile, dpi=140)
    plt.close(fig)
    print(f"Chart saved -> {outfile}")


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def _fmt_pct(x: float) -> str:
    return f"{x*100:6.2f}%"


def create_summary_tables(holdings: pd.DataFrame,
                          universe: pd.DataFrame,
                          annual_returns: pd.Series,
                          annual_vol: pd.Series,
                          current_metrics: dict,
                          opt_weights: np.ndarray,
                          opt_metrics: dict,
                          tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the holdings table and the current-vs-optimized allocation table."""

    # Section 1: holdings table (only assets actually held)
    h = holdings.copy()
    h["annual_return"] = h["symbol"].map(annual_returns)
    h["annual_volatility"] = h["symbol"].map(annual_vol)

    # Section 3: current vs optimized weights for the FULL universe
    current_weights = pd.Series(0.0, index=tickers)
    for _, row in holdings.iterrows():
        if row["symbol"] in current_weights.index:
            current_weights[row["symbol"]] = row["weight"]

    opt_series = pd.Series(opt_weights, index=tickers)
    diff = opt_series - current_weights

    def action(curr, opt):
        if opt < 0.005 and curr < 0.005:
            return "—"
        if opt < 0.005 and curr >= 0.005:
            return "Remove"
        if curr < 0.005 and opt >= 0.005:
            return "Add (new)"
        if opt - curr > 0.01:
            return "Increase"
        if curr - opt > 0.01:
            return "Decrease"
        return "Hold"

    alloc = pd.DataFrame({
        "ticker": tickers,
        "name": [universe.set_index("symbol").loc[t, "name"]
                 if t in universe["symbol"].values else "" for t in tickers],
        "current_weight": current_weights.values,
        "optimized_weight": opt_series.values,
        "difference": diff.values,
    })
    alloc["action"] = [action(c, o)
                       for c, o in zip(alloc["current_weight"], alloc["optimized_weight"])]
    return h, alloc


def print_report(holdings_table: pd.DataFrame,
                 current_metrics: dict,
                 alloc: pd.DataFrame,
                 opt_metrics: dict,
                 dropped: list[str],
                 target_used: float | None) -> None:
    line = "=" * 78

    print("\n" + line)
    print(f"  MARKOWITZ PORTFOLIO OPTIMIZATION  —  Risk Profile: {RISK_PROFILE}")
    print(line)
    print(f"  Lookback: {START_DATE.date()} -> {END_DATE.date()}")
    print(f"  Risk-free rate: {RISK_FREE_RATE:.2%}   |   "
          f"Max weight: {MAX_WEIGHT:.0%}   |   Min weight: {MIN_WEIGHT:.0%}   |   "
          f"Shorts: {'yes' if ALLOW_SHORTS else 'no'}")
    if target_used is not None:
        print(f"  Target annual return: {target_used:.2%}")
    if dropped:
        print(f"  Excluded tickers (insufficient/missing data): {', '.join(dropped)}")

    # --- Section 1 -------------------------------------------------------- #
    print("\n[1] CURRENT ROBINHOOD HOLDINGS")
    print("-" * 78)
    t1 = holdings_table.copy()
    t1["market_value"] = t1["market_value"].map(lambda v: f"${v:>7.2f}")
    t1["weight"]            = t1["weight"].map(_fmt_pct)
    t1["annual_return"]     = t1["annual_return"].map(_fmt_pct)
    t1["annual_volatility"] = t1["annual_volatility"].map(_fmt_pct)
    print(t1[["symbol", "name", "market_value", "weight",
              "annual_return", "annual_volatility"]]
          .to_string(index=False))

    # --- Section 2 -------------------------------------------------------- #
    print("\n[2] CURRENT PORTFOLIO SUMMARY")
    print("-" * 78)
    print(f"  Expected annual return : {current_metrics['return']:.2%}")
    print(f"  Annual variance        : {current_metrics['variance']:.6f}")
    print(f"  Annual volatility      : {current_metrics['volatility']:.2%}")
    print(f"  Sharpe ratio           : {current_metrics['sharpe']:.3f}")

    # --- Section 3 -------------------------------------------------------- #
    print("\n[3] OPTIMIZED PORTFOLIO ALLOCATION")
    print("-" * 78)
    t3 = alloc.copy()
    t3["current_weight"]   = t3["current_weight"].map(_fmt_pct)
    t3["optimized_weight"] = t3["optimized_weight"].map(_fmt_pct)
    t3["difference"]       = t3["difference"].map(lambda v: f"{v*100:+6.2f}%")
    print(t3.to_string(index=False))

    # --- Section 4 -------------------------------------------------------- #
    print("\n[4] CURRENT vs OPTIMIZED PORTFOLIO METRICS")
    print("-" * 78)
    metric_rows = [
        ("Expected annual return", current_metrics["return"],     opt_metrics["return"]),
        ("Annual volatility",      current_metrics["volatility"], opt_metrics["volatility"]),
        ("Annual variance",        current_metrics["variance"],   opt_metrics["variance"]),
        ("Sharpe ratio",           current_metrics["sharpe"],     opt_metrics["sharpe"]),
    ]
    print(f"  {'Metric':<28}{'Current':>14}{'Optimized':>14}   Δ")
    for label, cur, opt in metric_rows:
        if label == "Sharpe ratio" or label == "Annual variance":
            cur_s = f"{cur:>14.3f}"
            opt_s = f"{opt:>14.3f}"
            delta = f"{(opt - cur):+.3f}"
        else:
            cur_s = f"{cur:>14.2%}"
            opt_s = f"{opt:>14.2%}"
            delta = f"{(opt - cur)*100:+.2f}%"
        print(f"  {label:<28}{cur_s}{opt_s}   {delta}")


def write_plain_english_summary(alloc: pd.DataFrame,
                                current_metrics: dict,
                                opt_metrics: dict,
                                target_used: float | None) -> str:
    """Generate a short narrative comparing current vs optimized portfolio."""
    inc = alloc[alloc["action"].isin(["Increase", "Add (new)"])] \
        .sort_values("difference", ascending=False)
    dec = alloc[alloc["action"].isin(["Decrease", "Remove"])] \
        .sort_values("difference")

    risk_change = opt_metrics["volatility"] - current_metrics["volatility"]
    ret_change = opt_metrics["return"] - current_metrics["return"]
    sharpe_change = opt_metrics["sharpe"] - current_metrics["sharpe"]

    if risk_change < -0.02:
        risk_word = "meaningfully more conservative"
    elif risk_change < 0:
        risk_word = "slightly more conservative"
    elif risk_change > 0.02:
        risk_word = "meaningfully more aggressive"
    else:
        risk_word = "about the same risk level"

    parts = [
        "[6] PLAIN-ENGLISH SUMMARY",
        "-" * 78,
        "What the optimized portfolio is trying to achieve:",
        f"  Under the Moderate profile, the optimizer finds the minimum-volatility",
        f"  portfolio that still achieves a {target_used:.1%} expected annual return,"
        if target_used is not None else
        f"  portfolio with the best risk-adjusted return,",
        f"  subject to no shorting and a {MAX_WEIGHT:.0%} cap on any single asset.",
        "",
        "Allocation changes vs your current Robinhood portfolio:",
    ]

    if not inc.empty:
        parts.append("  Increased / added:")
        for _, r in inc.iterrows():
            parts.append(f"    - {r['ticker']:<5} {r['current_weight']*100:5.1f}% "
                         f"-> {r['optimized_weight']*100:5.1f}% "
                         f"({r['difference']*100:+.1f}%)")
    if not dec.empty:
        parts.append("  Reduced / removed:")
        for _, r in dec.iterrows():
            parts.append(f"    - {r['ticker']:<5} {r['current_weight']*100:5.1f}% "
                         f"-> {r['optimized_weight']*100:5.1f}% "
                         f"({r['difference']*100:+.1f}%)")

    parts += [
        "",
        "Why those shifts:",
        "  Assets that received higher weights combine relatively strong",
        "  historical risk-adjusted returns with lower correlation to the rest",
        "  of the portfolio. Assets that were reduced were either too volatile",
        "  for their contribution to return, or too correlated with names that",
        "  already provide similar exposure.",
        "",
        "Risk-return tradeoff vs current portfolio:",
        f"  Expected return  : {current_metrics['return']:+.2%}  ->  "
        f"{opt_metrics['return']:+.2%}   ({ret_change*100:+.2f} pp)",
        f"  Annual vol       : {current_metrics['volatility']:.2%}  ->  "
        f"{opt_metrics['volatility']:.2%}   ({risk_change*100:+.2f} pp)",
        f"  Sharpe           : {current_metrics['sharpe']:.3f}  ->  "
        f"{opt_metrics['sharpe']:.3f}   ({sharpe_change:+.3f})",
        f"  Net read: the optimized allocation is {risk_word} than your current",
        f"  portfolio while " + (
            "improving risk-adjusted return." if sharpe_change > 0
            else "trading some return for lower risk."),
        "",
        "Important limitations:",
        "  - Markowitz uses historical mean returns and covariances as inputs;",
        "    past performance does not guarantee future returns.",
        "  - The model is sensitive to estimation error, especially in the",
        "    expected-return vector. Small input changes can shift weights a lot.",
        "  - Taxes, transaction costs, dividends, liquidity, options/crypto",
        "    holdings, and personal goals are not modeled.",
        "  - Output is analytical support, not investment advice. Treat the",
        "    weights as a starting point for discussion before deploying capital.",
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> int:
    global RISK_FREE_RATE
    RISK_FREE_RATE = fetch_live_risk_free()
    print(f"Risk-free rate (live ^IRX 13-wk T-bill): {RISK_FREE_RATE:.2%}")

    holdings = get_robinhood_holdings()
    universe = build_universe(holdings)
    tickers = universe["symbol"].tolist()

    prices, dropped = download_price_data(tickers, START_DATE, END_DATE)
    if prices.shape[1] < 2:
        print("ERROR: fewer than 2 tickers have usable price data. Aborting.")
        return 1

    # Keep only tickers that survived data validation
    valid_tickers = list(prices.columns)
    if dropped:
        print(f"Dropped (insufficient data): {dropped}")

    returns = calculate_returns(prices)
    annual_returns, annual_cov, shrink_info = estimate_inputs(returns)
    corr = returns.corr()
    annual_vol = pd.Series(np.sqrt(np.diag(annual_cov)), index=annual_cov.index)
    if USE_SHRINKAGE:
        print(f"Shrinkage applied — covariance (Ledoit-Wolf) delta="
              f"{shrink_info['cov_shrink']:.3f}, mean (Bayes-Stein) phi="
              f"{shrink_info['mean_shrink']:.3f}")
        print("  (phi near 1 means trailing means are mostly noise; expected"
              " returns are pulled toward a common anchor.)")

    # Current portfolio: weights only on held positions, zero elsewhere
    current_w = np.array([
        holdings.set_index("symbol")["weight"].get(t, 0.0)
        for t in valid_tickers
    ])
    current_metrics = calculate_portfolio_metrics(
        current_w, annual_returns, annual_cov, RISK_FREE_RATE
    )

    # --- Run the three optimizations + frontier --- #
    max_sharpe = optimize_max_sharpe(annual_returns, annual_cov, RISK_FREE_RATE)
    min_var    = optimize_min_variance(annual_returns, annual_cov, RISK_FREE_RATE)

    # Target return: check feasibility against per-asset cap
    target_result = optimize_target_return(annual_returns, annual_cov,
                                           RISK_FREE_RATE, TARGET_RETURN)
    target_used = TARGET_RETURN
    if not target_result.success:
        # Suggest an achievable target
        print(f"\nWARNING: target return {TARGET_RETURN:.1%} infeasible under "
              f"per-asset cap {MAX_WEIGHT:.0%}. Falling back to max-Sharpe.")
        target_result = max_sharpe
        target_used = max_sharpe.metrics["return"]

    frontier = generate_efficient_frontier(annual_returns, annual_cov, RISK_FREE_RATE)

    # Pick the "optimized" portfolio we'll recommend.
    # Moderate priority = maximize risk-adjusted return -> use max Sharpe,
    # BUT keep the target-return result available in the frontier chart.
    chosen = max_sharpe
    opt_metrics = chosen.metrics
    opt_weights = chosen.weights

    # --- Build tables --- #
    holdings_table, alloc = create_summary_tables(
        holdings, universe, annual_returns, annual_vol,
        current_metrics, opt_weights, opt_metrics, valid_tickers
    )

    print_report(holdings_table, current_metrics, alloc, opt_metrics,
                 dropped, target_used)

    # --- Plot + exports --- #
    plot_efficient_frontier(frontier, current_metrics, min_var, max_sharpe,
                            target_result, RISK_FREE_RATE)

    alloc.to_csv("optimized_allocation.csv", index=False)
    frontier.to_csv("efficient_frontier.csv", index=False)
    print("Allocation CSV -> optimized_allocation.csv")
    print("Frontier CSV   -> efficient_frontier.csv")

    print("\n" + write_plain_english_summary(alloc, current_metrics,
                                             opt_metrics, target_used))
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
