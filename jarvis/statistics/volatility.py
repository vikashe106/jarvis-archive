"""Volatility, tail risk and serial-dependence tools from Tsay, *Analysis of
Financial Time Series* (2nd ed., 2005). Section numbers below refer to it.

Why this exists. Until now JARVIS measured volatility one way: the equal-weight
standard deviation of the last 252 daily log returns (`apex.datafeed`). Tsay's
central empirical point (ch. 3) is that returns are serially UNCORRELATED but
NOT independent: volatility clusters, persists, and mean-reverts. A one-year
equal-weight window reacts to a regime change months late, and a stop sized
from it is too tight exactly when a stock has just become volatile.

What is here, all deterministic Python (safety invariant 4):

  ljung_box, arch_lm          3.3.1  is there serial correlation / ARCH effect?
  ewma_variance               7.2    RiskMetrics, lambda 0.94 (an IGARCH(1,1))
  fit_garch11, garch_path     3.5    GARCH(1,1) by Gaussian MLE; l-step forecasts
  horizon_variance            7.3.1  k-day variance = sum of l-step forecasts (7.10)
  parkinson, garman_klass,    3.15.2 range estimators: 5-8x the efficiency of
  rogers_satchell, yang_zhang        close-to-close, so fewer days are needed
  roll_spread                 5.2    effective spread from the bid-ask bounce
  var_range                   7.6.1  VaR by several methods, reported as a RANGE

Caveats the book states and this code keeps:
  - Range estimators assume continuous trading. Observed highs and lows of a
    thinly traded stock understate the true range, so they understate
    volatility there (3.15.2). `yang_zhang` includes the overnight term;
    intraday-only estimates miss overnight variance, which for single stocks
    is substantial (3.15.1).
  - The square-root-of-time rule holds only for a zero-mean IGARCH(1,1)
    (7.2.1). For a GARCH with persistence < 1, k-day variance mean-reverts
    toward the long-run level; `horizon_variance` uses that (7.10).
  - Normal quantiles understate small-probability losses for fat-tailed
    returns (7.2.1, 7.6.1). Different VaR methods disagree substantially, and
    the book recommends applying several to see the range. `var_range` returns
    every method's number, never one chosen after the fact.
  - A fit that fails or lands outside the stationary region returns None.
    It is never replaced with a default that looks like an estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "Garch11",
    "arch_lm",
    "ewma_variance",
    "fit_garch11",
    "garch_path",
    "garman_klass",
    "horizon_variance",
    "ljung_box",
    "parkinson",
    "rogers_satchell",
    "roll_spread",
    "var_range",
    "yang_zhang",
]

TRADING_DAYS = 252
RISKMETRICS_LAMBDA = 0.94


def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[np.isfinite(a)]


# -- serial dependence (2.2, 3.3.1) ----------------------------------------------------


def ljung_box(x, lags: int = 10) -> tuple[float, float] | None:
    """Q(m) and its p-value: are the first `lags` autocorrelations jointly zero?"""
    a = _clean(x)
    if len(a) <= lags + 5:
        return None
    from scipy.stats import chi2

    a = a - a.mean()
    denom = float(np.dot(a, a))
    if denom == 0:
        return None
    n = len(a)
    q = n * (n + 2) * sum((float(np.dot(a[k:], a[:-k])) / denom) ** 2 / (n - k) for k in range(1, lags + 1))
    return q, float(chi2.sf(q, lags))


def arch_lm(residuals, lags: int = 5) -> tuple[float, float] | None:
    """Engle's LM test for ARCH effects: regress a_t^2 on its own lags (3.3.1).

    Returns (T*R^2, p-value). A small p-value says volatility clusters in this
    series, so a constant-variance stop or VaR is misspecified for it.
    """
    a2 = _clean(residuals) ** 2
    n = len(a2) - lags
    if n <= lags + 5:
        return None
    from scipy.stats import chi2

    y = a2[lags:]
    X = np.column_stack([np.ones(n)] + [a2[lags - i:-i] for i in range(1, lags + 1)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    tss = float(np.sum((y - y.mean()) ** 2))
    if tss == 0:
        return None
    r2 = 1 - float(np.sum(resid ** 2)) / tss
    stat = n * r2
    return stat, float(chi2.sf(stat, lags))


# -- conditional variance (3.5, 7.2) ----------------------------------------------------


def ewma_variance(returns, lam: float = RISKMETRICS_LAMBDA) -> float | None:
    """RiskMetrics one-step variance: sigma2_t = lam*sigma2_{t-1} + (1-lam)*r2_{t-1}.

    Seeded with the sample variance of the first 20 returns. Zero mean assumed,
    as RiskMetrics does (7.2).
    """
    r = _clean(returns)
    if len(r) < 30:
        return None
    s2 = float(np.var(r[:20], ddof=1))
    for x in r[20:]:
        s2 = lam * s2 + (1 - lam) * x * x
    return s2


@dataclass(frozen=True)
class Garch11:
    mu: float
    omega: float
    alpha: float
    beta: float
    sigma2_next: float          # one-step-ahead variance from the last observation
    loglik: float
    n: int

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_variance(self) -> float:
        return self.omega / (1 - self.persistence)

    @property
    def half_life_days(self) -> float:
        """Days for a variance shock to decay by half."""
        p = self.persistence
        return math.log(0.5) / math.log(p) if 0 < p < 1 else math.inf


def _garch_filter(a: np.ndarray, omega: float, alpha: float, beta: float, s0: float) -> np.ndarray:
    s2 = np.empty(len(a) + 1)
    s2[0] = s0
    for t in range(len(a)):
        s2[t + 1] = omega + alpha * a[t] * a[t] + beta * s2[t]
    return s2  # s2[t] is the variance for a[t]; s2[-1] is the one-step forecast


def fit_garch11(returns, *, min_obs: int = 250) -> Garch11 | None:
    """GARCH(1,1) with a constant mean, by Gaussian (quasi-)MLE (3.5).

    Returns None when there are too few observations, the optimiser fails, or
    the estimate is non-stationary (alpha + beta >= 0.999): an IGARCH fit has
    no long-run variance to revert to, and pretending it does would be wrong.
    """
    r = _clean(returns)
    if len(r) < min_obs:
        return None
    from scipy.optimize import minimize

    mu = float(r.mean())
    a = r - mu
    var = float(np.var(a))
    if var <= 0:
        return None

    def nll(theta: np.ndarray) -> float:
        omega, alpha, beta = theta
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e12
        s2 = _garch_filter(a, omega, alpha, beta, var)[:-1]
        if np.any(s2 <= 0):
            return 1e12
        return 0.5 * float(np.sum(np.log(2 * np.pi * s2) + a * a / s2))

    best = None
    for alpha0, beta0 in ((0.05, 0.90), (0.10, 0.80), (0.15, 0.60)):
        x0 = np.array([var * (1 - alpha0 - beta0), alpha0, beta0])
        res = minimize(nll, x0, method="Nelder-Mead",
                       options={"xatol": 1e-10, "fatol": 1e-8, "maxiter": 4000})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None or best.fun >= 1e12:
        return None
    omega, alpha, beta = (float(v) for v in best.x)
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
        return None
    s2 = _garch_filter(a, omega, alpha, beta, var)
    return Garch11(mu=mu, omega=omega, alpha=alpha, beta=beta, sigma2_next=float(s2[-1]),
                   loglik=-float(best.fun), n=len(r))


def garch_path(g: Garch11, k: int) -> list[float]:
    """l-step-ahead variance forecasts, l = 1..k (3.16): they decay toward the long run."""
    out = [g.sigma2_next]
    for _ in range(k - 1):
        out.append(g.omega + g.persistence * out[-1])
    return out


def horizon_variance(g: Garch11, k: int) -> float:
    """Variance of the k-day log return: the sum of the l-step forecasts (7.10)."""
    return float(sum(garch_path(g, k)))


# -- range-based estimators (3.15.2), per-day variances averaged over a window ----------


def _ohlc(frame: pd.DataFrame) -> tuple[np.ndarray, ...]:
    f = frame[["open", "high", "low", "close"]].astype(float).dropna()
    f = f[(f > 0).all(axis=1) & (f["high"] >= f["low"])]
    return (f["open"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy(), f["close"].to_numpy())


def parkinson(frame: pd.DataFrame) -> float | None:
    """Mean daily variance from the high-low range: (ln H/L)^2 / (4 ln 2). No overnight term."""
    _, hi, lo, _ = _ohlc(frame)
    if len(hi) < 10:
        return None
    return float(np.mean(np.log(hi / lo) ** 2) / (4 * math.log(2)))


def garman_klass(frame: pd.DataFrame) -> float | None:
    """Tsay's sigma^2_5: 0.5 (ln H/L)^2 - (2 ln 2 - 1)(ln C/O)^2. No overnight term."""
    o, hi, lo, c = _ohlc(frame)
    if len(o) < 10:
        return None
    return float(np.mean(0.5 * np.log(hi / lo) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2))


def rogers_satchell(frame: pd.DataFrame) -> float | None:
    """Drift-robust range variance: u(u - c) + d(d - c), normalised to the open."""
    o, hi, lo, c = _ohlc(frame)
    if len(o) < 10:
        return None
    u, d, cc = np.log(hi / o), np.log(lo / o), np.log(c / o)
    return float(np.mean(u * (u - cc) + d * (d - cc)))


def yang_zhang(frame: pd.DataFrame) -> float | None:
    """Yang-Zhang (2000): overnight + k*open-to-close + (1-k)*Rogers-Satchell.

    The one range estimator here that includes the overnight gap, which is
    where single stocks put much of their variance and where a regular-hours
    stop cannot protect (CLAUDE.md, broker reality).
    """
    o, hi, lo, c = _ohlc(frame)
    n = len(o) - 1
    if n < 10:
        return None
    on = np.log(o[1:] / c[:-1])
    oc = np.log(c[1:] / o[1:])
    u, d = np.log(hi[1:] / o[1:]), np.log(lo[1:] / o[1:])
    rs = float(np.mean(u * (u - oc) + d * (d - oc)))
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    return float(np.var(on, ddof=1) + k * np.var(oc, ddof=1) + (1 - k) * rs)


# -- microstructure (5.2) --------------------------------------------------------------


def roll_spread(closes) -> float | None:
    """Roll (1984) effective spread, as a fraction of price.

    The bid-ask bounce gives price changes a lag-1 autocovariance of -S^2/4,
    so S = 2 sqrt(-cov). On daily data the fundamental variance dominates and
    the autocovariance is often positive; then the estimate is UNDEFINED and
    None is returned, never zero.
    """
    p = _clean(closes)
    if len(p) < 30:
        return None
    dp = np.diff(np.log(p))
    cov = float(np.cov(dp[1:], dp[:-1], ddof=1)[0, 1])
    return 2 * math.sqrt(-cov) if cov < 0 else None


# -- VaR as a range (7.2, 7.3, 7.6.1) --------------------------------------------------


def var_range(returns, *, horizon: int = 5, p: float = 0.01) -> dict[str, float | None]:
    """k-day VaR of a long position, as a positive fraction of its value, by method.

    RiskMetrics (EWMA, normal, sqrt-k), GARCH(1,1) normal with mean-reverting
    k-day variance, GARCH with Student-t(5) tails, and the empirical quantile
    of overlapping k-day returns. Reported together; the spread between them
    is itself information about how uncertain the tail is.
    """
    from scipy.stats import norm, t

    r = _clean(returns)
    out: dict[str, float | None] = {"riskmetrics": None, "garch_normal": None,
                                    "garch_t5": None, "empirical": None}
    z = float(norm.ppf(p))
    ew = ewma_variance(r)
    if ew is not None:
        out["riskmetrics"] = -z * math.sqrt(horizon * ew)
    g = fit_garch11(r)
    if g is not None:
        hv = horizon_variance(g, horizon)
        out["garch_normal"] = -(horizon * g.mu + z * math.sqrt(hv))
        t5 = float(t.ppf(p, 5)) / math.sqrt(5 / 3)   # standardised t quantile (7.3)
        out["garch_t5"] = -(horizon * g.mu + t5 * math.sqrt(hv))
    if len(r) >= horizon * 50:
        k_day = np.convolve(r, np.ones(horizon), mode="valid")
        out["empirical"] = -float(np.quantile(k_day, p))
    return out
