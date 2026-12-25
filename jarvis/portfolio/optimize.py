"""Long-only maximum-diversification weights under explicit constraints.

Objective (Choueifaty and Coignard 2008): maximize the diversification ratio

    DR = (w . sigma) / sqrt(w' S w)

the holdings' weighted-average volatility over the portfolio's. It needs no
expected returns, which is the point: JARVIS has no validated return forecast,
and every optimizer that uses one chases whatever rose last (DeMiguel,
Garlappi and Uppal 2009).

Covariance is the sample covariance shrunk toward constant correlation by
`shrink` (default 30%), because a 252-day sample covariance across a dozen
names is noisy.

Constraints, all explicit and printed by the caller:
  per name   lower and upper bounds (a minimum like "one share of VOO" is a bound)
  groups     (names, lo, hi) sums, e.g. the tech sleeve or a sector cap
  floor      names below `drop_below` after the first solve are removed and the
             problem solved again, unless they have a positive lower bound
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["Constraints", "book_stats", "max_diversification", "shrunk_cov"]


@dataclass
class Constraints:
    default_max: float = 0.09
    lower: dict[str, float] = field(default_factory=dict)
    upper: dict[str, float] = field(default_factory=dict)
    groups: list[tuple[Sequence[str], float, float]] = field(default_factory=list)
    drop_below: float = 0.04


def shrunk_cov(returns: pd.DataFrame, shrink: float = 0.3, periods: int = 252) -> np.ndarray:
    s = returns.cov().values * periods
    sd = np.sqrt(np.diag(s))
    c = returns.corr().values
    k = len(c)
    rbar = (c.sum() - k) / (k * (k - 1)) if k > 1 else 0.0
    f = rbar * np.outer(sd, sd)
    np.fill_diagonal(f, sd ** 2)
    return (1 - shrink) * s + shrink * f


def _solve(returns: pd.DataFrame, names: list[str], c: Constraints, shrink: float):
    from scipy.optimize import minimize

    S = shrunk_cov(returns[names], shrink)
    sig = np.sqrt(np.diag(S))
    ix = {n: i for i, n in enumerate(names)}
    lo = np.array([c.lower.get(n, 0.0) for n in names])
    hi = np.array([c.upper.get(n, c.default_max) for n in names])
    if lo.sum() > 1 + 1e-9 or hi.sum() < 1 - 1e-9:
        raise ValueError("bounds cannot sum to 100%")
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for members, glo, ghi in c.groups:
        g = [ix[m] for m in members if m in ix]
        if not g:
            continue
        cons.append({"type": "ineq", "fun": lambda w, g=g, glo=glo: w[g].sum() - glo})
        cons.append({"type": "ineq", "fun": lambda w, g=g, ghi=ghi: ghi - w[g].sum()})
    x0 = np.clip(np.full(len(names), 1 / len(names)), lo, hi)
    x0 = x0 / x0.sum()
    res = minimize(lambda w: -(w @ sig) / math.sqrt(w @ S @ w), x0, method="SLSQP",
                   bounds=list(zip(lo, hi, strict=True)), constraints=cons,
                   options={"maxiter": 2000, "ftol": 1e-12})
    return res


def max_diversification(returns: pd.DataFrame, constraints: Constraints, *, shrink: float = 0.3
                        ) -> tuple[pd.Series, str]:
    """Weights (summing to 1) and the solver's message. Raises if infeasible."""
    names = list(returns.columns)
    res = _solve(returns, names, constraints, shrink)
    if not res.success:
        raise ValueError(f"optimizer failed: {res.message}")
    keep = [n for n, w in zip(names, res.x, strict=True)
            if w >= constraints.drop_below or constraints.lower.get(n, 0) > 0]
    if len(keep) < len(names):
        res = _solve(returns, keep, constraints, shrink)
        if not res.success:
            raise ValueError(f"optimizer failed after dropping small weights: {res.message}")
        names = keep
    w = pd.Series(np.clip(res.x, 0, None), index=names)
    return (w / w.sum()).sort_values(ascending=False), str(res.message)


def book_stats(returns: pd.DataFrame, weights: pd.Series, *, shrink: float = 0.3) -> dict:
    names = list(weights.index)
    S = shrunk_cov(returns[names], shrink)
    sd = np.sqrt(np.diag(S))
    w = weights.values
    pv = math.sqrt(w @ S @ w)
    rc = w * (S @ w) / (w @ S @ w)
    corr = returns[names].corr()
    pairs = [(abs(corr.iloc[i, j]), names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    top = max(pairs) if pairs else (float("nan"), "", "")
    off = [p[0] for p in pairs]
    return {"vol": pv, "weighted_avg_vol": float(w @ sd), "DR": float(w @ sd) / pv,
            "eff_bets": float(1 / (rc ** 2).sum()), "max_risk_share": float(rc.max()),
            "risk_share": dict(zip(names, rc.tolist(), strict=True)),
            "avg_pair_corr": float(np.mean(off)) if off else float("nan"),
            "max_pair_corr": float(top[0]), "max_pair": (top[1], top[2]),
            "window": (str(getattr(returns.index[0], "date", lambda: returns.index[0])()),
                       str(getattr(returns.index[-1], "date", lambda: returns.index[-1])()), len(returns))}
