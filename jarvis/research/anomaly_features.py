"""Two features from the literature that are not moving averages.

The swing feature engine is a moving-average family, and the moving-average
family has been tested here and rejected: it turned out to be the momentum
factor measured with averages instead of a 12-1 month return, carrying the
factor's payoff and its complete absence of alpha together. Testing more
variations of the same idea would mostly re-measure momentum.

These two are documented as *distinct* from momentum, which is the only reason
they are worth the trials they cost against a family-wise alpha now down to
0.00625.

**Nearness to the 52-week high.** George and Hwang (2004) report that proximity
to the 52-week high predicts returns and that it dominates conventional
momentum in joint tests -- if that holds, it is not momentum wearing a hat. The
proposed mechanism is anchoring: traders treat the prior high as a reference
point and under-react to news that would push a price through it.

**Idiosyncratic volatility.** Ang, Hodrick, Xing and Zhang (2006) report that
*low* idiosyncratic volatility outperforms. That direction is the point: risk
that is compensated should pay more, not less, so a negative relationship is a
real anomaly rather than a restatement of beta. Measured as the residual
standard deviation from a rolling regression of the name on the market, so the
part of its variance the market explains is removed by construction.

They live here rather than in `swing_features` for a structural reason.
`RollingFeatures` guarantees that its incremental path equals the batch path
exactly, and that guarantee is worth protecting. A 252-day rolling maximum is
not O(1) to maintain, and idiosyncratic volatility needs a market series the
per-symbol incremental updater does not have. Rather than weaken the guarantee
or pretend these are cheap, they are batch-only and say so.

George, T. and Hwang, C. (2004). "The 52-Week High and Momentum Investing."
Journal of Finance 59(5), 2145-2176.
Ang, A., Hodrick, R., Xing, Y. and Zhang, X. (2006). "The Cross-Section of
Volatility and Expected Returns." Journal of Finance 61(1), 259-299.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "IDIO_VOL_WINDOW",
    "WEEK_52_SESSIONS",
    "idiosyncratic_volatility",
    "pct_of_52_week_high",
]

# Trading sessions in a year, near enough. Deliberately not 365 calendar days:
# the anchor traders are said to watch is the high of the past year's trading,
# and a calendar window would silently vary in length with holidays.
WEEK_52_SESSIONS = 252

# Long enough that a residual standard deviation means something, short enough
# to describe the name's current behaviour rather than its behaviour last year.
IDIO_VOL_WINDOW = 60


def pct_of_52_week_high(frame: pd.DataFrame) -> pd.Series:
    """Close as a fraction of the trailing 52-week high. In (0, 1].

    Trailing and inclusive of today, so a name making a new high reads exactly
    1.0. Using a centred or forward-looking window would encode the future: a
    stock is only "near its high" relative to highs that have already happened.

    Needs `adj_close`, split-adjusted. On raw prices a single split would
    manufacture a spurious collapse from the high, which is the same class of
    error that once produced a five-billion-percent edge in this repository.
    """
    close = frame["adj_close"].astype("float64")
    high = close.rolling(WEEK_52_SESSIONS, min_periods=WEEK_52_SESSIONS).max()
    # NaN, never 1.0, before the window fills. A default of 1.0 would put every
    # newly listed name at the top of the ranking on its first day.
    return close / high.where(high > 0)


def idiosyncratic_volatility(
    frame: pd.DataFrame,
    market: pd.DataFrame,
    *,
    window: int = IDIO_VOL_WINDOW,
) -> pd.Series:
    """Residual volatility from a rolling regression on the market.

    For each date, regress the name's trailing `window` daily returns on the
    market's over the same dates and take the standard deviation of the
    residuals. What remains is variance the market does not explain.

    Everything is trailing: the beta used on date D is estimated from returns up
    to and including D, never from the full sample. A full-sample beta is the
    classic way to leak the future into a risk measure, because it tells the
    model in 2024 how the stock behaved in 2026.

    `market` needs `date` and `adj_close`. Dates the two do not share are
    dropped in step rather than filled -- a name that did not trade on a day the
    market did has no return that day, and inventing a zero would understate its
    volatility precisely when it was halted.
    """
    left = frame[["date", "adj_close"]].rename(columns={"adj_close": "asset"})
    right = market[["date", "adj_close"]].rename(columns={"adj_close": "market"})
    merged = left.merge(right, on="date", how="inner").sort_values("date")

    asset = merged["asset"].astype("float64").pct_change()
    index = merged["market"].astype("float64").pct_change()

    # Rolling OLS in closed form. beta = cov / var, residual = y - alpha - beta*x,
    # and the residual standard deviation follows from the identity
    # var(resid) = var(y) - beta^2 * var(x), which avoids materialising a
    # residual series per window.
    cov = asset.rolling(window, min_periods=window).cov(index)
    var_market = index.rolling(window, min_periods=window).var()
    var_asset = asset.rolling(window, min_periods=window).var()

    beta = cov / var_market.where(var_market > 0)
    residual_var = var_asset - beta**2 * var_market
    # Floating point can push a near-zero residual variance slightly negative.
    residual = np.sqrt(residual_var.clip(lower=0.0))

    out = pd.Series(residual.to_numpy(), index=merged["date"].to_numpy())
    # Reindex onto the caller's dates so the result aligns with the panel, with
    # NaN wherever the market series had no matching session.
    return frame["date"].map(out)
