"""Black-Scholes, implied volatility, and the option-market signals worth using.

The operator does not trade options and does not intend to. This module exists
because the option market prices things the equity market does not show, and
reading that is free: what the market is paying for downside protection, how
much movement it expects, and whether it expects it soon.

Nothing here prices a trade. Everything here is an input to an equity decision.

**Why the greeks have to be computed rather than read.** `data/options/bars/`
carries OHLC, strike, expiry and type, and no implied volatility or greeks at
all. So they are solved for. That is the better outcome anyway: a computed IV is
deterministic Python, which safety invariant 4 requires of anything that can
influence a position, and a vendor's IV is a number with an undocumented model
behind it.

**Implied volatility is solved by bisection, not by Newton.** Newton is faster
and fails exactly where this data is worst: vega collapses for deep
out-of-the-money and near-expiry contracts, the update divides by it, and the
iteration diverges to a number that looks like an answer. Bisection on a
bracketed interval cannot diverge. It either converges or reports that the
price is outside the no-arbitrage bounds, which for stale or wide-spread
contracts is the truthful answer and happens often on this data.

**The signals are about what is priced, not about what will happen.** IV rank,
skew and term structure are statements about current option prices, verifiable
today, in the same way that a P/E ratio is a statement about a filing. None of
them is a return forecast, and `conviction.py` treats them as risk context --
they move position SIZE, not the direction of the thesis.

**Coverage is thin and the module says so rather than papering over it.** Only
five underlyings have local option history (AAPL, AMZN, GOOGL, IWM, META).
Every function here returns `None` where it cannot compute, and no caller may
substitute a neutral default for a missing value: a name with no option data
scores differently from a name whose options say nothing unusual, and collapsing
the two would launder absence into evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "Greeks",
    "black_scholes_price",
    "greeks",
    "implied_volatility",
    "iv_minus_realized",
    "iv_rank",
    "skew_25_delta",
    "term_structure_slope",
]

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _clean(value: float | None) -> float | None:
    """None for anything that is not a finite number.

    NaN is the dangerous case and the reason this exists. A NaN arrives the
    moment a caller averages an empty slice -- `res[res.dte.between(120, 400)]`
    on an underlying whose file holds only two near expiries is empty, and its
    mean is NaN, not an error. NaN then passes every comparison guard in this
    module silently (`nan <= 0` is False), propagates through the arithmetic,
    and arrives at the scorecard as a dimension that looks present and scores
    as garbage. Converting it to None here turns a silent wrong number into an
    explicit absence, which is the whole contract of this module.
    """
    if value is None:
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _norm_cdf(x: float) -> float:
    """Standard normal CDF via erf, which is exact to double precision here."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _d1_d2(
    spot: float, strike: float, rate: float, vol: float, years: float
) -> tuple[float, float]:
    variance = vol * math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * years) / variance
    return d1, d1 - variance


def black_scholes_price(
    spot: float,
    strike: float,
    years: float,
    vol: float,
    *,
    rate: float = 0.04,
    option_type: str = "call",
) -> float:
    """European option price. Dividends are ignored, which is a real limitation.

    On a dividend-paying underlying this overstates a call and understates a put,
    and the resulting implied volatility inherits that bias. The effect is small
    on the short expiries used here and it is not zero; it is left uncorrected
    rather than corrected with a guessed yield, because a wrong dividend
    assumption is harder to notice than a documented omission.
    """
    if years <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        # At or past expiry the option is worth its intrinsic value and nothing
        # else. Returning a model price here would invent time value that the
        # contract no longer has.
        intrinsic = (
            max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
        )
        return intrinsic

    d1, d2 = _d1_d2(spot, strike, rate, vol, years)
    discount = math.exp(-rate * years)
    if option_type == "call":
        return spot * _norm_cdf(d1) - strike * discount * _norm_cdf(d2)
    return strike * discount * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    years: float,
    *,
    rate: float = 0.04,
    option_type: str = "call",
    tolerance: float = 1e-6,
    max_iterations: int = 200,
    min_price: float = 0.02,
) -> float | None:
    """Solve for the volatility that reproduces `price`, or None if it cannot.

    Returns None rather than a number whenever the price sits outside the
    no-arbitrage band, which on this data means a stale print, a crossed
    quote, or a contract that has not traded. That None is load-bearing: an IV
    of 0.0 or a clamped 5.0 would flow into a rank and quietly move a position.

    `min_price` rejects penny prints, and it is not a rounding convenience. A
    one-cent mark on a deep out-of-the-money contract is inside its own bid-ask
    spread, so it carries no information -- but it is a perfectly solvable
    price, and it solves to something enormous. A $0.0001 print on a 200-strike
    with the underlying at 100 and four days to run returns a 168% implied
    volatility that is entirely an artifact of the tick. `data/options/bars/`
    is full of 0.01 marks, so without this guard the highest implied
    volatilities in any scan would be the least meaningful rows in it.
    """
    if _clean(price) is None or _clean(spot) is None or _clean(strike) is None:
        return None
    if _clean(years) is None:
        return None
    if years <= 0 or spot <= 0 or strike <= 0 or price < min_price:
        return None

    discount = math.exp(-rate * years)
    if option_type == "call":
        lower_bound = max(spot - strike * discount, 0.0)
        upper_bound = spot
    else:
        lower_bound = max(strike * discount - spot, 0.0)
        upper_bound = strike * discount

    # Strictly inside the bounds, not merely within them: a price AT the
    # intrinsic floor implies zero volatility and one at the ceiling implies
    # infinite, and neither is a usable estimate.
    if not lower_bound + 1e-12 < price < upper_bound - 1e-12:
        return None

    low, high = 1e-6, 5.0
    if (
        black_scholes_price(spot, strike, years, high, rate=rate, option_type=option_type)
        < price
    ):
        return None

    for _ in range(max_iterations):
        mid = 0.5 * (low + high)
        value = black_scholes_price(
            spot, strike, years, mid, rate=rate, option_type=option_type
        )
        if abs(value - price) < tolerance:
            return mid
        if value < price:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


@dataclass(frozen=True)
class Greeks:
    """Per-share sensitivities. Multiply by 100 for a contract, never silently."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

    def render(self) -> str:
        return (
            f"delta {self.delta:+.3f}  gamma {self.gamma:+.4f}  "
            f"vega {self.vega:+.3f}  theta {self.theta:+.3f}/day  "
            f"rho {self.rho:+.3f}"
        )


def greeks(
    spot: float,
    strike: float,
    years: float,
    vol: float,
    *,
    rate: float = 0.04,
    option_type: str = "call",
) -> Greeks | None:
    """The five standard sensitivities, per share of underlying.

    `vega` is per one percentage point of volatility and `theta` is per calendar
    day, because those are the units a person reasons in. The raw partials are
    per unit vol and per year; converting here rather than at the call site is
    the difference between a number that reads as small and one that is.
    """
    if years <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        return None

    d1, d2 = _d1_d2(spot, strike, rate, vol, years)
    root_t = math.sqrt(years)
    discount = math.exp(-rate * years)
    pdf = _norm_pdf(d1)

    gamma = pdf / (spot * vol * root_t)
    vega = spot * pdf * root_t / 100.0

    if option_type == "call":
        delta = _norm_cdf(d1)
        theta = (
            -spot * pdf * vol / (2.0 * root_t) - rate * strike * discount * _norm_cdf(d2)
        ) / 365.0
        rho = strike * years * discount * _norm_cdf(d2) / 100.0
    else:
        delta = _norm_cdf(d1) - 1.0
        theta = (
            -spot * pdf * vol / (2.0 * root_t) + rate * strike * discount * _norm_cdf(-d2)
        ) / 365.0
        rho = -strike * years * discount * _norm_cdf(-d2) / 100.0

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


# -- derived signals ---------------------------------------------------------


def iv_rank(current: float | None, history: list[float]) -> float | None:
    """Where today's implied volatility sits in its own trailing range, 0-1.

    Rank rather than percentile: `(iv - min) / (max - min)`. Percentile answers
    "how often was it lower", which a single spike barely moves; rank answers
    "how high is it against the range", which is the question being asked when
    deciding whether options are pricing unusual risk right now.

    Needs 30 observations. Below that the min and max are whatever the short
    sample happened to contain and the rank is noise with a decimal point.
    """
    current = _clean(current)
    history = [h for h in (_clean(x) for x in history) if h is not None]
    if current is None or len(history) < 30:
        return None
    low, high = min(history), max(history)
    if high - low < 1e-9:
        return None
    return float(min(max((current - low) / (high - low), 0.0), 1.0))


def skew_25_delta(
    put_iv: float | None, call_iv: float | None, atm_iv: float | None
) -> float | None:
    """(25-delta put IV - 25-delta call IV) / ATM IV: the price of crash cover.

    Positive is the normal state for equities -- puts cost more than calls
    because the demand for protection is one-sided. What matters is the LEVEL
    against the name's own history, not the sign. A steepening skew says the
    option market is paying up for downside while the share price may be saying
    nothing at all.

    Normalised by ATM IV so a high-volatility name and a quiet one are
    comparable; the raw difference is mostly a restatement of the vol level.
    """
    put_iv, call_iv, atm_iv = _clean(put_iv), _clean(call_iv), _clean(atm_iv)
    if put_iv is None or call_iv is None or atm_iv is None or atm_iv <= 0:
        return None
    return _clean((put_iv - call_iv) / atm_iv)


def term_structure_slope(front_iv: float | None, back_iv: float | None) -> float | None:
    """(back - front) / front. Negative is backwardation: stress priced now.

    In calm markets the curve slopes up, because more time means more room to
    move. When the front month prices above the back, the option market is
    saying the risk is dated -- an earnings report, a court ruling, a Fed
    meeting -- and a position opened into it is taking that event whether or not
    the thesis has anything to do with it.
    """
    front_iv, back_iv = _clean(front_iv), _clean(back_iv)
    if front_iv is None or back_iv is None or front_iv <= 0:
        return None
    return _clean((back_iv - front_iv) / front_iv)


def iv_minus_realized(implied: float | None, realized: float | None) -> float | None:
    """The variance risk premium in volatility points.

    Usually positive: options are on average priced above what subsequently
    happens, which is the premium paid for insurance. A sharply negative reading
    -- realised running above implied -- means the underlying is moving more
    than its options are priced for, and any volatility-scaled position size
    computed from realised vol alone is about to be wrong in the direction that
    hurts.
    """
    implied, realized = _clean(implied), _clean(realized)
    if implied is None or realized is None:
        return None
    return _clean(implied - realized)
