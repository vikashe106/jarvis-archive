"""The arithmetic of leverage, and what it costs to hold.

APEX is allowed to reach for leverage. This module is what makes that a
calculation rather than a mood.

Four facts shape the design, and each contradicts the way leverage is usually
discussed.

**The cost of leverage is not the expense ratio.** A 3x fund charging 95bps is
not costing you 95bps. Continuously rebalanced L-times exposure grows at
`L*mu - L^2*sigma^2/2` in log terms, against `L*(mu - sigma^2/2)` for L times
the underlying's own growth. The gap, `(L^2 - L)*sigma^2/2`, is the real bill.
On QQQ at 22% vol it is 14.5%/yr at 3x -- fifteen times the expense ratio, and
it is charged whether the fund is up or down.

**That bill is a volatility bill, not a direction bill.** It is quadratic in
sigma and independent of mu. Leverage is therefore a bet on the *regime*, not
on the direction: in a low-vol uptrend 3x is close to free, and in a high-vol
market that ends where it started it is ruinous while the underlying is flat.
`breakeven_drift` is the number that says which world you are in.

**There is an optimal leverage and it is usually below 2.** Growth is maximised
at `L* = mu/sigma^2`, and past that point more leverage lowers expected growth
while still raising variance. At a 6% equity risk premium and 18% vol, L* is
1.85. This is not a conservative opinion; it is where the derivative is zero.
Leverage above L* is not "more aggressive" -- it is worse on both axes at once.

**mu is the one input nobody can estimate.** Everything else here -- sigma,
drag, breakeven, drawdown odds -- converges on far less data than mu does, and
this project's own ledger (46 entries, 20 trials, 0 adoptions) is the record of
trying to estimate mu from this data and failing. So no function here takes mu
as a known quantity. It enters as a named assumption the caller supplies, and
`sensitivity` sweeps it, because an answer that changes sign across plausible
mu is not an answer.

The account this serves holds ~$1.5k. Leveraged ETFs are the cheap way to
express conviction at that size; a single option contract on a $700 index proxy
is not affordable, which `contracts_affordable` reports plainly rather than
returning a fractional contract nobody can buy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "LeverageAnalysis",
    "analyse",
    "breakeven_drift",
    "contracts_affordable",
    "drawdown_probability",
    "levered_growth_rate",
    "optimal_leverage",
    "reset_wipeout_move",
    "sensitivity",
    "variance_drag",
]


def variance_drag(leverage: float, volatility: float) -> float:
    """The annual cost of holding L-times exposure, in log-return terms.

    `(L^2 - L) * sigma^2 / 2`, the gap between what L-times daily exposure
    compounds to and L times what the underlying compounds to.

    Note the sign convention: this is zero at L=1 and, for 0 < L < 1, it is
    NEGATIVE. De-levering pays you this amount. That is not a quirk of the
    formula -- holding half exposure genuinely compounds above half the
    underlying's growth, which is the same effect running in reverse.
    """
    return (leverage**2 - leverage) * volatility**2 / 2.0


def levered_growth_rate(drift: float, volatility: float, leverage: float) -> float:
    """Expected log growth of continuously rebalanced L-times exposure.

    `L*mu - L^2*sigma^2/2`. `drift` is the ARITHMETIC expected return of the
    underlying, not its compound growth rate; passing a CAGR here understates
    the drift by sigma^2/2 and will make leverage look worse than it is.
    """
    return leverage * drift - (leverage**2) * volatility**2 / 2.0


def optimal_leverage(drift: float, volatility: float) -> float:
    """The growth-maximising leverage, `mu / sigma^2`.

    This is the full-Kelly leverage, and it should be read as a ceiling that is
    already too high rather than as a target. Kelly maximises long-run growth
    while accepting drawdowns almost nobody holds through: at full Kelly a 50%
    drawdown is a routine event, not a tail. Half-Kelly gives up 25% of the
    growth for roughly half the drawdown, which is why practitioners use it.

    Returns infinity at zero volatility, which is a signal that the inputs are
    wrong rather than an invitation.
    """
    if volatility <= 0:
        return math.inf
    return drift / volatility**2


def breakeven_drift(leverage: float, volatility: float) -> float:
    """The underlying drift at which L-times exactly matches 1-times growth.

    Setting `L*mu - L^2*sigma^2/2 = mu - sigma^2/2` and solving gives the clean
    result `mu = sigma^2 * (L + 1) / 2`, independent of how it was reached.

    This is the single most useful number here. It turns "is leverage worth it"
    from an argument into a comparison: 3x on a 22%-vol index needs the index to
    return more than 9.7%/yr arithmetic just to tie holding it unlevered. Above
    that, leverage wins and wins big; below it the position bleeds whether or
    not the call on direction was right.
    """
    if leverage == 1.0:
        return 0.0
    return volatility**2 * (leverage + 1.0) / 2.0


def drawdown_probability(
    drift: float, volatility: float, leverage: float, depth: float
) -> float:
    """Probability that L-times exposure EVER falls `depth` from a running high.

    For a log-price with drift g and volatility v, the chance of ever drawing
    down by a factor x is `(1 - x)^(2g/v^2)` when g > 0, and 1.0 when g <= 0.

    "Ever" is the word that matters, and the reason this is reported instead of
    an annual figure. A 40% drawdown a strategy survives is still the event that
    makes a person sell at the bottom, and it does not need to be likely in any
    given year to be near-certain over a holding life.
    """
    if not 0.0 < depth < 1.0:
        raise ValueError(f"depth must be a fraction strictly in (0, 1), got {depth}")
    growth = levered_growth_rate(drift, volatility, leverage)
    if growth <= 0:
        return 1.0
    levered_variance = (leverage * volatility) ** 2
    if levered_variance <= 0:
        return 0.0
    exponent = 2.0 * growth / levered_variance
    return float((1.0 - depth) ** exponent)


def reset_wipeout_move(leverage: float) -> float:
    """The one-day underlying move that takes a daily-reset fund to zero.

    `1/L`. A 3x fund is destroyed by a -33.3% session in its index; a 2x fund
    needs -50%.

    This is the risk the continuous-time maths above cannot see, because
    geometric Brownian motion has no jumps and therefore no ruin. Real funds
    reset discretely. On 2020-03-16 the S&P 500 closed -11.98%, which is -35.9%
    at 3x, and the 3x long funds survived only because exposure is rebalanced
    through the day rather than struck once at the close. Treat this number as
    the reason a 3x position is never sized as though its worst case were its
    beta times the index's worst case.
    """
    if leverage <= 0:
        raise ValueError(f"leverage must be positive, got {leverage}")
    return 1.0 / leverage


def contracts_affordable(
    capital_usd: float, premium_per_share: float, *, multiplier: int = 100
) -> tuple[int, float]:
    """How many whole option contracts `capital_usd` buys, and what they cost.

    Options trade in whole contracts of 100 shares. On a $1.5k account this
    returns 0 more often than it returns a positive number, and that zero is the
    honest answer rather than a rounding problem: a single $7.00 call on a $700
    index proxy costs $700, which is 42% of the book in one position that can
    expire worthless.

    Returned as (contracts, cost) so the caller can report the shortfall instead
    of silently sizing to a fraction of a contract that cannot be bought.
    """
    if premium_per_share <= 0:
        raise ValueError(f"premium must be positive, got {premium_per_share}")
    per_contract = premium_per_share * multiplier
    contracts = int(capital_usd // per_contract)
    return contracts, contracts * per_contract


@dataclass(frozen=True)
class LeverageAnalysis:
    """Everything decidable about one leverage choice, with mu named as a guess."""

    symbol: str
    leverage: float
    volatility: float
    assumed_drift: float
    growth: float
    unlevered_growth: float
    drag: float
    breakeven: float
    optimal: float
    wipeout_move: float
    drawdown_50: float
    notes: list[str] = field(default_factory=list)

    @property
    def beats_unlevered(self) -> bool:
        return self.growth > self.unlevered_growth

    def render(self) -> str:
        if self.leverage == 1.0:
            # The unlevered case is the baseline, not a contender against it.
            # Reporting "LOSES to 1x" for 1x is not a rounding quirk -- it reads
            # as a verdict, and a comparison table is the one place a reader will
            # take it as one.
            verdict = "the baseline"
        else:
            verdict = "BEATS 1x" if self.beats_unlevered else "LOSES to 1x"
        lines = [
            f"  {self.symbol} at {self.leverage:.1f}x  (vol {self.volatility:.1%}, "
            f"assumed drift {self.assumed_drift:.1%})",
            f"    variance drag      {self.drag:7.2%} / yr",
            f"    breakeven drift    {self.breakeven:7.2%} / yr   "
            f"-> {verdict} at the assumed drift",
            f"    log growth         {self.growth:7.2%} / yr  "
            f"vs {self.unlevered_growth:6.2%} unlevered",
            f"    growth-optimal L   {self.optimal:7.2f}x",
            f"    P(ever -50%)       {self.drawdown_50:7.1%}",
            f"    one-day wipeout    {self.wipeout_move:7.1%} move in the index",
        ]
        lines.extend(f"    note  {n}" for n in self.notes)
        return "\n".join(lines)


def analyse(
    symbol: str,
    *,
    leverage: float,
    volatility: float,
    assumed_drift: float,
) -> LeverageAnalysis:
    """Assemble the full picture for one leverage choice.

    `assumed_drift` is arithmetic, and is the caller's assumption rather than a
    measurement. It is carried into the result and printed alongside every
    number it touches, so that no figure here can later be quoted as though it
    had been estimated from data.
    """
    drag = variance_drag(leverage, volatility)
    growth = levered_growth_rate(assumed_drift, volatility, leverage)
    unlevered = levered_growth_rate(assumed_drift, volatility, 1.0)
    breakeven = breakeven_drift(leverage, volatility)
    optimal = optimal_leverage(assumed_drift, volatility)

    notes: list[str] = []
    if math.isfinite(optimal) and leverage > optimal:
        notes.append(
            f"{leverage:.1f}x is above the growth-optimal {optimal:.2f}x: at this "
            "drift more leverage lowers expected growth AND raises variance, so "
            "it is not a more aggressive version of the same bet, it is a worse one"
        )
    if assumed_drift < breakeven:
        notes.append(
            f"assumed drift {assumed_drift:.1%} is below the {breakeven:.1%} "
            "breakeven: this position bleeds even if the direction call is right"
        )
    if volatility > 0.35 and leverage >= 2.0:
        notes.append(
            f"vol {volatility:.0%} makes the drag quadratically expensive -- "
            f"{drag:.1%}/yr at {leverage:.1f}x; leverage on a name this volatile "
            "is a different trade from leverage on an index"
        )
    return LeverageAnalysis(
        symbol=symbol,
        leverage=leverage,
        volatility=volatility,
        assumed_drift=assumed_drift,
        growth=growth,
        unlevered_growth=unlevered,
        drag=drag,
        breakeven=breakeven,
        optimal=optimal,
        wipeout_move=reset_wipeout_move(leverage),
        drawdown_50=drawdown_probability(assumed_drift, volatility, leverage, 0.50),
        notes=notes,
    )


def sensitivity(
    volatility: float,
    leverage: float,
    *,
    drifts: tuple[float, ...] = (0.0, 0.04, 0.08, 0.12, 0.16),
) -> list[tuple[float, float, float, bool]]:
    """Sweep the assumed drift, because a single mu is a guess dressed as a fact.

    Returns (drift, levered growth, unlevered growth, levered wins) per drift.
    The point is where the sign changes: if leverage wins at 12% drift and loses
    at 4%, the position is a bet on the drift estimate and should be argued on
    those terms rather than on the leverage.
    """
    rows = []
    for mu in drifts:
        levered = levered_growth_rate(mu, volatility, leverage)
        plain = levered_growth_rate(mu, volatility, 1.0)
        rows.append((mu, levered, plain, levered > plain))
    return rows
