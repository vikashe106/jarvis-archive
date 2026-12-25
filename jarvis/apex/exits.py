"""Where a stop and a target belong, given what the name actually does.

`ExitPlanStore` holds exit plans and enforces that they only ever ratchet
tighter. `exit_proposals` walks a decision to the gates. Neither decides where
the levels go, and this is that missing piece: it proposes levels, and something
else is always responsible for acting on them.

**A stop is a volatility decision before it is a risk-appetite decision.** An 8%
stop is three different instruments depending on what it is attached to. On VOO
at 12.8% annualised it is a four-sigma move over a ten-day hold and will
essentially never trigger except in a crisis. On RKLB at 93.6% it is well inside
one sigma, so ordinary Tuesday noise closes the position at a loss -- repeatedly,
each time paying the spread, in a name that then continues in the direction of
the thesis. Every stop here is therefore placed in sigma units scaled to the
intended holding period, and the percentage falls out of that rather than going
in.

**Wider stops are not more dangerous, because size absorbs the difference.** The
instinct is that a wide stop risks more. It does not, if sizing is done
afterwards: risk per trade is `position size x stop distance`, so a stop twice as
far away with a position half as large risks the same dollars and survives twice
the noise. `risk_scaled_size` makes that explicit, and it is the reason a
high-volatility name ends up small rather than ends up stopped out.

**Targets are set against the stop, never against a hoped-for price.** A target
is `reward_ratio` times the stop distance, because the only defensible statement
available is a ratio -- this project cannot estimate how far a name will travel,
and picking a round number that sounds good is how a 1.5:1 plan silently becomes
0.6:1.

**Nothing here guarantees a loss is capped.** A stop is an instruction to sell
at the next available price once a level trades, not a contract to sell at that
level. A gap opens through it. `docs/ROBINHOOD_CAPABILITIES.md` records that
broker stops are regular-hours only on this account, so every overnight move is
unprotected by construction, and a fractional position cannot carry a
broker-side stop at all. `gap_exposure` reports what the stop does not cover
rather than leaving the impression that it covers everything.

**Exits ratchet in one direction only.** Every level this module produces is
meant to be passed to `ExitPlan.tighten_to`, which refuses anything that loosens
protection. Safety invariant 8 prohibits widening a stop because a trade is
losing, and nothing here is permitted to compute a reason to.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "ExitLevels",
    "ExitPolicy",
    "gap_exposure",
    "plan_exit",
    "risk_scaled_size",
    "thesis_break",
    "trail_stop",
]

TRADING_DAYS = 252.0


@dataclass(frozen=True)
class ExitPolicy:
    """How far a stop sits, in units of the name's own movement."""

    stop_sigmas: float = 2.0
    """Stop distance in standard deviations of the holding-period move. Two
    sigma leaves roughly a 5% chance of a purely random touch on a normal
    assumption -- and returns are fat-tailed, so the true rate is higher. Below
    about 1.5 the stop is measuring noise rather than thesis failure."""

    holding_days: int = 20
    reward_ratio: float = 2.0
    max_stop_pct: float = 0.35
    min_stop_pct: float = 0.03
    conviction_exit: float = 0.30
    """Conviction below which the thesis is treated as broken regardless of
    price. A position can be profitable and no longer worth holding."""


def holding_period_sigma(volatility: float, holding_days: int) -> float:
    """The one-sigma move over the hold, from annualised volatility.

    Square-root-of-time scaling, which assumes independent daily returns. Real
    returns are not independent -- volatility clusters -- so this understates
    the move during exactly the stressed periods when a stop matters most.
    """
    if volatility <= 0 or holding_days <= 0:
        return 0.0
    return volatility * math.sqrt(holding_days / TRADING_DAYS)


@dataclass(frozen=True)
class ExitLevels:
    """A proposed stop and target, with what they do and do not protect."""

    symbol: str
    entry: float
    stop: float
    target: float
    stop_pct: float
    target_pct: float
    sigmas: float
    reward_risk: float
    notes: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"  {self.symbol:<6} entry ${self.entry:,.2f}  "
            f"stop ${self.stop:,.2f} ({self.stop_pct:.1%})  "
            f"target ${self.target:,.2f} ({self.target_pct:+.1%})",
            f"         stop sits {self.sigmas:.1f} sigma out; "
            f"reward:risk {self.reward_risk:.1f}:1",
        ]
        lines.extend(f"         note  {n}" for n in self.notes)
        return "\n".join(lines)


def plan_exit(
    symbol: str,
    *,
    entry: float,
    volatility: float,
    policy: ExitPolicy | None = None,
) -> ExitLevels | None:
    """Propose a stop and target sized to what this name actually does.

    Returns None when volatility is unknown: a stop placed without knowing the
    name's movement is a number chosen for how it looks, and this project's
    whole posture is that such a number is worse than an explicit absence.
    """
    policy = policy or ExitPolicy()
    if entry <= 0 or volatility <= 0:
        return None

    sigma = holding_period_sigma(volatility, policy.holding_days)
    raw_stop_pct = policy.stop_sigmas * sigma
    notes: list[str] = []

    stop_pct = raw_stop_pct
    if stop_pct > policy.max_stop_pct:
        stop_pct = policy.max_stop_pct
        notes.append(
            f"a {policy.stop_sigmas:.0f}-sigma stop on {volatility:.0%} vol would "
            f"sit {raw_stop_pct:.0%} away, past the {policy.max_stop_pct:.0%} cap: "
            "the stop is now INSIDE normal movement for this name and will be "
            "touched by noise, so size for that rather than trusting it"
        )
    elif stop_pct < policy.min_stop_pct:
        stop_pct = policy.min_stop_pct
        notes.append(
            f"a {policy.stop_sigmas:.0f}-sigma stop would sit only "
            f"{raw_stop_pct:.1%} away, inside the spread for most names; "
            f"widened to the {policy.min_stop_pct:.0%} floor"
        )

    target_pct = stop_pct * policy.reward_ratio
    return ExitLevels(
        symbol=symbol,
        entry=entry,
        stop=entry * (1.0 - stop_pct),
        target=entry * (1.0 + target_pct),
        stop_pct=stop_pct,
        target_pct=target_pct,
        sigmas=stop_pct / sigma if sigma > 0 else 0.0,
        reward_risk=policy.reward_ratio,
        notes=notes,
    )


def risk_scaled_size(
    capital_usd: float, stop_pct: float, *, max_risk_pct: float = 0.01
) -> float:
    """Position notional such that a stopped-out trade loses `max_risk_pct`.

    `capital * max_risk / stop_pct`. This is the calculation that makes a wide
    stop safe: risk is the product of size and stop distance, so the two trade
    off exactly, and a name needing a 30% stop simply gets a small position
    instead of a tight stop it would be shaken out of.
    """
    if stop_pct <= 0 or capital_usd <= 0:
        return 0.0
    return capital_usd * max_risk_pct / stop_pct


def trail_stop(current_stop: float, price: float, stop_pct: float) -> float:
    """Raise a stop behind a rising price. Never lowers it.

    The `max` is the entire function and it is not a convenience. Safety
    invariant 8 prohibits widening a stop because a trade is losing, and the
    failure mode it guards is not malice but arithmetic: a trailing calculation
    applied to a falling price produces a lower number every time it runs, and
    a version of this that simply assigned the result would walk the stop down
    to zero one tick at a time while appearing to manage the position.
    """
    if price <= 0 or not 0.0 < stop_pct < 1.0:
        return current_stop
    return max(current_stop, price * (1.0 - stop_pct))


def gap_exposure(stop_pct: float, volatility: float) -> tuple[float, str]:
    """What the stop does not cover: the overnight move it cannot catch.

    Broker stops on this account are regular-hours only, so the gap between
    one close and the next open is unprotected however tight the stop is. This
    returns the one-day sigma and a sentence naming the exposure, because a
    stop reported without it invites the belief that the downside is bounded.
    """
    daily_sigma = volatility / math.sqrt(TRADING_DAYS)
    return (
        daily_sigma,
        f"stops are regular-hours only here, so an overnight gap passes straight "
        f"through this {stop_pct:.1%} stop; a one-day move is {daily_sigma:.1%} "
        f"at one sigma and gaps of three sigma or worse are what earnings and "
        f"headlines produce",
    )


def thesis_break(
    conviction: float | None, *, policy: ExitPolicy | None = None
) -> tuple[bool, str]:
    """Whether the reason for holding has gone, independent of the price.

    A separate question from the stop, and the more important one. A stop asks
    whether the position has moved against you; this asks whether you would open
    it again today. A position can be comfortably in profit and still be one
    whose thesis has evaporated, and that is the case nobody exits without a
    rule, because the profit feels like evidence the thesis is working.

    An UNSCORED name (conviction None) is not treated as a break. Absent
    evidence is not evidence of deterioration, and letting a data outage close
    positions would make a provider failure into a liquidation.
    """
    policy = policy or ExitPolicy()
    if conviction is None:
        return False, (
            "conviction unavailable: not treated as a thesis break, because a "
            "data gap must not be able to close a position"
        )
    if conviction < policy.conviction_exit:
        return True, (
            f"conviction {conviction:.2f} is below the "
            f"{policy.conviction_exit:.2f} exit floor: the reason for holding "
            "this no longer reads as present, whatever the price has done"
        )
    return False, f"conviction {conviction:.2f} still above the exit floor"
