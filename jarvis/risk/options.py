"""Option risk: the blocker that keeps option orders out of the pipeline.

`docs/ROBINHOOD_CAPABILITIES.md` records options as available and verified on the
agentic account, and records why nothing may trade them: "assignment risk,
collateral requirements, expiry, pin risk and the fact that an option is a
decaying instrument are all absent from the current risk envelope." This module
is that envelope.

It is built as **hard constraints, not estimates**, and the reason is a data
fact rather than a preference. There is no historical option bid/ask, open
interest or implied volatility on this plan, so an option strategy cannot be
backtested, which means any estimated risk model here could never be validated
against anything. An unvalidated estimate presented as a risk number is worse
than no number at all. Every rule below is instead something that is true by
the arithmetic of the contract.

Six things the equity envelope gets wrong when applied to an option.

**Total loss is the modal outcome, not the tail.** An out-of-the-money long
option expiring worthless is the single most likely path, not a disaster
scenario. Equity sizing asks "how much do I lose if the stop is hit"; option
sizing has to assume the entire premium is gone, because most of the time it is.

**The multiplier is 100.** A sizing error here is not 10% off, it is 100x off.
Contracts are counted separately from shares everywhere in this module for that
reason, and nothing silently converts between them.

**A short leg can be assigned, including early.** Assignment turns an option
position into a stock position without asking, and an American option can be
assigned any time it is in the money, not only at expiry. Collateral has to be
reserved for that outcome rather than for the option's own market value.

**Expiry is a deadline the thesis does not control.** A 2-20 day swing thesis
expressed in an option expiring in three days is not the same trade; it is a bet
that the move happens this week. The model refuses any structure whose expiry
precedes the intended holding period.

**Pin risk is real and asymmetric.** A short leg sitting near its strike into
expiry may or may not be assigned, and the holder finds out after the close on
Friday when nothing can be done about it.

**The spread is the cost, not the fee.** $0.04 a contract is irrelevant. The
measured round trip on this account is ~1.9%, nine times the 21.6bps equity
cost, so an option thesis needs roughly nine times the edge to break even.

Nothing here enables anything. `allow_options` is false in `risk_policy.yaml` and
turning it on is an operator edit, as the capabilities document requires. This
module makes it *possible* to enable safely; it does not do so.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

__all__ = [
    "CONTRACT_MULTIPLIER",
    "OptionAction",
    "OptionLeg",
    "OptionRight",
    "OptionRiskModel",
    "OptionRiskVerdict",
    "OptionStructure",
    "is_option_symbol",
]

# Shares per contract. Named rather than inlined because a bare 100 in a sizing
# expression is the easiest thing in this file to misread.
CONTRACT_MULTIPLIER = Decimal("100")

ZERO = Decimal("0")

# OCC option symbol: root, 6-digit expiry, C or P, 8-digit strike in
# thousandths. AAPL261218C00200000 is a December 2026 200-strike call.
_OCC = re.compile(r"^[A-Z][A-Z0-9.\-]{0,5}\d{6}[CP]\d{8}$")


def is_option_symbol(symbol: str) -> bool:
    """Whether a ticker is an OCC option contract rather than an equity.

    Used by `RiskManager` to refuse an option reaching the equity sizing path,
    where one contract would be treated as one share instead of the hundred it
    controls. Pattern-matched rather than looked up because the check has to
    work before any provider is consulted, and a symbol that merely *looks*
    like a contract is one this path should decline either way.
    """
    return bool(_OCC.match(symbol.strip().upper()))


class OptionRight(StrEnum):
    CALL = "call"
    PUT = "put"


class OptionAction(StrEnum):
    BUY_TO_OPEN = "buy_to_open"
    SELL_TO_OPEN = "sell_to_open"
    BUY_TO_CLOSE = "buy_to_close"
    SELL_TO_CLOSE = "sell_to_close"

    @property
    def is_short(self) -> bool:
        return self in {OptionAction.SELL_TO_OPEN, OptionAction.SELL_TO_CLOSE}

    @property
    def is_opening(self) -> bool:
        return self in {OptionAction.BUY_TO_OPEN, OptionAction.SELL_TO_OPEN}


@dataclass(frozen=True)
class OptionLeg:
    """One leg. Quantities are in CONTRACTS, never shares."""

    symbol: str
    right: OptionRight
    strike: Decimal
    expiry: dt.date
    action: OptionAction
    contracts: int = 1
    premium: Decimal | None = None  # per share, as quoted

    def __post_init__(self) -> None:
        if self.contracts <= 0:
            raise ValueError("contracts must be positive")
        if self.strike <= ZERO:
            raise ValueError("strike must be positive")

    @property
    def is_short(self) -> bool:
        return self.action.is_short

    @property
    def notional_if_assigned(self) -> Decimal:
        """What assignment would cost or deliver, in dollars.

        Strike times the multiplier times contracts. This is the number that
        matters for collateral, and it is routinely an order of magnitude larger
        than the premium -- a $2 put on a $200 stock costs $200 and obligates
        $19,800.
        """
        return self.strike * CONTRACT_MULTIPLIER * Decimal(self.contracts)

    def days_to_expiry(self, as_of: dt.date) -> int:
        return (self.expiry - as_of).days


@dataclass(frozen=True)
class OptionStructure:
    """One to four legs traded together, as the broker accepts them."""

    legs: tuple[OptionLeg, ...]
    underlying_price: Decimal
    net_debit: Decimal | None = None

    def __post_init__(self) -> None:
        if not 1 <= len(self.legs) <= 4:
            raise ValueError(
                f"{len(self.legs)} legs; the broker accepts 1 to 4"
            )
        underlyings = {leg.symbol.upper() for leg in self.legs}
        if len(underlyings) > 1:
            raise ValueError(
                f"legs span several underlyings {sorted(underlyings)}; this "
                "model reasons about one underlying at a time and a multi-name "
                "structure would need correlation it does not have"
            )

    @property
    def symbol(self) -> str:
        return self.legs[0].symbol.upper()

    @property
    def short_legs(self) -> tuple[OptionLeg, ...]:
        return tuple(leg for leg in self.legs if leg.is_short)

    @property
    def long_legs(self) -> tuple[OptionLeg, ...]:
        return tuple(leg for leg in self.legs if not leg.is_short)

    @property
    def nearest_expiry(self) -> dt.date:
        return min(leg.expiry for leg in self.legs)

    def days_to_expiry(self, as_of: dt.date) -> int:
        return (self.nearest_expiry - as_of).days


class OptionRiskVerdict(StrEnum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass
class OptionRiskAssessment:
    """What the model concluded, and every reason behind it."""

    verdict: OptionRiskVerdict
    max_loss: Decimal | None = None
    collateral_required: Decimal = ZERO
    reasons: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_approved(self) -> bool:
        return self.verdict is OptionRiskVerdict.APPROVED

    def render(self) -> str:
        lines = [f"OPTION RISK: {self.verdict.value}"]
        if self.max_loss is not None:
            lines.append(f"  max loss     ${self.max_loss:,.2f}")
        else:
            lines.append("  max loss     UNDEFINED")
        lines.append(f"  collateral   ${self.collateral_required:,.2f}")
        lines += [f"  - {r}" for r in self.reasons]
        lines += [f"  ! {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass(frozen=True)
class OptionRiskModel:
    """Deterministic option risk checks. Refuses whatever it cannot bound."""

    # A structure whose worst case cannot be computed is refused outright. This
    # is the same rule the equity path applies -- a trade whose loss is
    # unquantified cannot be sized or compared against holding cash -- and it is
    # what keeps a naked short call out regardless of what the broker permits.
    require_defined_max_loss: bool = True

    # An option expiring inside the intended hold is a different trade from the
    # one the thesis describes.
    min_days_to_expiry: int = 7

    # Inside this many days a short leg near its strike faces assignment the
    # holder learns about after Friday's close, with nothing to be done.
    pin_risk_days: int = 3

    # Max share of account value at risk in option premium at once. Deliberately
    # small: premium is not a stop-protected position, it is money that is
    # usually gone.
    max_premium_at_risk_pct: Decimal = Decimal("0.05")

    # Measured on this account: ~1.9% round trip against 21.6bps for equities.
    round_trip_cost_pct: Decimal = Decimal("0.019")

    def max_loss(self, structure: OptionStructure) -> Decimal | None:
        """Worst case at expiry in dollars, or None when it cannot be bounded.

        Computed by evaluating the expiry payoff rather than by pattern-matching
        named structures. The payoff of any combination of legs is piecewise
        linear with kinks only at the strikes, so the worst case over the whole
        price line is the worst of: zero, each strike, and far above the highest
        strike. That is general across all one-to-four-leg combinations the
        broker accepts, and it does not need to know what a "bear call spread"
        is called.

        An earlier version special-cased coverage and got it backwards. It
        required a long call at or *below* the short strike, when in fact a long
        call at any strike bounds a short call: above the long strike the two
        move together and the position stops losing. The strike gap sets the
        size of the maximum loss, not whether one exists. A payoff evaluation
        cannot make that mistake, which is the main reason for preferring it.

        None means genuinely unbounded, not a failure to compute, and it is
        returned in two cases. Net short calls above the highest strike lose
        without limit as the underlying rises. And a structure whose legs expire
        on different dates cannot be settled by this arithmetic at all: at the
        near expiry the far leg still has time value that depends on the implied
        volatility then, which is not a property of the contract. Refusing a
        calendar is the honest answer for a model built only on what is certain.

        Stock coverage is deliberately not considered. A covered call is only
        covered while the shares are held and unencumbered, this model is not
        handed the position book, and claiming coverage it cannot verify is what
        turns a covered call into a naked one.
        """
        expiries = {leg.expiry for leg in structure.legs}
        if len(expiries) > 1:
            return None

        # Above the highest strike every call is in the money and the position's
        # slope is the net long call quantity. Negative slope means the loss
        # grows without limit.
        net_call_slope = sum(
            (-leg.contracts if leg.is_short else leg.contracts)
            for leg in structure.legs
            if leg.right is OptionRight.CALL
        )
        if net_call_slope < 0:
            return None

        strikes = sorted({leg.strike for leg in structure.legs})
        probes = [ZERO, *strikes, strikes[-1] * Decimal("2")]
        worst = min(self._payoff_at(structure, price) for price in probes)
        # A structure that cannot lose still reports zero rather than a profit:
        # this is a loss figure, and a negative loss is not a risk number.
        return max(-worst, ZERO)

    @staticmethod
    def _payoff_at(structure: OptionStructure, price: Decimal) -> Decimal:
        """Profit or loss at expiry if the underlying settles at `price`."""
        total = ZERO
        for leg in structure.legs:
            premium = leg.premium if leg.premium is not None else ZERO
            size = CONTRACT_MULTIPLIER * Decimal(leg.contracts)
            if leg.right is OptionRight.CALL:
                intrinsic = max(price - leg.strike, ZERO)
            else:
                intrinsic = max(leg.strike - price, ZERO)
            if leg.is_short:
                total += (premium - intrinsic) * size
            else:
                total += (intrinsic - premium) * size
        return total

    def collateral_required(self, structure: OptionStructure) -> Decimal:
        """Cash a short leg ties up until it expires or is closed.

        A short put must be cash-secured at the strike, which is the number that
        surprises people: a $2 premium on a $200 stock obligates $19,800 of cash
        the account cannot use for anything else.
        """
        collateral = ZERO
        for leg in structure.short_legs:
            if leg.right is OptionRight.PUT:
                premium = leg.premium if leg.premium is not None else ZERO
                collateral += leg.notional_if_assigned - (
                    premium * CONTRACT_MULTIPLIER * Decimal(leg.contracts)
                )
        return collateral

    def evaluate(
        self,
        structure: OptionStructure,
        *,
        account_value: Decimal,
        available_cash: Decimal,
        intended_holding_days: int,
        allow_options: bool,
        as_of: dt.date | None = None,
    ) -> OptionRiskAssessment:
        """Approve or refuse an option structure. Refusal is final.

        `allow_options` comes from `risk_policy.yaml` and defaults to false.
        Enabling options is an operator edit to that file, as
        docs/ROBINHOOD_CAPABILITIES.md requires -- not a caller's argument, and
        not a feature flag.
        """
        today = as_of or dt.date.today()
        reasons: list[str] = []
        warnings: list[str] = []

        if not allow_options:
            return OptionRiskAssessment(
                verdict=OptionRiskVerdict.REJECTED,
                reasons=(
                    "options are disabled in risk_policy.yaml (allow_options: "
                    "false). Enabling them is an operator edit to that file, "
                    "not a runtime decision.",
                ),
            )

        loss = self.max_loss(structure)
        collateral = self.collateral_required(structure)

        if loss is None:
            reasons.append(
                "maximum loss is unbounded: the structure holds a short call "
                "with no long call at or below its strike. A trade whose worst "
                "case cannot be stated cannot be sized or compared against "
                "holding cash."
            )
            return OptionRiskAssessment(
                verdict=OptionRiskVerdict.REJECTED,
                max_loss=None,
                collateral_required=collateral,
                reasons=tuple(reasons),
            )

        if any(leg.premium is None for leg in structure.legs):
            reasons.append(
                "at least one leg has no premium, so the loss cannot be "
                "computed from the structure alone"
            )

        days = structure.days_to_expiry(today)
        if days < 0:
            reasons.append(f"nearest leg expired {-days} days ago")
        elif days < self.min_days_to_expiry:
            reasons.append(
                f"nearest expiry is {days} days out, inside the "
                f"{self.min_days_to_expiry}-day floor"
            )
        if 0 <= days < intended_holding_days:
            reasons.append(
                f"expiry in {days} days precedes the intended {intended_holding_days}"
                "-day hold: an option that expires before the thesis resolves is "
                "a bet on the timing, not on the thesis"
            )

        if structure.short_legs and days <= self.pin_risk_days:
            near_strike = [
                leg
                for leg in structure.short_legs
                if abs(leg.strike - structure.underlying_price)
                / structure.underlying_price
                < Decimal("0.03")
            ]
            if near_strike:
                reasons.append(
                    f"short leg within 3% of the strike with {days} days to "
                    "expiry: assignment is decided after Friday's close and "
                    "cannot be managed once it is"
                )

        if account_value > ZERO:
            at_risk = loss / account_value
            if at_risk > self.max_premium_at_risk_pct:
                reasons.append(
                    f"maximum loss ${loss:,.2f} is {at_risk:.1%} of the account, "
                    f"over the {self.max_premium_at_risk_pct:.1%} cap. Premium is "
                    "not a stop-protected position; it is money that is usually "
                    "gone."
                )

        if collateral > available_cash:
            reasons.append(
                f"collateral ${collateral:,.2f} exceeds available cash "
                f"${available_cash:,.2f}: a short put must be secured at the "
                "strike, not at the premium"
            )

        cost = self._round_trip_cost(structure)
        if cost > ZERO and loss > ZERO:
            warnings.append(
                f"round trip costs about ${cost:,.2f} at the measured 1.9% "
                "spread, nine times the equity round trip; the thesis needs "
                "roughly nine times the edge to break even"
            )
        if structure.short_legs:
            warnings.append(
                "short leg present: American options can be assigned early, at "
                "any time they are in the money, turning this into a stock "
                "position without asking"
            )

        verdict = (
            OptionRiskVerdict.REJECTED if reasons else OptionRiskVerdict.APPROVED
        )
        return OptionRiskAssessment(
            verdict=verdict,
            max_loss=loss,
            collateral_required=collateral,
            reasons=tuple(reasons),
            warnings=tuple(warnings),
        )

    def _round_trip_cost(self, structure: OptionStructure) -> Decimal:
        gross = ZERO
        for leg in structure.legs:
            premium = leg.premium if leg.premium is not None else ZERO
            gross += premium * CONTRACT_MULTIPLIER * Decimal(leg.contracts)
        return gross * self.round_trip_cost_pct
