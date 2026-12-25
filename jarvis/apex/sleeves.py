"""The two-sleeve book: a core that is not traded, and a sleeve that is.

The operator's brief was specific -- roughly a third in broad index exposure
that is not expected to be clever, and the rest free to chase high-conviction
ideas including leverage. This module is that structure, and its job is to stop
the two halves from quietly becoming one.

Three things it exists to prevent.

**The core drifting into the opportunity sleeve by accident.** If the core is
"whatever VOO happens to be worth today", then a good run in the index silently
de-risks the book and a bad one silently levers it. The core is a *target*, and
drift past a band is an action, not an observation.

**Double-counting the index.** A 3x Nasdaq position in the opportunity sleeve is
not an independent bet alongside a VOO core -- it is more of the same bet, at
three times the size. `overlap_exposure` charges index-tracking positions in the
opportunity sleeve against the core, because the alternative is a book that
reads as 33% core and behaves as 70%.

**Cash being treated as a position.** Cash here is a residual, never a target.
An opportunity sleeve that cannot find enough it believes in should hold cash
and say so, rather than topping up the core to look fully invested. That is a
real signal about the opportunity set and it should survive to the report.

Sleeve limits are enforced on effective exposure, so the numbers in this module
and the ones in `sizing.py` mean the same thing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "Holding",
    "SleeveAllocation",
    "SleevePolicy",
    "classify",
    "review",
]

# Index-tracking instruments, and the effective index exposure one dollar of
# each represents. A position in any of these counts against the core, wherever
# it is held: the ticker is different, the bet is not.
INDEX_PROXIES: dict[str, float] = {
    "VOO": 1.0,
    "SPY": 1.0,
    "IVV": 1.0,
    "VTI": 1.0,
    "QQQ": 1.0,
    "QQQM": 1.0,
    "SPLG": 1.0,
    "SSO": 2.0,
    "QLD": 2.0,
    "UPRO": 3.0,
    "SPXL": 3.0,
    "TQQQ": 3.0,
    "SPXU": -3.0,
    "SQQQ": -3.0,
    "TZA": -3.0,
    "TNA": 3.0,
}


@dataclass(frozen=True)
class SleevePolicy:
    """Sleeve targets and the bands at which drift becomes an action."""

    core_target: float = 0.33
    core_band: float = 0.05
    """Rebalance when the core is more than this far from target in either
    direction. A band rather than a point: rebalancing to the exact target on
    every drift pays costs continuously to correct noise."""

    max_opportunity_gross: float = 1.20
    min_cash: float = 0.02
    max_single_opportunity: float = 0.35

    @property
    def core_floor(self) -> float:
        return self.core_target - self.core_band

    @property
    def core_ceiling(self) -> float:
        return self.core_target + self.core_band


@dataclass(frozen=True)
class Holding:
    """One position as it actually exists at the broker."""

    symbol: str
    market_value_usd: float
    leverage: float = 1.0

    @property
    def effective_exposure_usd(self) -> float:
        return self.market_value_usd * self.leverage


def classify(symbol: str) -> tuple[str, float]:
    """Sort a symbol into a sleeve and report its index exposure per dollar.

    Returns ("core", multiple) for index proxies and ("opportunity", 0.0) for
    everything else. The multiple is signed: an inverse fund returns a negative
    number, so a hedge nets against the core rather than adding to it, which is
    the arithmetic a person holding both VOO and TZA usually has not done.
    """
    proxy = INDEX_PROXIES.get(symbol.upper())
    if proxy is None:
        return "opportunity", 0.0
    return "core", proxy


@dataclass
class SleeveAllocation:
    """Where the book actually sits against where the policy says it should."""

    capital_usd: float
    core_usd: float
    opportunity_usd: float
    cash_usd: float
    core_index_exposure_usd: float
    opportunity_gross_usd: float
    policy: SleevePolicy
    actions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def core_pct(self) -> float:
        return (
            self.core_index_exposure_usd / self.capital_usd if self.capital_usd else 0.0
        )

    @property
    def opportunity_pct(self) -> float:
        return self.opportunity_gross_usd / self.capital_usd if self.capital_usd else 0.0

    @property
    def cash_pct(self) -> float:
        return self.cash_usd / self.capital_usd if self.capital_usd else 0.0

    @property
    def in_band(self) -> bool:
        return self.policy.core_floor <= self.core_pct <= self.policy.core_ceiling

    def render(self) -> str:
        flag = "in band" if self.in_band else "OUT OF BAND"
        lines = [
            f"  capital ${self.capital_usd:,.2f}",
            f"    core (index exposure)  {self.core_pct:6.1%}  "
            f"target {self.policy.core_target:.0%} "
            f"[{self.policy.core_floor:.0%}-{self.policy.core_ceiling:.0%}]  {flag}",
            f"    opportunity (gross)    {self.opportunity_pct:6.1%}  "
            f"limit {self.policy.max_opportunity_gross:.0%}",
            f"    cash                   {self.cash_pct:6.1%}",
        ]
        lines.extend(f"    action  {a}" for a in self.actions)
        lines.extend(f"    note    {n}" for n in self.notes)
        return "\n".join(lines)


def review(
    holdings: list[Holding],
    *,
    cash_usd: float,
    policy: SleevePolicy | None = None,
) -> SleeveAllocation:
    """Measure the live book against the sleeve policy and name the actions.

    Capital is market value plus cash. Note that core percentage is computed on
    signed index *exposure*, not on the market value of index funds: someone
    holding $700 of VOO and $300 of a 3x inverse fund has $700 - $900 = -$200 of
    index exposure and a core of -20%, which is a fact worth surfacing loudly
    rather than a rounding detail.
    """
    policy = policy or SleevePolicy()
    invested = sum(h.market_value_usd for h in holdings)
    capital = invested + cash_usd

    core_exposure = 0.0
    opportunity_gross = 0.0
    core_value = 0.0
    opportunity_value = 0.0
    actions: list[str] = []
    notes: list[str] = []

    for holding in holdings:
        sleeve, multiple = classify(holding.symbol)
        if sleeve == "core":
            core_exposure += holding.market_value_usd * multiple
            core_value += holding.market_value_usd
            if multiple < 0:
                notes.append(
                    f"{holding.symbol} is {multiple:.0f}x -- it is a short index "
                    f"bet of ${abs(holding.market_value_usd * multiple):,.2f} "
                    "netted against the core, not a diversifier"
                )
            elif multiple > 1:
                notes.append(
                    f"{holding.symbol} at {multiple:.0f}x contributes "
                    f"${holding.market_value_usd * multiple:,.2f} of index "
                    f"exposure on ${holding.market_value_usd:,.2f} of capital"
                )
        else:
            opportunity_gross += holding.effective_exposure_usd
            opportunity_value += holding.market_value_usd

    allocation = SleeveAllocation(
        capital_usd=capital,
        core_usd=core_value,
        opportunity_usd=opportunity_value,
        cash_usd=cash_usd,
        core_index_exposure_usd=core_exposure,
        opportunity_gross_usd=opportunity_gross,
        policy=policy,
        notes=notes,
    )

    if capital <= 0:
        allocation.notes.append("no capital: nothing to allocate")
        return allocation

    core_pct = allocation.core_pct
    if core_pct < policy.core_floor:
        shortfall = (policy.core_target - core_pct) * capital
        actions.append(
            f"core is {core_pct:.1%} against a {policy.core_target:.0%} target: "
            f"buy ${shortfall:,.2f} of index exposure"
        )
    elif core_pct > policy.core_ceiling:
        excess = (core_pct - policy.core_target) * capital
        actions.append(
            f"core is {core_pct:.1%} against a {policy.core_target:.0%} target: "
            f"${excess:,.2f} is available to move into the opportunity sleeve"
        )

    if allocation.opportunity_pct > policy.max_opportunity_gross:
        actions.append(
            f"opportunity gross {allocation.opportunity_pct:.1%} exceeds the "
            f"{policy.max_opportunity_gross:.0%} limit: reduce effective exposure"
        )

    if allocation.cash_pct < policy.min_cash:
        actions.append(
            f"cash {allocation.cash_pct:.1%} is below the {policy.min_cash:.0%} floor"
        )

    for holding in holdings:
        sleeve, _ = classify(holding.symbol)
        if sleeve != "opportunity":
            continue
        weight = holding.effective_exposure_usd / capital
        if weight > policy.max_single_opportunity:
            actions.append(
                f"{holding.symbol} is {weight:.1%} of the book against a "
                f"{policy.max_single_opportunity:.0%} single-name limit"
            )

    allocation.actions = actions
    return allocation
