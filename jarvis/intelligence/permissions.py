"""What the regime allows: strategy-family permissions and a risk multiplier.

`RegimeState.exposure_multiplier` already answers "how much". This answers
"which kind" -- whether a momentum setup, a pullback, a breakout or a
mean-reversion trade may be proposed at all in the regime we are currently in.

Three properties are structural, and they are the reason this is a module rather
than a dictionary somewhere.

**Permissions only ever restrict.** A regime can forbid a strategy family. It
can never permit one that is not otherwise approved, never raise a risk limit,
and never lift the gross multiplier above 1.0. This mirrors the asymmetry the
decision-assurance layer already has: the things that reduce risk are allowed to
act unilaterally, and the things that increase it are not. `restrict()` composes
by intersection so that chaining can only ever narrow, and a test asserts the
result is always a subset of what went in.

**An unclassifiable regime permits nothing.** UNKNOWN is a degraded sensor, and
the correct response to a degraded sensor is caution rather than business as
usual. Defaulting to permissive here would mean the system trades most freely
exactly when it understands least.

**Exits and hedges are always permitted.** Every regime, including CRISIS and
UNKNOWN, allows reducing a position or putting on a long-only hedge. A safety
mechanism that traps a position has created risk rather than removed it, which
is the same reasoning that gives exits a shorter path through the execution
gates.

-- On the mapping itself --

The specific table below says momentum is permitted in trending regimes and
mean-reversion in choppy ones. That is a *prior*, not a finding. It is the
conventional belief, it is plausible, and this project has already measured
several conventional beliefs and rejected them: momentum replicated with a
factor beta of 0.91-1.32 and produced no alpha; seven of eight price-action
patterns were significantly negative net of costs; the size effect survived a
base-rate test and then dissolved under factor attribution.

So each entry carries an `EvidenceStatus`, and every entry here is `PRIOR`.
Promoting one to `VALIDATED` requires what the research rules already demand of
any regime claim: a difference that survives multiple-testing correction, a
block-permutation placebo that does not reproduce it, and two regimes with
enough data to compare. A monotonic ordering across regime buckets is what noise
looks like when you sort it.

Marking these as unvalidated is not a formality. It means no strategy may be
promoted to APPROVED_LIVE on the strength of a regime interaction that has only
ever been assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from jarvis.core.enums import RegimeLabel
from jarvis.core.regime import RegimeState

__all__ = [
    "ALWAYS_PERMITTED",
    "DEFAULT_PERMISSIONS",
    "EvidenceStatus",
    "RegimePermissions",
    "StrategyFamily",
    "permissions_for",
]


class StrategyFamily(StrEnum):
    """The kinds of swing setup the system can propose.

    Deliberately coarse. A finer taxonomy would multiply the number of
    regime-by-family cells to test, and the number of independent hypotheses is
    already the binding constraint on what can be established -- the
    family-wise alpha is 0.00625 after eight tests.
    """

    MOMENTUM = "MOMENTUM"
    PULLBACK = "PULLBACK"
    BREAKOUT = "BREAKOUT"
    MEAN_REVERSION = "MEAN_REVERSION"
    TREND_FOLLOW = "TREND_FOLLOW"
    EVENT_DRIVEN = "EVENT_DRIVEN"
    HEDGE = "HEDGE"


class EvidenceStatus(StrEnum):
    """Whether a permission reflects a measurement or a belief."""

    PRIOR = "PRIOR"
    VALIDATED = "VALIDATED"
    REJECTED = "REJECTED"


# Reducing exposure is never gated on the regime. A mechanism that prevents an
# exit has created risk rather than removed it.
ALWAYS_PERMITTED = frozenset({StrategyFamily.HEDGE})


@dataclass(frozen=True)
class RegimePermissions:
    """What may be proposed in a regime, and how much risk may be carried."""

    label: RegimeLabel
    permitted: frozenset[StrategyFamily]
    gross_risk_multiplier: Decimal
    max_new_positions: int | None = None
    evidence: EvidenceStatus = EvidenceStatus.PRIOR
    rationale: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.gross_risk_multiplier > Decimal("1"):
            raise ValueError(
                "regime may not raise gross risk above the strategy's own "
                f"sizing; got {self.gross_risk_multiplier}. The regime label is "
                "itself an estimate and its errors cluster exactly when markets "
                "turn, so it may shrink risk and never lever it up."
            )
        if self.gross_risk_multiplier < Decimal("0"):
            raise ValueError("gross risk multiplier may not be negative")
        if not self.permitted >= ALWAYS_PERMITTED:
            missing = sorted(f.value for f in ALWAYS_PERMITTED - self.permitted)
            raise ValueError(
                f"every regime must permit {missing}: a mechanism that blocks "
                "hedging or exiting creates risk rather than removing it"
            )

    def allows(self, family: StrategyFamily) -> bool:
        if family in ALWAYS_PERMITTED:
            return True
        if self.gross_risk_multiplier <= Decimal("0"):
            return False
        return family in self.permitted

    def restrict(self, families: frozenset[StrategyFamily]) -> RegimePermissions:
        """Narrow the permitted set. Composes by intersection, never by union.

        The direction is the whole point: chaining restrictions can only ever
        remove families, so no combination of callers can widen what a regime
        allows. Anything in `ALWAYS_PERMITTED` survives, because those are the
        risk-reducing actions.
        """
        return RegimePermissions(
            label=self.label,
            permitted=(self.permitted & families) | ALWAYS_PERMITTED,
            gross_risk_multiplier=self.gross_risk_multiplier,
            max_new_positions=self.max_new_positions,
            evidence=self.evidence,
            rationale=self.rationale,
        )

    def scale(self, multiplier: Decimal) -> RegimePermissions:
        """Shrink the gross risk multiplier. Refuses to grow it."""
        if multiplier > Decimal("1"):
            raise ValueError(
                f"scale() may only reduce risk; got {multiplier}. Raising a "
                "limit requires an operator editing config/risk_policy.yaml."
            )
        return RegimePermissions(
            label=self.label,
            permitted=self.permitted,
            gross_risk_multiplier=self.gross_risk_multiplier * multiplier,
            max_new_positions=self.max_new_positions,
            evidence=self.evidence,
            rationale=self.rationale,
        )

    def render(self) -> str:
        allowed = sorted(f.value for f in self.permitted)
        lines = [
            f"REGIME PERMISSIONS  {self.label.value}   [{self.evidence.value}]",
            f"  gross risk x{self.gross_risk_multiplier}",
            f"  max new positions: {self.max_new_positions or 'unlimited'}",
            f"  permitted: {', '.join(allowed) or 'nothing'}",
        ]
        lines += [f"  - {r}" for r in self.rationale]
        return "\n".join(lines)


def _perm(
    label: RegimeLabel,
    families: set[StrategyFamily],
    multiplier: str,
    max_new: int | None,
    *rationale: str,
) -> RegimePermissions:
    return RegimePermissions(
        label=label,
        permitted=frozenset(families) | ALWAYS_PERMITTED,
        gross_risk_multiplier=Decimal(multiplier),
        max_new_positions=max_new,
        evidence=EvidenceStatus.PRIOR,
        rationale=rationale,
    )


# Multipliers match RegimeState.exposure_multiplier so there is one number, not
# two that can drift apart. A test asserts they agree for every label.
DEFAULT_PERMISSIONS: dict[RegimeLabel, RegimePermissions] = {
    RegimeLabel.STRONG_RISK_ON: _perm(
        RegimeLabel.STRONG_RISK_ON,
        {
            StrategyFamily.MOMENTUM,
            StrategyFamily.PULLBACK,
            StrategyFamily.BREAKOUT,
            StrategyFamily.TREND_FOLLOW,
            StrategyFamily.EVENT_DRIVEN,
        },
        "1.0",
        None,
        "trend-continuation families permitted; PRIOR, not measured",
        "mean-reversion excluded: buying dips in a strong uptrend is a "
        "momentum trade wearing a mean-reversion label",
    ),
    RegimeLabel.RISK_ON: _perm(
        RegimeLabel.RISK_ON,
        {
            StrategyFamily.MOMENTUM,
            StrategyFamily.PULLBACK,
            StrategyFamily.BREAKOUT,
            StrategyFamily.TREND_FOLLOW,
            StrategyFamily.EVENT_DRIVEN,
        },
        "1.0",
        None,
        "same families as STRONG_RISK_ON; the distinction is sizing, not kind",
    ),
    RegimeLabel.NEUTRAL: _perm(
        RegimeLabel.NEUTRAL,
        {
            StrategyFamily.MOMENTUM,
            StrategyFamily.PULLBACK,
            StrategyFamily.MEAN_REVERSION,
            StrategyFamily.EVENT_DRIVEN,
        },
        "0.75",
        None,
        "breakouts excluded: without a trend behind them they are the setup "
        "most prone to false starts, and each false start pays the spread",
    ),
    RegimeLabel.CHOPPY: _perm(
        RegimeLabel.CHOPPY,
        {StrategyFamily.MEAN_REVERSION},
        "0.5",
        3,
        "trend families excluded; PRIOR, not measured",
        "position count capped: a choppy tape generates many weak signals and "
        "the cost of acting on all of them is certain while the edge is not",
    ),
    RegimeLabel.RISK_OFF: _perm(
        RegimeLabel.RISK_OFF,
        {StrategyFamily.MEAN_REVERSION},
        "0.25",
        2,
        "new long risk sharply limited",
        "short-term reversal is the one family with a plausible risk-off case, "
        "and it has its own hurdle: several round trips a month against a "
        "measured 21.6bps round-trip cost",
    ),
    RegimeLabel.CRISIS: _perm(
        RegimeLabel.CRISIS,
        set(),
        "0.0",
        0,
        "no new risk of any kind; exits and hedges remain open",
        "correlations converge to one in a crisis, so diversification stops "
        "being protection precisely when it is needed",
    ),
    RegimeLabel.UNKNOWN: _perm(
        RegimeLabel.UNKNOWN,
        set(),
        "0.0",
        0,
        "unclassifiable regime is a degraded sensor, not a neutral one",
        "defaulting to permissive would trade most freely when the system "
        "understands least",
    ),
}


def permissions_for(state: RegimeState) -> RegimePermissions:
    """Permissions for a classified regime.

    An unrecognised label falls through to UNKNOWN rather than raising or
    defaulting to permissive. A new `RegimeLabel` added without a permission
    entry should make the system cautious, not crash the scheduler and not
    silently permit everything -- and a test asserts every label defined today
    has an explicit entry, so the fallback stays a safety net rather than a
    routine path.
    """
    return DEFAULT_PERMISSIONS.get(
        state.label, DEFAULT_PERMISSIONS[RegimeLabel.UNKNOWN]
    )
