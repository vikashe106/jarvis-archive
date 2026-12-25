"""Market regime state.

The regime classifier itself is Phase 6 work. This module defines what a regime
*is* so that strategies, sizing, and hedging can depend on it from the start.

Regime is deliberately a small interpretable label plus the observations behind
it. Storing the inputs alongside the label is what makes a later
"why did JARVIS think that was risk-off?" answerable, and what allows the
deterministic classifier to be compared honestly against an HMM or a clustering
model later.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from pydantic import ConfigDict, field_validator

from jarvis.core.clock import ensure_aware
from jarvis.core.enums import RegimeLabel
from jarvis.core.provenance import Provenanced


class RegimeObservations(Provenanced):
    """The cross-asset inputs a regime label is computed from."""

    model_config = ConfigDict(frozen=True)

    as_of: dt.datetime

    spy_return_1d: Decimal | None = None
    spy_return_5d: Decimal | None = None
    spy_return_20d: Decimal | None = None
    spy_above_200dma: bool | None = None
    qqq_return_20d: Decimal | None = None
    iwm_return_20d: Decimal | None = None

    vix: Decimal | None = None
    vix_percentile_1y: Decimal | None = None
    realized_vol_20d: Decimal | None = None

    breadth_pct_above_50dma: Decimal | None = None
    advance_decline_ratio: Decimal | None = None

    ten_year_yield: Decimal | None = None
    two_year_yield: Decimal | None = None
    yield_curve_2s10s: Decimal | None = None
    dollar_index: Decimal | None = None
    oil: Decimal | None = None
    gold: Decimal | None = None
    credit_spread: Decimal | None = None

    sector_leadership: tuple[str, ...] = ()
    sector_dispersion: Decimal | None = None
    cross_asset_correlation: Decimal | None = None

    @field_validator("as_of")
    @classmethod
    def _aware(cls, v: dt.datetime) -> dt.datetime:
        return ensure_aware(v)

    @property
    def completeness(self) -> float:
        """Fraction of numeric inputs actually present.

        A regime call made on a third of its inputs is a guess. Callers use this
        to downgrade confidence rather than pretending the label is solid.
        """
        fields = [
            self.spy_return_5d,
            self.spy_return_20d,
            self.vix,
            self.realized_vol_20d,
            self.breadth_pct_above_50dma,
            self.ten_year_yield,
            self.yield_curve_2s10s,
            self.credit_spread,
        ]
        return sum(1 for f in fields if f is not None) / len(fields)


class RegimeState(Provenanced):
    """A classified market regime with the evidence and confidence behind it."""

    model_config = ConfigDict(frozen=True)

    label: RegimeLabel
    as_of: dt.datetime
    confidence: Decimal = Decimal("0.5")
    observations: RegimeObservations | None = None
    classifier_version: str = "deterministic-v0"
    rationale: tuple[str, ...] = ()
    previous_label: RegimeLabel | None = None
    changed_at: dt.datetime | None = None

    @field_validator("as_of", "changed_at")
    @classmethod
    def _aware(cls, v: dt.datetime | None) -> dt.datetime | None:
        return None if v is None else ensure_aware(v)

    @property
    def is_risk_off(self) -> bool:
        return self.label in {RegimeLabel.RISK_OFF, RegimeLabel.CRISIS}

    @property
    def is_risk_on(self) -> bool:
        return self.label in {RegimeLabel.RISK_ON, RegimeLabel.STRONG_RISK_ON}

    @property
    def is_actionable(self) -> bool:
        """UNKNOWN blocks new risk rather than defaulting to permissive.

        A regime engine that cannot classify is a degraded sensor, and the
        correct response to a degraded sensor is caution, not business as usual.
        """
        return self.label is not RegimeLabel.UNKNOWN

    @property
    def exposure_multiplier(self) -> Decimal:
        """Scales position sizing with regime. Never above 1.0.

        Regime may only shrink risk relative to the strategy's own sizing. It is
        not a licence to lever up when conditions look good, because the regime
        label is itself an estimate and its errors cluster exactly when markets
        turn.
        """
        return {
            RegimeLabel.STRONG_RISK_ON: Decimal("1.0"),
            RegimeLabel.RISK_ON: Decimal("1.0"),
            RegimeLabel.NEUTRAL: Decimal("0.75"),
            RegimeLabel.CHOPPY: Decimal("0.5"),
            RegimeLabel.RISK_OFF: Decimal("0.25"),
            RegimeLabel.CRISIS: Decimal("0.0"),
            RegimeLabel.UNKNOWN: Decimal("0.0"),
        }[self.label]

    @property
    def permits_new_risk(self) -> bool:
        return self.exposure_multiplier > Decimal("0")


UNKNOWN_REGIME_RATIONALE = (
    "insufficient or stale inputs to classify regime; new risk blocked",
)
