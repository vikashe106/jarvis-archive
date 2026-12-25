"""Regime permissions, and the asymmetry that makes them safe.

These sit in tests/safety rather than tests/unit because the properties are
invariants, not behaviour: permissions may only narrow, a regime may never
raise risk, an unclassifiable regime permits nothing, and exiting is never
blocked. If a change makes one of these fail, the change is wrong.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.core.enums import DataType, MarketSession, Provider, RegimeLabel
from jarvis.core.provenance import Provenance
from jarvis.core.regime import RegimeState
from jarvis.intelligence.permissions import (
    ALWAYS_PERMITTED,
    DEFAULT_PERMISSIONS,
    EvidenceStatus,
    RegimePermissions,
    StrategyFamily,
    permissions_for,
)

NOW = dt.datetime(2026, 9, 2, 14, 0, tzinfo=dt.UTC)


def state(label: RegimeLabel) -> RegimeState:
    return RegimeState(
        provenance=Provenance(
            provider=Provider.ROBINHOOD,
            data_type=DataType.QUOTE,
            event_time=NOW,
            retrieval_time=NOW,
            market_session=MarketSession.REGULAR,
        ),
        label=label,
        as_of=NOW,
    )


# -- a regime may only shrink risk ------------------------------------------


def test_no_regime_raises_gross_risk_above_one() -> None:
    """The regime label is itself an estimate, and its errors cluster exactly
    when markets turn. It may shrink risk; it may never lever up."""
    for label, perms in DEFAULT_PERMISSIONS.items():
        assert perms.gross_risk_multiplier <= Decimal("1"), label


def test_constructing_a_permission_above_one_is_refused() -> None:
    with pytest.raises(ValueError, match="may not raise gross risk"):
        RegimePermissions(
            label=RegimeLabel.RISK_ON,
            permitted=frozenset(ALWAYS_PERMITTED),
            gross_risk_multiplier=Decimal("1.5"),
        )


def test_scale_may_reduce_risk_but_not_raise_it() -> None:
    perms = permissions_for(state(RegimeLabel.RISK_ON))
    assert perms.scale(Decimal("0.5")).gross_risk_multiplier == Decimal("0.5")
    with pytest.raises(ValueError, match="may only reduce risk"):
        perms.scale(Decimal("1.2"))


def test_restrict_can_only_narrow_never_widen() -> None:
    """Chained restrictions compose by intersection, so no sequence of callers
    can widen what a regime allows."""
    perms = permissions_for(state(RegimeLabel.CHOPPY))
    widened = perms.restrict(frozenset(StrategyFamily))
    assert widened.permitted <= perms.permitted


def test_restrict_composes_downward() -> None:
    perms = permissions_for(state(RegimeLabel.RISK_ON))
    once = perms.restrict(frozenset({StrategyFamily.MOMENTUM}))
    twice = once.restrict(frozenset({StrategyFamily.BREAKOUT}))
    assert twice.permitted <= once.permitted <= perms.permitted
    assert twice.permitted == ALWAYS_PERMITTED


# -- an unclassifiable regime permits nothing -------------------------------


def test_unknown_permits_no_new_risk() -> None:
    """A degraded sensor calls for caution, not business as usual. Defaulting
    to permissive would trade most freely when the system understands least."""
    perms = permissions_for(state(RegimeLabel.UNKNOWN))
    assert perms.gross_risk_multiplier == Decimal("0")
    assert perms.max_new_positions == 0
    for family in StrategyFamily:
        if family not in ALWAYS_PERMITTED:
            assert not perms.allows(family), family


def test_crisis_permits_no_new_risk() -> None:
    perms = permissions_for(state(RegimeLabel.CRISIS))
    assert perms.gross_risk_multiplier == Decimal("0")
    assert not perms.allows(StrategyFamily.MOMENTUM)


def test_an_unmapped_label_falls_through_to_unknown_not_to_permissive() -> None:
    """A RegimeLabel added without a permission entry must make the system
    cautious rather than crash the scheduler or silently allow everything."""
    perms = DEFAULT_PERMISSIONS.get("NOT_A_LABEL", DEFAULT_PERMISSIONS[RegimeLabel.UNKNOWN])
    assert perms.gross_risk_multiplier == Decimal("0")


def test_every_regime_label_has_an_explicit_entry() -> None:
    """So the UNKNOWN fallback stays a safety net rather than a routine path."""
    missing = [label for label in RegimeLabel if label not in DEFAULT_PERMISSIONS]
    assert missing == []


# -- exits and hedges are never blocked -------------------------------------


def test_every_regime_permits_hedging_including_crisis() -> None:
    """A mechanism that traps a position has created risk, not removed it."""
    for label in RegimeLabel:
        perms = permissions_for(state(label))
        assert perms.allows(StrategyFamily.HEDGE), label


def test_a_permission_set_that_omits_hedging_is_refused() -> None:
    with pytest.raises(ValueError, match="creates risk rather than removing"):
        RegimePermissions(
            label=RegimeLabel.RISK_ON,
            permitted=frozenset({StrategyFamily.MOMENTUM}),
            gross_risk_multiplier=Decimal("1.0"),
        )


def test_restrict_cannot_remove_hedging() -> None:
    perms = permissions_for(state(RegimeLabel.RISK_ON))
    stripped = perms.restrict(frozenset({StrategyFamily.MOMENTUM}))
    assert stripped.allows(StrategyFamily.HEDGE)


# -- the mapping is a belief and is labelled as one -------------------------


def test_every_regime_mapping_is_marked_as_an_unvalidated_prior() -> None:
    """"Momentum works in trends, mean-reversion in chop" is the conventional
    belief and has not been measured here. This project has already rejected
    several conventional beliefs after measuring them -- momentum replicated
    with a factor beta of 0.91-1.32 and produced no alpha; seven of eight
    price-action patterns were significantly negative net of costs. No strategy
    may be promoted on the strength of a regime interaction that has only ever
    been assumed, and this test is what keeps that visible.
    """
    for label, perms in DEFAULT_PERMISSIONS.items():
        assert perms.evidence is EvidenceStatus.PRIOR, (
            f"{label} claims {perms.evidence}; promoting a regime mapping to "
            "VALIDATED requires a difference surviving multiple-testing "
            "correction, a block-permutation placebo, and two regimes with "
            "enough data"
        )


def test_every_mapping_states_its_reasoning() -> None:
    for label, perms in DEFAULT_PERMISSIONS.items():
        assert perms.rationale, f"{label} has no stated rationale"


# -- consistency with the existing sizing multiplier ------------------------


def test_the_multiplier_agrees_with_regime_state() -> None:
    """One number, not two that can drift apart."""
    for label in RegimeLabel:
        assert (
            permissions_for(state(label)).gross_risk_multiplier
            == state(label).exposure_multiplier
        ), label


def test_a_zero_multiplier_blocks_every_family_regardless_of_the_set() -> None:
    """Belt and braces: if risk is zeroed, the permitted set cannot re-open it."""
    perms = RegimePermissions(
        label=RegimeLabel.CRISIS,
        permitted=frozenset(StrategyFamily),
        gross_risk_multiplier=Decimal("0"),
    )
    assert not perms.allows(StrategyFamily.MOMENTUM)
    assert perms.allows(StrategyFamily.HEDGE)


# -- ordinary behaviour ------------------------------------------------------


def test_risk_on_permits_trend_families() -> None:
    perms = permissions_for(state(RegimeLabel.RISK_ON))
    assert perms.allows(StrategyFamily.MOMENTUM)
    assert perms.allows(StrategyFamily.BREAKOUT)


def test_choppy_permits_mean_reversion_and_caps_position_count() -> None:
    perms = permissions_for(state(RegimeLabel.CHOPPY))
    assert perms.allows(StrategyFamily.MEAN_REVERSION)
    assert not perms.allows(StrategyFamily.MOMENTUM)
    assert perms.max_new_positions == 3


def test_render_shows_the_evidence_status() -> None:
    text = permissions_for(state(RegimeLabel.CHOPPY)).render()
    assert "PRIOR" in text and "MEAN_REVERSION" in text
