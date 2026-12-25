"""The literature-to-live pipeline and its evidence tiers.

The refusals are the point. A famous strategy arriving with an implicit
"everyone knows this works" is exactly how an unreplicated result reaches
capital, and section 47 exists to stop it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.research.literature import (
    EvidenceTier,
    ExecutionForm,
    LiteratureEntry,
    LiteratureRegistry,
    TierError,
)

REGISTRY_PATH = Path("strategy_literature_registry.yaml")


def entry(**overrides) -> LiteratureEntry:
    kwargs = {
        "strategy_family": "test_family",
        "canonical_name": "Test",
        "jarvis_replication_status": EvidenceTier.TIER_1_LITERATURE_SUPPORTED,
        "robinhood_executable": True,
    }
    kwargs.update(overrides)
    return LiteratureEntry(**kwargs)


# -- tiers advance one at a time --------------------------------------------


def test_a_published_result_starts_at_tier_one() -> None:
    """Fame is evidence about the authors' sample, not about ours."""
    assert not EvidenceTier.TIER_1_LITERATURE_SUPPORTED.is_our_evidence
    assert EvidenceTier.TIER_2_LOCALLY_REPLICATED.is_our_evidence


def test_a_family_cannot_skip_tiers() -> None:
    """Jumping from 'the literature says so' to 'trade it' skips replication,
    robustness and shadow evidence in one step."""
    famous = entry(jarvis_replication_status=EvidenceTier.TIER_1_LITERATURE_SUPPORTED)
    with pytest.raises(TierError, match="one at a time"):
        famous.advance_to(EvidenceTier.TIER_5_APPROVED_LIVE, actor="human")


def test_one_step_forward_is_allowed() -> None:
    replicated = entry(
        jarvis_replication_status=EvidenceTier.TIER_1_LITERATURE_SUPPORTED
    ).advance_to(EvidenceTier.TIER_2_LOCALLY_REPLICATED, actor="system")
    assert replicated.tier is EvidenceTier.TIER_2_LOCALLY_REPLICATED


def test_tiers_cannot_move_backwards_through_advance() -> None:
    shadowed = entry(jarvis_replication_status=EvidenceTier.TIER_4_SHADOW_VALIDATED)
    with pytest.raises(TierError, match="may only advance"):
        shadowed.advance_to(EvidenceTier.TIER_2_LOCALLY_REPLICATED, actor="system")


def test_only_a_human_may_promote_to_live() -> None:
    ready = entry(jarvis_replication_status=EvidenceTier.TIER_4_SHADOW_VALIDATED)
    with pytest.raises(TierError, match="only a human"):
        ready.advance_to(EvidenceTier.TIER_5_APPROVED_LIVE, actor="system")
    promoted = ready.advance_to(EvidenceTier.TIER_5_APPROVED_LIVE, actor="human")
    assert promoted.tier.may_trade_live


def test_only_the_top_tier_may_trade() -> None:
    for tier in EvidenceTier:
        if tier is not EvidenceTier.TIER_5_APPROVED_LIVE:
            assert not tier.may_trade_live


def test_a_research_only_family_can_never_be_promoted() -> None:
    """Pairs trading needs a short leg this broker does not offer."""
    pairs = entry(jarvis_replication_status=EvidenceTier.RESEARCH_ONLY)
    assert pairs.next_tier() is None
    with pytest.raises(TierError, match="RESEARCH_ONLY"):
        pairs.advance_to(EvidenceTier.TIER_1_LITERATURE_SUPPORTED, actor="human")


# -- long-short evidence does not vouch for long-only -----------------------


def test_a_long_short_result_does_not_support_a_long_only_portfolio() -> None:
    """Momentum's published premium leans heavily on the loser leg.

    Our account cannot short one, so quoting the long-short number as support
    is not a rounding error -- it is a different strategy.
    """
    assert not ExecutionForm.ACADEMIC_LONG_SHORT.supports(
        ExecutionForm.EXECUTABLE_LONG_ONLY
    )
    assert not ExecutionForm.EXECUTABLE_LONG_ONLY.supports(
        ExecutionForm.ACADEMIC_LONG_SHORT
    )


def test_evidence_supports_only_its_own_form() -> None:
    for form in ExecutionForm:
        assert form.supports(form)


# -- an unresearched entry is detectable ------------------------------------


def test_a_family_with_no_criticisms_is_flagged_as_unresearched() -> None:
    """Every family here has published objections against it. An empty list
    means the review was not done, not that the strategy is unassailable."""
    bare = entry()
    assert not bare.has_recorded_criticisms
    assert not bare.has_recorded_failure_modes


def test_a_researched_family_records_both() -> None:
    researched = entry(
        known_failure_modes=["crashes"],
        replication_criticisms=["costs eat it"],
    )
    assert researched.has_recorded_criticisms
    assert researched.has_recorded_failure_modes


# -- the real file ----------------------------------------------------------


@pytest.mark.skipif(not REGISTRY_PATH.exists(), reason="registry file absent")
def test_the_real_registry_loads() -> None:
    entries = LiteratureRegistry(REGISTRY_PATH).load()
    assert len(entries) >= 8
    assert {e.strategy_family for e in entries} >= {
        "cross_sectional_momentum",
        "time_series_momentum",
        "volatility_risk_premium",
    }


@pytest.mark.skipif(not REGISTRY_PATH.exists(), reason="registry file absent")
def test_nothing_in_the_real_registry_is_live_yet() -> None:
    """The whole point. Nothing has earned capital."""
    for item in LiteratureRegistry(REGISTRY_PATH).load():
        assert not item.tier.may_trade_live, item.strategy_family


@pytest.mark.skipif(not REGISTRY_PATH.exists(), reason="registry file absent")
def test_a_tier_two_claim_records_what_was_replicated() -> None:
    """TIER_2 is the first tier that claims OUR evidence, so it has to point at
    some. A tier advanced without a recorded replication is a claim with
    nothing behind it, which is the failure the ladder exists to prevent."""
    for item in LiteratureRegistry(REGISTRY_PATH).load():
        if item.tier.is_our_evidence:
            assert item.current_status.strip(), (
                f"{item.strategy_family} claims {item.tier} with no recorded "
                "status describing the replication"
            )
            assert "REPLICATED" in item.current_status.upper(), (
                f"{item.strategy_family} claims {item.tier} but its status "
                "does not record a replication"
            )


@pytest.mark.skipif(not REGISTRY_PATH.exists(), reason="registry file absent")
def test_nothing_has_reached_robust_oos() -> None:
    """TIER_3 means alpha survived costs, factors and multiple testing.
    Reproducing a known risk premium does not qualify."""
    for item in LiteratureRegistry(REGISTRY_PATH).load():
        assert item.tier.rank < EvidenceTier.TIER_3_ROBUST_OOS.rank, (
            f"{item.strategy_family} claims {item.tier}"
        )


@pytest.mark.skipif(not REGISTRY_PATH.exists(), reason="registry file absent")
def test_every_real_family_records_its_criticisms() -> None:
    """A literature review that lists only supporting evidence is not one."""
    assert LiteratureRegistry(REGISTRY_PATH).unresearched() == []


@pytest.mark.skipif(not REGISTRY_PATH.exists(), reason="registry file absent")
def test_pairs_trading_is_marked_research_only() -> None:
    """It needs a short leg. A long-only half is a directional bet wearing the
    label of a market-neutral one."""
    pairs = LiteratureRegistry(REGISTRY_PATH).get("pairs_trading")
    assert pairs is not None
    assert pairs.tier is EvidenceTier.RESEARCH_ONLY
    assert pairs.robinhood_executable is False


@pytest.mark.skipif(not REGISTRY_PATH.exists(), reason="registry file absent")
def test_the_registry_renders() -> None:
    text = LiteratureRegistry(REGISTRY_PATH).render()
    assert "TIER_1_LITERATURE_SUPPORTED" in text
    assert "cross_sectional_momentum" in text


def test_a_missing_file_loads_as_empty(tmp_path) -> None:
    assert LiteratureRegistry(tmp_path / "absent.yaml").load() == []


def test_an_unknown_tier_falls_back_rather_than_raising(tmp_path) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text(
        "strategies:\n"
        "  - strategy_family: odd\n"
        "    jarvis_replication_status: NOT_A_REAL_TIER\n",
        encoding="utf-8",
    )
    loaded = LiteratureRegistry(path).load()
    assert loaded[0].tier is EvidenceTier.TIER_0_IDEA


def test_a_row_without_a_family_is_skipped(tmp_path) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text("strategies:\n  - canonical_name: nameless\n", encoding="utf-8")
    assert LiteratureRegistry(path).load() == []
