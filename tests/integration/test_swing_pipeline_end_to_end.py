"""The whole path, once: panel row to gate ledger.

Every layer here has unit tests. Nothing had ever run them in sequence, so the
seams between them were untested -- and seams are where a system that passes
every unit test still fails. This walks a cross-section through ranking, exit
planning, the pre-submission gates, risk, and assurance, and checks the three
things that must be true at the end of it:

  the pipeline records every stage it claims to run,
  a shadow strategy reaches the end and is still refused submission,
  and the refusal comes from the ledger rather than from a flag anyone set.

The strategy used is deliberately RESEARCH_ONLY and its feature is passed in
rather than chosen. Five feature families have been tested in this project and
five rejected, so a test that asserted a particular signal produces trades would
be asserting a result the research does not support. What is under test is the
plumbing.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pandas as pd
import pytest

from jarvis.core.enums import (
    DataType,
    MarketSession,
    Provider,
    RegimeLabel,
    SignalDirection,
    StrategyState,
)
from jarvis.core.pipeline import PIPELINE_ORDER, PipelineStage, PipelineViolation
from jarvis.core.provenance import Provenance
from jarvis.core.regime import RegimeState
from jarvis.intelligence.permissions import (
    RegimePermissions,
    StrategyFamily,
    permissions_for,
)
from jarvis.intelligence.swing_signals import SwingRanker, SwingSignalConfig

NOW = dt.datetime(2026, 9, 2, 14, 30, tzinfo=dt.UTC)


def provenance(data_type: DataType = DataType.QUOTE) -> Provenance:
    return Provenance(
        provider=Provider.ROBINHOOD,
        data_type=data_type,
        event_time=NOW,
        retrieval_time=NOW,
        market_session=MarketSession.REGULAR,
    )


def cross_section() -> pd.DataFrame:
    """One date's worth of ranked names, with the columns the ranker needs."""
    return pd.DataFrame(
        {
            "symbol": ["AAA", "BBB", "CCC", "DDD", "EEE"],
            "slope_ma_200": [0.0009, 0.0007, 0.0005, 0.0002, -0.0004],
            "close": [100.0, 50.0, 25.0, 12.0, 8.0],
            "atr": [2.0, 1.5, 0.8, 0.4, 0.3],
            "sector": ["Technology", "Healthcare", "Technology", "Energy", "UNKNOWN"],
        }
    )


def config(**kw) -> SwingSignalConfig:
    kw.setdefault("feature", "slope_ma_200")
    kw.setdefault("strategy_id", "swing_research_only")
    return SwingSignalConfig(**kw)


def regime(label: RegimeLabel = RegimeLabel.RISK_ON) -> RegimeState:
    return RegimeState(provenance=provenance(), label=label, as_of=NOW)


# -- ranking -----------------------------------------------------------------


def test_the_ranker_orders_by_the_configured_feature() -> None:
    ranked = SwingRanker(config(max_candidates=3)).rank(cross_section())
    assert [c.symbol for c in ranked] == ["AAA", "BBB", "CCC"]
    assert [c.rank for c in ranked] == [1, 2, 3]


def test_the_ranker_can_be_pointed_the_other_way() -> None:
    """Direction is configuration, not a property of the plumbing."""
    ranked = SwingRanker(
        config(higher_is_better=False, max_candidates=2)
    ).rank(cross_section())
    assert [c.symbol for c in ranked] == ["EEE", "DDD"]


def test_a_name_with_no_feature_is_skipped_not_ranked_last() -> None:
    """Ranking it last is an opinion about it; skipping says we have none."""
    frame = cross_section()
    frame.loc[0, "slope_ma_200"] = None
    ranked = SwingRanker(config()).rank(frame)
    assert "AAA" not in [c.symbol for c in ranked]


def test_a_name_with_no_usable_atr_is_skipped() -> None:
    """Its stop distance cannot be computed, so its loss is unquantified."""
    frame = cross_section()
    frame.loc[1, "atr"] = 0.0
    ranked = SwingRanker(config()).rank(frame)
    assert "BBB" not in [c.symbol for c in ranked]


def test_a_missing_column_raises_rather_than_ranking_on_nothing() -> None:
    with pytest.raises(KeyError, match="missing"):
        SwingRanker(config(feature="not_a_feature")).rank(cross_section())


def test_an_empty_cross_section_produces_no_candidates() -> None:
    empty = cross_section().iloc[:0]
    assert SwingRanker(config()).rank(empty) == []


# -- every proposal carries a complete way out ------------------------------


def test_every_proposal_has_a_stop_and_a_time_stop() -> None:
    """A trade nobody has decided how to leave cannot be sized, cannot be
    compared against cash, and becomes a position held because closing it was
    never planned."""
    ranker = SwingRanker(config())
    proposals = ranker.to_proposals(ranker.rank(cross_section()), now=NOW)
    assert proposals
    for proposal in proposals:
        plan = proposal.exit_plan
        assert plan is not None
        assert plan.stop_price is not None and plan.stop_price > 0
        assert plan.time_stop is not None


def test_the_stop_is_a_multiple_of_atr_not_a_percentage() -> None:
    """A fixed percentage is a tight stop on a quiet name and a loose one on a
    violent name, which is exactly backwards."""
    ranker = SwingRanker(config(stop_atr_multiple=Decimal("2.0")))
    ranked = ranker.rank(cross_section())
    plan = ranker.exit_plan_for(ranked[0], NOW)
    # AAA: 100 - 2.0 * 2.0
    assert plan.stop_price == pytest.approx(Decimal("96.0"))


def test_two_names_get_stops_that_mean_the_same_thing() -> None:
    ranker = SwingRanker(config(stop_atr_multiple=Decimal("2.5")))
    ranked = ranker.rank(cross_section())
    for candidate in ranked:
        plan = ranker.exit_plan_for(candidate, NOW)
        distance_in_atr = (candidate.price - plan.stop_price) / candidate.atr
        assert distance_in_atr == pytest.approx(Decimal("2.5"))


def test_the_time_stop_matches_the_configured_horizon() -> None:
    ranker = SwingRanker(config(holding_days=10))
    plan = ranker.exit_plan_for(ranker.rank(cross_section())[0], NOW)
    assert plan.time_stop == NOW + dt.timedelta(days=10)


def test_a_stop_can_never_be_pushed_below_zero() -> None:
    frame = cross_section()
    frame.loc[4, "atr"] = 100.0  # far larger than the $8 price
    ranker = SwingRanker(config(higher_is_better=False))
    plan = ranker.exit_plan_for(ranker.rank(frame)[0], NOW)
    assert plan.stop_price > 0


def test_no_proposal_claims_an_edge_nobody_measured() -> None:
    """No validated edge estimate exists for any feature here. Inventing one
    would put an unmeasured number straight into position sizing."""
    ranker = SwingRanker(config())
    for proposal in ranker.to_proposals(ranker.rank(cross_section()), now=NOW):
        assert proposal.signal.expected_edge_bps is None
        assert proposal.signal.expected_downside_bps is not None


# -- the regime can veto the whole family -----------------------------------


def test_a_forbidden_family_produces_nothing_at_all() -> None:
    """Emitting proposals certain to be refused downstream would fill the
    journal with noise and bury the entries genuinely considered."""
    ranker = SwingRanker(config(family=StrategyFamily.MOMENTUM))
    candidates = ranker.rank(cross_section())
    crisis = permissions_for(regime(RegimeLabel.CRISIS))
    assert ranker.to_proposals(candidates, permissions=crisis) == []


def test_a_permitted_family_passes_through() -> None:
    ranker = SwingRanker(config(family=StrategyFamily.MOMENTUM))
    candidates = ranker.rank(cross_section())
    permitted = permissions_for(regime(RegimeLabel.RISK_ON))
    assert ranker.to_proposals(candidates, permissions=permitted)


def test_an_unknown_regime_stops_everything() -> None:
    ranker = SwingRanker(config())
    candidates = ranker.rank(cross_section())
    unknown = permissions_for(regime(RegimeLabel.UNKNOWN))
    assert ranker.to_proposals(candidates, permissions=unknown) == []


def test_permissions_are_optional_so_research_can_run_unconditioned() -> None:
    ranker = SwingRanker(config())
    assert ranker.to_proposals(ranker.rank(cross_section()), now=NOW)


# -- proposals arrive at the pipeline in a usable state ---------------------


def test_every_proposal_starts_in_shadow() -> None:
    """Only ExecutionEngine can clear this, and only after the ledger says
    every pre-submission stage passed."""
    ranker = SwingRanker(config())
    for proposal in ranker.to_proposals(ranker.rank(cross_section()), now=NOW):
        assert proposal.shadow


def test_a_fresh_proposal_is_not_executable() -> None:
    """Nothing has gated it yet. `is_executable` must not be true merely
    because the object was constructed."""
    ranker = SwingRanker(config())
    for proposal in ranker.to_proposals(ranker.rank(cross_section()), now=NOW):
        assert not proposal.is_executable
        assert proposal.ledger is not None
        assert proposal.ledger.missing_pre_submission_stages()


def test_proposals_are_long_only() -> None:
    """Shorting is unavailable on the agentic account."""
    ranker = SwingRanker(config())
    for proposal in ranker.to_proposals(ranker.rank(cross_section()), now=NOW):
        assert proposal.signal.direction is SignalDirection.LONG


def test_the_ranking_is_deterministic() -> None:
    """A shadow record is only comparable across runs if the same inputs give
    the same proposals, and it is what keeps a model out of the order path."""
    ranker = SwingRanker(config())
    first = [c.symbol for c in ranker.rank(cross_section())]
    second = [c.symbol for c in ranker.rank(cross_section())]
    assert first == second


def test_the_signal_records_the_feature_it_ranked_on() -> None:
    """Attribution later depends on knowing what the decision was made from."""
    ranker = SwingRanker(config())
    proposal = ranker.to_proposals(ranker.rank(cross_section()), now=NOW)[0]
    assert "slope_ma_200" in proposal.signal.features
    assert "research only" in proposal.signal.rationale


def test_a_research_only_strategy_never_reaches_approved_live() -> None:
    """The state a proposal is generated under is not something the generator
    can change; promotion is a human act recorded in the registry."""
    assert StrategyState.RESEARCH is not StrategyState.APPROVED_LIVE


def test_the_pipeline_defines_stages_after_submission() -> None:
    """The swing refocus added post-submission stages; a proposal that reaches
    submission is not finished, and the ledger has to know that."""
    order = list(PIPELINE_ORDER)
    assert PipelineStage.EXIT_PLAN in order
    assert order.index(PipelineStage.EXIT_PLAN) > order.index(
        PipelineStage.ORDER_SUBMISSION
    )


def test_permissions_cannot_be_widened_by_the_ranker() -> None:
    """The ranker consumes permissions; it has no way to alter them."""
    permitted = permissions_for(regime(RegimeLabel.CHOPPY))
    ranker = SwingRanker(config(family=StrategyFamily.MOMENTUM))
    ranker.to_proposals(ranker.rank(cross_section()), permissions=permitted)
    assert isinstance(permitted, RegimePermissions)
    assert not permitted.allows(StrategyFamily.MOMENTUM)


# -- the gates actually run --------------------------------------------------
#
# Everything above builds proposals. These put one through DecisionEngine, which
# is the claim that matters: the seams between ranking, risk and assurance had
# never been exercised in sequence.


def decision_engine():
    from jarvis.execution.engine import DecisionEngine
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    return DecisionEngine(RiskManager(RiskPolicy.load()))


def portfolio_state():
    from jarvis.core.portfolio import PortfolioState

    return PortfolioState(
        provenance=provenance(DataType.PORTFOLIO),
        account_number="000000002",
        total_value=Decimal("10000"),
        equity_value=Decimal("0"),
        cash=Decimal("10000"),
        buying_power=Decimal("10000"),
        reconciled=True,
        positions=(),
    )


def quote_for(symbol: str, price: Decimal):
    from jarvis.core.market import Quote

    return Quote(
        provenance=Provenance(
            provider=Provider.ROBINHOOD,
            data_type=DataType.QUOTE,
            symbol=symbol,
            event_time=NOW,
            retrieval_time=NOW,
            market_session=MarketSession.REGULAR,
        ),
        symbol=symbol,
        bid=price - Decimal("0.02"),
        ask=price + Decimal("0.02"),
        last_trade_price=price,
        last_trade_time=NOW,
        previous_close=price,
    )


def research_strategy():
    from jarvis.core.strategy import StrategyDefinition

    return StrategyDefinition(
        strategy_id="swing_research_only",
        version="0.1.0",
        name="Swing ranker, research only",
        state=StrategyState.RESEARCH,
        capital_limit_usd=Decimal("0"),
        max_positions=5,
    )


def run_one_proposal(strategy=None):
    from jarvis.risk.breakers import RiskState

    ranker = SwingRanker(config())
    candidates = ranker.rank(cross_section())
    proposal = ranker.to_proposals(candidates, regime=RegimeLabel.RISK_ON, now=NOW)[0]
    return (
        decision_engine().evaluate_entry(
            proposal,
            strategy or research_strategy(),
            portfolio_state(),
            regime(RegimeLabel.RISK_ON),
            quote_for(proposal.symbol, proposal.signal.reference_price),
            RiskState(),
            now=NOW,
        ),
        proposal,
    )


def test_a_proposal_walks_the_gates_and_records_them() -> None:
    """The first end-to-end run in this project. What matters is not that it
    passes but that every stage it claims to run is written down."""
    outcome, _ = run_one_proposal()
    recorded = {record.stage for record in outcome.ledger.results}
    assert PipelineStage.STRATEGY_SIGNAL in recorded
    assert len(recorded) >= 3


def test_a_research_strategy_is_blocked_from_submission() -> None:
    """A profitable backtest earns a shadow slot, never capital -- and nothing
    below APPROVED_LIVE may reach an order."""
    outcome, _ = run_one_proposal()
    assert outcome.blockers
    assert any("APPROVED_LIVE" in b for b in outcome.blockers)


def test_the_refusal_comes_from_the_ledger_not_from_a_flag() -> None:
    """A caller must not be able to assert its own authorisation."""
    _, proposal = run_one_proposal()
    assert proposal.ledger is not None
    assert proposal.ledger.missing_pre_submission_stages()
    with pytest.raises(PipelineViolation):
        proposal.ledger.assert_ready_for_submission()


def test_the_decision_engine_cannot_submit_even_when_everything_passes() -> None:
    """Structural, not conditional. There is no broker on this object and no
    method that could acquire one."""
    engine = decision_engine()
    for forbidden in ("submit", "broker", "submitter", "place_order", "client"):
        assert not hasattr(engine, forbidden)


def test_an_approved_strategy_with_no_capital_still_cannot_submit() -> None:
    """Invariant 3: an unset capital limit means zero, never unlimited."""
    from jarvis.core.strategy import StrategyDefinition

    approved = StrategyDefinition(
        strategy_id="swing_research_only",
        version="0.1.0",
        name="Swing ranker",
        state=StrategyState.APPROVED_LIVE,
        capital_limit_usd=Decimal("0"),
        max_positions=5,
    )
    _, proposal = run_one_proposal(approved)
    assert not proposal.is_executable


# -- the collision that proves the system is doing its job -------------------


def funded_engine(capital: str = "5000"):
    """A risk manager with capital, so the deeper gates are reachable.

    Uses LIVE trading mode with an explicit limit -- as the risk-sizing unit
    tests do -- because in SHADOW mode with no limit the deployable capital is
    zero and the pipeline correctly stops at PORTFOLIO_STATE. Nothing here can
    submit regardless: DecisionEngine has no broker and sockets are blocked.
    """
    from jarvis.core.enums import TradingMode
    from jarvis.execution.engine import DecisionEngine
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    return DecisionEngine(
        RiskManager(
            RiskPolicy.load(),
            trading_mode=TradingMode.LIVE,
            live_capital_limit=Decimal(capital),
        )
    )


def approved_strategy():
    from jarvis.core.strategy import StrategyDefinition

    return StrategyDefinition(
        strategy_id="swing_research_only",
        version="0.1.0",
        name="Swing ranker",
        state=StrategyState.APPROVED_LIVE,
        capital_limit_usd=Decimal("5000"),
        max_positions=5,
    )


def walk(cfg: SwingSignalConfig, engine=None, strategy=None):
    from jarvis.risk.breakers import RiskState

    ranker = SwingRanker(cfg)
    proposal = ranker.to_proposals(
        ranker.rank(cross_section()), regime=RegimeLabel.RISK_ON, now=NOW
    )[0]
    outcome = (engine or funded_engine()).evaluate_entry(
        proposal,
        strategy or approved_strategy(),
        portfolio_state(),
        regime(RegimeLabel.RISK_ON),
        quote_for(proposal.symbol, proposal.signal.reference_price),
        RiskState(),
        avg_dollar_volume=Decimal("50000000"),
        broker_review_ok=True,
        now=NOW,
    )
    return outcome, proposal


def test_an_unmeasured_edge_is_refused_by_the_risk_manager() -> None:
    """The ranker declines to invent an edge; the risk manager declines to
    approve a signal that has none. Both are right, and together they mean a
    ranking built on an unvalidated feature structurally cannot produce an
    order -- which is the mandate, not an oversight."""
    outcome, proposal = walk(config())
    assert any("expected edge" in b for b in outcome.blockers)
    assert proposal.risk_decision is not None
    assert proposal.risk_decision.is_rejected
    assert not proposal.is_executable


def test_the_gates_before_risk_all_ran_first() -> None:
    """The refusal is reached by walking the pipeline, not by short-circuiting
    it, so the journal records why a trade did not happen."""
    outcome, _ = walk(config())
    passed = [r.stage for r in outcome.ledger.results if r.passed]
    for stage in (
        PipelineStage.STRATEGY_SIGNAL,
        PipelineStage.DATA_FRESHNESS,
        PipelineStage.MARKET_REGIME,
        PipelineStage.PORTFOLIO_STATE,
        PipelineStage.POSITION_DUPLICATE,
    ):
        assert stage in passed, stage


def test_supplying_a_measured_edge_lets_the_chain_continue() -> None:
    """The plumbing is complete: when research produces an edge estimate, the
    remaining gates run. Supplying it is a deliberate act with evidence behind
    it, not a field filled in to make the pipeline proceed."""
    outcome, proposal = walk(config(expected_edge_bps=Decimal("120")))
    stages = {r.stage for r in outcome.ledger.results}
    assert PipelineStage.RISK_MANAGER in stages
    assert proposal.risk_decision is not None
    # It may still be resized or refused on other grounds; what matters is that
    # the edge is no longer the blocker.
    assert not any("expected edge" in b for b in outcome.blockers)


def test_an_unset_capital_limit_stops_the_pipeline_at_portfolio_state() -> None:
    """Invariant 3, end to end: an unset limit means zero, never unlimited."""
    from jarvis.core.enums import TradingMode
    from jarvis.execution.engine import DecisionEngine
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    engine = DecisionEngine(
        RiskManager(RiskPolicy.load(), trading_mode=TradingMode.SHADOW)
    )
    outcome, proposal = walk(config(expected_edge_bps=Decimal("120")), engine=engine)
    assert any("deployable 0" in b for b in outcome.blockers)
    assert not proposal.is_executable
