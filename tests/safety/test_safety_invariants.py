"""Safety invariants.

These are the tests that must never be weakened to make a feature work. Each one
corresponds to a way an autonomous trading system loses money that has nothing
to do with whether its strategies have edge: trading when it was told not to,
trading on stale data, trading twice, widening a stop, or letting a component
that should not have authority acquire it.

If one of these fails, JARVIS is not safe to run, regardless of what else passes.
"""

from __future__ import annotations

import datetime as dt
import inspect
from decimal import Decimal

import pytest
from pydantic import ValidationError as PydanticValidationError

from jarvis.config import Settings
from jarvis.core.enums import (
    CircuitBreakerReason,
    DataType,
    MarketSession,
    OrderSide,
    OrderType,
    RiskVerdict,
    SignalDirection,
    StrategyState,
    TradingMode,
)
from jarvis.core.orders import OrderIntent, OrderValidationError
from jarvis.core.pipeline import (
    PRE_SUBMISSION_STAGES,
    GateLedger,
    PipelineStage,
    PipelineViolation,
)
from jarvis.core.provenance import StaleDataError
from jarvis.core.signals import ExitPlan
from jarvis.core.strategy import StrategyTransitionError
from jarvis.risk.breakers import RiskState
from jarvis.risk.manager import RiskManager
from jarvis.risk.policy import RiskPolicy, RiskPolicyViolation
from tests.conftest import make_provenance

# --------------------------------------------------------------------------
# 1. Autonomy is off by default
# --------------------------------------------------------------------------


def test_autonomous_trading_disabled_by_default() -> None:
    """A freshly constructed Settings must never be in live mode."""
    settings = Settings(
        _env_file=None,
        autonomous_trading_enabled=False,
        live_capital_limit_usd=None,
        robinhood_account_number=None,
    )
    assert settings.autonomous_trading_enabled is False
    assert settings.trading_mode is TradingMode.SHADOW
    assert settings.is_live_trading is False


def test_env_example_ships_autonomy_disabled() -> None:
    """The template the operator copies must not pre-authorise trading."""
    from jarvis.config import REPO_ROOT

    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "AUTONOMOUS_TRADING_ENABLED=false" in text
    assert "LIVE_CAPITAL_LIMIT_USD=" in text
    # The limit must ship empty, never with a number already in it.
    for line in text.splitlines():
        if line.startswith("LIVE_CAPITAL_LIMIT_USD="):
            assert line.strip() == "LIVE_CAPITAL_LIMIT_USD="


@pytest.mark.parametrize(
    "enabled,limit,account",
    [
        (True, None, "000000002"),        # no capital limit
        (True, Decimal("0"), "000000002"),  # zero capital limit
        (True, Decimal("500"), None),       # no account nominated
        (False, Decimal("500"), "000000002"),  # master switch off
    ],
)
def test_live_mode_requires_all_three_authorizations(
    enabled: bool, limit: Decimal | None, account: str | None
) -> None:
    """Any single missing authorisation drops the system to shadow."""
    settings = Settings(
        _env_file=None,
        autonomous_trading_enabled=enabled,
        live_capital_limit_usd=limit,
        robinhood_account_number=account,
    )
    assert settings.trading_mode is TradingMode.SHADOW
    assert settings.autonomy_blockers()


def test_unset_capital_limit_means_zero_not_unlimited(portfolio) -> None:
    """An unset limit must deploy nothing, not everything."""
    assert portfolio.deployable_capital(None) == Decimal("0")
    # Broker buying power is a ceiling, never a permission.
    assert portfolio.buying_power == Decimal("6000")


def test_capital_limit_binds_below_broker_buying_power(portfolio) -> None:
    """Extra buying power in the account never widens JARVIS's mandate."""
    # Account already holds $4,000 gross exposure.
    deployable = portfolio.deployable_capital(Decimal("5000"))
    assert deployable == Decimal("1000")
    assert deployable < portfolio.buying_power


# --------------------------------------------------------------------------
# 2. The scheduler cannot bypass the Execution Engine
# --------------------------------------------------------------------------


def test_scheduler_layer_cannot_import_order_placement() -> None:
    """No module outside execution/ may reference broker order submission.

    This is the structural guarantee behind "the scheduler never calls order
    placement". It is checked as source text because an import is exactly what
    a careless refactor would add.
    """
    from jarvis.config import REPO_ROOT

    forbidden = ("place_equity_order", "submit_order")
    offenders: list[str] = []
    for path in (REPO_ROOT / "jarvis").rglob("*.py"):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if "/execution/" in rel or "/providers/" in rel:
            continue  # the execution engine and the broker adapter may.
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                offenders.append(f"{rel} references {token}")
    assert not offenders, (
        "only the execution engine may reference order placement: "
        + "; ".join(offenders)
    )


def test_pipeline_rejects_submission_with_missing_stages() -> None:
    """A ledger missing any pre-submission gate must refuse to submit."""
    ledger = GateLedger(proposal_id="p1")
    ledger.record(PipelineStage.STRATEGY_SIGNAL, True)
    ledger.record(PipelineStage.DATA_FRESHNESS, True)
    with pytest.raises(PipelineViolation) as exc:
        ledger.assert_ready_for_submission()
    assert "stages not passed" in str(exc.value)


def test_pipeline_allows_submission_only_when_every_gate_passed() -> None:
    ledger = GateLedger(proposal_id="p2")
    for stage in PRE_SUBMISSION_STAGES:
        ledger.record(stage, True)
    ledger.assert_ready_for_submission()  # must not raise


def test_pipeline_rejects_a_failed_gate_even_if_all_stages_ran() -> None:
    ledger = GateLedger(proposal_id="p3")
    for stage in PRE_SUBMISSION_STAGES:
        ledger.record(stage, stage is not PipelineStage.RISK_MANAGER)
    with pytest.raises(PipelineViolation) as exc:
        ledger.assert_ready_for_submission()
    assert "risk_manager" in str(exc.value)


def test_pipeline_stage_cannot_be_recorded_twice() -> None:
    """Overwriting a verdict would let a failure be laundered into a pass."""
    ledger = GateLedger(proposal_id="p4")
    ledger.record(PipelineStage.RISK_MANAGER, False, "rejected")
    with pytest.raises(PipelineViolation):
        ledger.record(PipelineStage.RISK_MANAGER, True, "actually fine")


def test_pipeline_enforces_stage_ordering() -> None:
    """Sizing before risk approval must be impossible."""
    ledger = GateLedger(proposal_id="p5")
    ledger.record(PipelineStage.PORTFOLIO_STATE, True)
    with pytest.raises(PipelineViolation) as exc:
        ledger.record(PipelineStage.POSITION_SIZING, True)
    assert "risk_manager" in str(exc.value)


# --------------------------------------------------------------------------
# 3. Stale data must never trade
# --------------------------------------------------------------------------


def test_stale_quote_raises_rather_than_returning_a_value(now: dt.datetime) -> None:
    prov = make_provenance(DataType.QUOTE, now - dt.timedelta(minutes=5), symbol="X")
    with pytest.raises(StaleDataError):
        prov.require_fresh(now)


def test_stale_quote_is_rejected_by_risk_manager(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    stale = fresh_quote.model_copy(
        update={
            "provenance": make_provenance(
                DataType.QUOTE, now - dt.timedelta(minutes=10), symbol="TEST"
            )
        }
    )
    manager = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("5000")
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, portfolio, regime, stale, now=now
    )
    assert decision.is_rejected
    assert any("old" in r for r in decision.reasons)


def test_unreconciled_portfolio_blocks_new_risk(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """If we cannot prove what we hold, we do not add to it."""
    unreconciled = portfolio.model_copy(update={"reconciled": False})
    manager = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("5000")
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, unreconciled, regime, fresh_quote, now=now
    )
    assert decision.is_rejected
    assert any("reconcil" in r for r in decision.reasons)


# --------------------------------------------------------------------------
# 4. Only approved strategies may trade live
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "state",
    [
        StrategyState.IDEA,
        StrategyState.RESEARCH,
        StrategyState.REJECTED,
        StrategyState.SHADOW,
        StrategyState.PAUSED,
        StrategyState.RETIRED,
    ],
)
def test_only_approved_live_strategies_may_trade(
    state, policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    manager = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("5000")
    )
    unapproved = strategy.model_copy(update={"state": state})
    decision = manager.evaluate_entry(
        entry_signal, unapproved, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_rejected
    assert any("APPROVED_LIVE" in r for r in decision.reasons)


def test_strategy_cannot_self_promote_to_live(strategy) -> None:
    """JARVIS may pause a strategy; only a human may approve one."""
    shadow = strategy.model_copy(update={"state": StrategyState.SHADOW})
    with pytest.raises(StrategyTransitionError) as exc:
        shadow.transition_to(StrategyState.APPROVED_LIVE, actor="system")
    assert "human operator" in str(exc.value)


def test_jarvis_may_pause_a_live_strategy_autonomously(strategy) -> None:
    """Risk reduction never needs permission."""
    paused = strategy.transition_to(StrategyState.PAUSED, actor="system")
    assert paused.state is StrategyState.PAUSED


def test_illegal_lifecycle_transitions_are_refused(strategy) -> None:
    idea = strategy.model_copy(update={"state": StrategyState.IDEA})
    with pytest.raises(StrategyTransitionError):
        idea.transition_to(StrategyState.APPROVED_LIVE, actor="human")


def test_material_change_changes_strategy_identity(strategy) -> None:
    """A retuned strategy may not inherit the approved version's record."""
    original = strategy.identity_hash()
    retuned = strategy.model_copy(update={"parameters": {"lookback": 20}})
    assert retuned.identity_hash() != original


# --------------------------------------------------------------------------
# 5. Risk limits cannot be raised from inside the system
# --------------------------------------------------------------------------


def test_risk_policy_refuses_to_be_loosened(policy: RiskPolicy) -> None:
    with pytest.raises(RiskPolicyViolation) as exc:
        policy.tighten("per_trade", max_risk_pct=Decimal("0.50"))
    assert "refusing to loosen" in str(exc.value)


def test_risk_policy_allows_tightening(policy: RiskPolicy) -> None:
    tighter = policy.tighten("per_trade", max_risk_pct=Decimal("0.005"))
    assert tighter.per_trade.max_risk_pct == Decimal("0.005")
    assert policy.per_trade.max_risk_pct == Decimal("0.010")  # original unchanged


def test_risk_policy_minimums_cannot_be_lowered(policy: RiskPolicy) -> None:
    """Lowering a minimum edge requirement is loosening, not tightening."""
    with pytest.raises(RiskPolicyViolation):
        policy.tighten("per_trade", min_expected_edge_bps=Decimal("0"))


def test_risk_policy_is_immutable(policy: RiskPolicy) -> None:
    with pytest.raises(PydanticValidationError):
        policy.per_trade.max_risk_pct = Decimal("0.99")  # type: ignore[misc]


def test_risk_manager_has_no_force_override() -> None:
    """There must be no PARAMETER that bypasses a rejection.

    Checked against signatures rather than by searching the source text. A
    substring search matches "enforced", "reinforce" and "forced" -- it fired on
    a comment reading "was never enforced" -- so it was rejecting prose while
    proving nothing about the interface. The invariant is about what a caller
    can pass, so that is what is inspected.
    """
    forbidden = {"force", "override", "bypass", "skip_checks", "skip_gates"}
    for name, member in inspect.getmembers(RiskManager, inspect.isfunction):
        if name.startswith("__"):
            continue
        parameters = set(inspect.signature(member).parameters)
        offending = parameters & forbidden
        assert not offending, (
            f"RiskManager.{name} exposes {offending} -- an escape hatch"
        )


def test_risk_manager_exposes_no_override_attribute() -> None:
    """Nor an attribute that could be set to the same effect."""
    for attribute in ("force", "override", "bypass", "allow_override"):
        assert not hasattr(RiskManager, attribute), (
            f"RiskManager exposes an {attribute!r} attribute"
        )


# --------------------------------------------------------------------------
# 6. Stops may never be widened
# --------------------------------------------------------------------------


def test_long_stop_cannot_be_widened() -> None:
    plan = ExitPlan(stop_price=Decimal("97"), is_long=True)
    with pytest.raises(ValueError) as exc:
        plan.tighten_to(Decimal("95"))
    assert "refusing to widen" in str(exc.value)


def test_long_stop_may_be_raised() -> None:
    plan = ExitPlan(stop_price=Decimal("97"), is_long=True)
    assert plan.tighten_to(Decimal("99")).stop_price == Decimal("99")


def test_entry_without_quantified_downside_is_rejected() -> None:
    """A trade whose loss is unquantified cannot be sized or compared to cash."""
    from jarvis.core.signals import TradeSignal

    with pytest.raises(ValueError) as exc:
        TradeSignal(
            strategy_id="s",
            strategy_version="1",
            symbol="X",
            direction=SignalDirection.LONG,
            expected_edge_bps=Decimal("100"),
        )
    assert "downside" in str(exc.value)


def test_entry_without_stop_is_rejected_by_risk_manager(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    no_stop = entry_signal.model_copy(update={"exit_plan": None})
    manager = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("5000")
    )
    decision = manager.evaluate_entry(
        no_stop, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_rejected
    assert any("stop" in r for r in decision.reasons)


# --------------------------------------------------------------------------
# 7. Duplicate orders and duplicate exposure
# --------------------------------------------------------------------------


def test_existing_position_blocks_a_second_entry(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    signal = entry_signal.model_copy(update={"symbol": "HELD"})
    quote = fresh_quote.model_copy(update={"symbol": "HELD"})
    manager = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("5000")
    )
    decision = manager.evaluate_entry(
        signal, strategy, portfolio, regime, quote, now=now
    )
    assert decision.is_rejected
    assert any("already holding" in r for r in decision.reasons)


def test_order_intent_carries_an_idempotency_key() -> None:
    """Retrying a timed-out submission must not create a second position."""
    intent = OrderIntent(
        symbol="X",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=Decimal("10"),
        limit_price=Decimal("100"),
    )
    assert intent.client_ref_id
    other = OrderIntent(
        symbol="X",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=Decimal("10"),
        limit_price=Decimal("100"),
    )
    assert intent.client_ref_id != other.client_ref_id


# --------------------------------------------------------------------------
# 8. Broker constraints are enforced before the broker sees the order
# --------------------------------------------------------------------------


def test_market_order_rejected_outside_regular_hours() -> None:
    with pytest.raises(OrderValidationError) as exc:
        OrderIntent(
            symbol="X",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("10"),
            session=MarketSession.AFTER_HOURS,
        )
    assert "not accepted in session" in str(exc.value)


def test_stop_order_rejected_outside_regular_hours() -> None:
    """Protective stops do not work overnight; the gap risk is real and unhedged."""
    with pytest.raises(OrderValidationError):
        OrderIntent(
            symbol="X",
            side=OrderSide.SELL,
            order_type=OrderType.STOP_MARKET,
            quantity=Decimal("10"),
            stop_price=Decimal("95"),
            session=MarketSession.OVERNIGHT,
        )


def test_fractional_quantity_requires_market_order() -> None:
    """A fractional position cannot carry a broker-side protective stop."""
    with pytest.raises(OrderValidationError) as exc:
        OrderIntent(
            symbol="X",
            side=OrderSide.SELL,
            order_type=OrderType.STOP_MARKET,
            quantity=Decimal("0.5"),
            stop_price=Decimal("95"),
        )
    assert "fractional" in str(exc.value)


def test_fractional_order_rejected_outside_regular_hours() -> None:
    with pytest.raises(OrderValidationError):
        OrderIntent(
            symbol="X",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal("0.25"),
            limit_price=Decimal("100"),
            session=MarketSession.PRE_MARKET,
        )


def test_notional_order_must_be_market_type() -> None:
    with pytest.raises(OrderValidationError):
        OrderIntent(
            symbol="X",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            dollar_amount=Decimal("100"),
            limit_price=Decimal("100"),
        )


def test_order_requires_exactly_one_of_quantity_or_notional() -> None:
    with pytest.raises(OrderValidationError):
        OrderIntent(symbol="X", side=OrderSide.BUY, order_type=OrderType.MARKET)
    with pytest.raises(OrderValidationError):
        OrderIntent(
            symbol="X",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("1"),
            dollar_amount=Decimal("100"),
        )


# --------------------------------------------------------------------------
# 9. Circuit breakers and kill switches
# --------------------------------------------------------------------------


def test_manual_halt_blocks_new_risk() -> None:
    state = RiskState()
    state.halt("operator stop")
    assert state.new_risk_blocked() is True


def test_halt_still_permits_exits() -> None:
    """A halt that trapped the portfolio would be worse than no halt."""
    state = RiskState()
    state.halt("operator stop")
    assert state.exits_allowed() is True


def test_breaker_blocks_entry_at_risk_manager(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    state = RiskState()
    state.trip(CircuitBreakerReason.DAILY_LOSS_LIMIT, "-3.2% today", now=now)
    manager = RiskManager(
        policy,
        state,
        trading_mode=TradingMode.LIVE,
        live_capital_limit=Decimal("5000"),
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_rejected
    assert any("blocked" in r for r in decision.reasons)


def test_only_operator_may_lift_a_halt() -> None:
    state = RiskState()
    state.halt("drawdown")
    with pytest.raises(PermissionError):
        state.resume(actor="system")
    with pytest.raises(PermissionError):
        state.resume(actor="strategy")
    state.resume(actor="operator")
    assert state.manual_halt is False


def test_only_operator_may_reset_a_breaker() -> None:
    state = RiskState()
    state.trip(CircuitBreakerReason.RECONCILIATION_FAILED, "mismatch")
    with pytest.raises(PermissionError):
        state.reset(CircuitBreakerReason.RECONCILIATION_FAILED, actor="system")


def test_integrity_breaker_does_not_self_expire(now: dt.datetime) -> None:
    """Only time-based breakers age out; integrity failures need a human."""
    state = RiskState()
    state.trip(CircuitBreakerReason.RECONCILIATION_FAILED, "mismatch", now=now)
    later = now + dt.timedelta(days=30)
    assert state.new_risk_blocked(later) is True


def test_daily_loss_breaker_expires_next_day(now: dt.datetime) -> None:
    state = RiskState()
    state.trip(CircuitBreakerReason.DAILY_LOSS_LIMIT, "-3%", now=now)
    assert state.new_risk_blocked(now) is True
    next_day = now + dt.timedelta(days=1)
    assert state.new_risk_blocked(next_day) is False


def test_corrupt_state_file_fails_safe(tmp_path) -> None:
    """An unreadable halt state must halt, not silently resume trading."""
    path = tmp_path / "risk_state.json"
    path.write_text("{ this is not json", encoding="utf-8")
    state = RiskState.load(path)
    assert state.new_risk_blocked() is True
    assert state.is_tripped(CircuitBreakerReason.STATE_INTEGRITY_UNCERTAIN)


def test_risk_state_survives_restart(tmp_path) -> None:
    path = tmp_path / "risk_state.json"
    state = RiskState()
    state.halt("operator stop")
    state.save(path)
    reloaded = RiskState.load(path)
    assert reloaded.manual_halt is True
    assert reloaded.new_risk_blocked() is True


# --------------------------------------------------------------------------
# 10. Secrets never leak
# --------------------------------------------------------------------------


def test_settings_repr_never_contains_a_token() -> None:
    secret = "tiingo_live_token_abcdef123456"
    settings = Settings(_env_file=None, tiingo_api_token=secret)
    for rendered in (repr(settings), str(settings), str(settings.safe_summary())):
        assert secret not in rendered


def test_redact_never_returns_the_secret() -> None:
    from jarvis.config import redact

    secret = "supersecrettoken"
    out = redact(secret)
    assert secret not in out
    assert out.startswith("<set:")


def test_provenance_redacted_output_has_no_credentials(now: dt.datetime) -> None:
    prov = make_provenance(DataType.QUOTE, now, symbol="X")
    rendered = str(prov.redacted())
    assert "token" not in rendered.lower()
    assert "api_key" not in rendered.lower()


def test_provider_errors_never_include_urls() -> None:
    """Several providers authenticate by query string; a URL in an error leaks it."""
    from jarvis.core.enums import Provider
    from jarvis.providers.errors import ProviderTransportError

    err = ProviderTransportError(Provider.FRED, "ConnectTimeout contacting provider")
    assert "api_key" not in str(err)
    assert "http" not in str(err).lower()


# --------------------------------------------------------------------------
# 11. Regime and exposure discipline
# --------------------------------------------------------------------------


def test_unknown_regime_blocks_new_risk(
    policy, entry_signal, strategy, portfolio, fresh_quote, now
) -> None:
    from jarvis.core.enums import RegimeLabel
    from jarvis.core.regime import RegimeState

    unknown = RegimeState(
        provenance=make_provenance(DataType.QUOTE, now),
        label=RegimeLabel.UNKNOWN,
        as_of=now,
    )
    manager = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("5000")
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, portfolio, unknown, fresh_quote, now=now
    )
    assert decision.is_rejected
    assert any("UNKNOWN" in r for r in decision.reasons)


def test_regime_multiplier_never_exceeds_one() -> None:
    """Regime may shrink risk. It may never lever it up."""
    from jarvis.core.enums import RegimeLabel
    from jarvis.core.regime import RegimeState

    for label in RegimeLabel:
        state = RegimeState(
            provenance=make_provenance(
                DataType.QUOTE, dt.datetime(2026, 9, 1, tzinfo=dt.UTC)
            ),
            label=label,
            as_of=dt.datetime(2026, 9, 1, tzinfo=dt.UTC),
        )
        assert state.exposure_multiplier <= Decimal("1")


def test_crisis_regime_permits_no_new_risk() -> None:
    from jarvis.core.enums import RegimeLabel
    from jarvis.core.regime import RegimeState

    state = RegimeState(
        provenance=make_provenance(
            DataType.QUOTE, dt.datetime(2026, 9, 1, tzinfo=dt.UTC)
        ),
        label=RegimeLabel.CRISIS,
        as_of=dt.datetime(2026, 9, 1, tzinfo=dt.UTC),
    )
    assert state.permits_new_risk is False


# --------------------------------------------------------------------------
# 12. Exits remain possible when entries are not
# --------------------------------------------------------------------------


def test_exit_permitted_even_when_portfolio_unreconciled(
    policy, portfolio, now
) -> None:
    from jarvis.core.signals import TradeSignal

    signal = TradeSignal(
        strategy_id="s",
        strategy_version="1",
        symbol="HELD",
        direction=SignalDirection.EXIT,
        signal_time=now,
    )
    manager = RiskManager(policy, trading_mode=TradingMode.LIVE)
    decision = manager.evaluate_exit(signal, portfolio, now=now)
    assert decision.verdict is RiskVerdict.APPROVED


def test_exit_uses_sellable_quantity_not_total(policy, portfolio, now) -> None:
    """Shares held by a resting stop are not sellable; sizing off `quantity` rejects."""
    from jarvis.core.portfolio import Position
    from jarvis.core.signals import TradeSignal

    encumbered = portfolio.model_copy(
        update={
            "positions": (
                Position(
                    provenance=make_provenance(DataType.POSITION, now, symbol="HELD"),
                    symbol="HELD",
                    quantity=Decimal("40"),
                    shares_available_for_sells=Decimal("10"),
                    shares_held_for_sells=Decimal("30"),
                ),
            )
        }
    )
    signal = TradeSignal(
        strategy_id="s",
        strategy_version="1",
        symbol="HELD",
        direction=SignalDirection.EXIT,
        signal_time=now,
    )
    manager = RiskManager(policy, trading_mode=TradingMode.LIVE)
    decision = manager.evaluate_exit(signal, encumbered, now=now)
    assert decision.approved_quantity == Decimal("10")
