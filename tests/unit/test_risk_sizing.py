"""Position sizing and the portfolio-level limits.

Sizing is where a correct signal becomes a wrong-sized bet. Each test pins one
binding constraint so that a future change which quietly removes a cap shows up
as a specific failure rather than as slightly larger positions.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from jarvis.core.enums import (
    DataType,
    RegimeLabel,
    TradingMode,
)
from jarvis.core.market import PriceBook, Quote
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.regime import RegimeState
from jarvis.risk.manager import RiskManager
from tests.conftest import make_provenance


@pytest.fixture
def manager(policy) -> RiskManager:
    return RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("100000")
    )


def test_risk_based_sizing_caps_loss_at_the_policy_limit(
    manager, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """The tightest constraint wins, and here it is concentration, not risk.

    Entry 100 with a stop at 97 is $3 of risk per share, so the 1%-of-$10,000
    risk budget alone would allow 33 shares. The 15% concentration cap allows
    only $1,500, or 15 shares, and the smaller of the two is what gets sized.
    Asserting the binding constraint rather than a single number is what makes
    this test fail loudly if either cap is ever removed.
    """
    decision = manager.evaluate_entry(
        entry_signal, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_approved
    qty = decision.approved_quantity
    assert qty is not None
    assert qty == Decimal("15")

    # Both caps hold simultaneously.
    implied_loss = qty * Decimal("3")
    assert implied_loss <= portfolio.total_value * Decimal("0.01")
    assert decision.approved_notional <= portfolio.total_value * Decimal("0.15")


def test_concentration_cap_binds_when_stop_is_tight(
    manager, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """A very tight stop implies a huge share count; concentration must cap it."""
    from jarvis.core.signals import ExitPlan

    tight = entry_signal.model_copy(
        update={
            "exit_plan": ExitPlan(
                stop_price=Decimal("99.99"),
                target_price=Decimal("110"),
                is_long=True,
            )
        }
    )
    decision = manager.evaluate_entry(
        tight, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_approved
    notional = decision.approved_notional
    # 15% of a $10,000 account.
    assert notional is not None and notional <= Decimal("1500")


def test_regime_multiplier_shrinks_size(
    manager, entry_signal, strategy, portfolio, fresh_quote, now
) -> None:
    risk_on = RegimeState(
        provenance=make_provenance(DataType.QUOTE, now),
        label=RegimeLabel.RISK_ON,
        as_of=now,
    )
    choppy = RegimeState(
        provenance=make_provenance(DataType.QUOTE, now),
        label=RegimeLabel.CHOPPY,
        as_of=now,
    )
    big = manager.evaluate_entry(
        entry_signal, strategy, portfolio, risk_on, fresh_quote, now=now
    )
    small = manager.evaluate_entry(
        entry_signal, strategy, portfolio, choppy, fresh_quote, now=now
    )
    assert big.approved_quantity > small.approved_quantity


def test_capital_limit_binds_sizing(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """A small operator mandate caps the position regardless of account size."""
    constrained = RiskManager(
        policy,
        trading_mode=TradingMode.LIVE,
        # Account already has $4,000 gross; mandate leaves $200 headroom.
        live_capital_limit=Decimal("4200"),
    )
    decision = constrained.evaluate_entry(
        entry_signal, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_approved
    assert decision.approved_notional <= Decimal("200")


def test_zero_capital_limit_rejects_everything(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    constrained = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=None
    )
    decision = constrained.evaluate_entry(
        entry_signal, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_rejected


def test_wide_spread_rejects_entry(
    manager, entry_signal, strategy, portfolio, regime, now
) -> None:
    """The measured after-hours spread on a real name would fail this gate."""
    wide = Quote(
        provenance=make_provenance(DataType.QUOTE, now, symbol="TEST"),
        symbol="TEST",
        bid=Decimal("20.43"),
        ask=Decimal("20.76"),
        last_trade_price=Decimal("20.60"),
        last_trade_time=now,
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, portfolio, regime, wide, now=now
    )
    assert decision.is_rejected
    assert any("spread" in r for r in decision.reasons)


def test_crossed_book_rejects_entry(
    manager, entry_signal, strategy, portfolio, regime, now
) -> None:
    crossed = Quote(
        provenance=make_provenance(DataType.QUOTE, now, symbol="TEST"),
        symbol="TEST",
        bid=Decimal("100.10"),
        ask=Decimal("100.00"),
        last_trade_price=Decimal("100.00"),
        last_trade_time=now,
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, portfolio, regime, crossed, now=now
    )
    assert decision.is_rejected


def test_edge_below_costs_rejects_entry(
    manager, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """A thin edge must lose to holding cash once round-trip costs are charged."""
    thin = entry_signal.model_copy(update={"expected_edge_bps": Decimal("10")})
    decision = manager.evaluate_entry(
        thin, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_rejected
    assert any("cash is preferable" in r for r in decision.reasons)


def test_poor_reward_risk_rejects_entry(
    manager, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    from jarvis.core.signals import ExitPlan

    poor = entry_signal.model_copy(
        update={
            "exit_plan": ExitPlan(
                stop_price=Decimal("97"),
                target_price=Decimal("101"),  # 1:0.33 reward/risk
                is_long=True,
            )
        }
    )
    decision = manager.evaluate_entry(
        poor, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_rejected
    assert any("reward/risk" in r for r in decision.reasons)


def test_leveraged_etf_budget_is_enforced(
    manager, entry_signal, strategy, portfolio, regime, now
) -> None:
    signal = entry_signal.model_copy(update={"symbol": "SOXL"})
    quote = Quote(
        provenance=make_provenance(DataType.QUOTE, now, symbol="SOXL"),
        symbol="SOXL",
        bid=Decimal("99.98"),
        ask=Decimal("100.02"),
        last_trade_price=Decimal("100.00"),
        last_trade_time=now,
    )
    # Portfolio already holds a large leveraged position.
    heavy = portfolio.model_copy(
        update={
            "positions": (
                Position(
                    provenance=make_provenance(DataType.POSITION, now, symbol="TQQQ"),
                    symbol="TQQQ",
                    quantity=Decimal("10"),
                    last_price=Decimal("100"),
                ),
            )
        }
    )
    decision = manager.evaluate_entry(
        signal, strategy, heavy, regime, quote, now=now
    )
    assert decision.is_rejected
    assert any("leveraged" in r for r in decision.reasons)


def test_pdt_limit_blocks_a_fourth_day_trade(
    manager, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """Under $25k, a margin account gets three day trades per five business days."""
    decision = manager.evaluate_entry(
        entry_signal,
        strategy,
        portfolio,
        regime,
        fresh_quote,
        day_trades_used=3,
        now=now,
    )
    assert decision.is_rejected
    assert any("day trader" in r for r in decision.reasons)


def test_pdt_limit_does_not_apply_above_the_threshold(
    manager, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    large = portfolio.model_copy(
        update={"total_value": Decimal("50000"), "cash": Decimal("40000")}
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, large, regime, fresh_quote, day_trades_used=5, now=now
    )
    assert decision.is_approved


def test_book_depth_caps_size(
    manager, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """We may not take more than is actually resting near the touch."""
    thin_book = PriceBook(
        provenance=make_provenance(DataType.PRICE_BOOK, now, symbol="TEST"),
        symbol="TEST",
        bids=((Decimal("99.98"), Decimal("5")),),
        asks=((Decimal("100.02"), Decimal("5")),),
    )
    decision = manager.evaluate_entry(
        entry_signal,
        strategy,
        portfolio,
        regime,
        fresh_quote,
        book=thin_book,
        now=now,
    )
    assert decision.is_approved
    assert decision.approved_quantity <= Decimal("5")


def test_illiquid_symbol_is_rejected(
    manager, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    decision = manager.evaluate_entry(
        entry_signal,
        strategy,
        portfolio,
        regime,
        fresh_quote,
        avg_dollar_volume=Decimal("100000"),
        now=now,
    )
    assert decision.is_rejected
    assert any("dollar volume" in r for r in decision.reasons)


def test_position_too_small_to_beat_costs_is_rejected(
    policy, entry_signal, strategy, regime, fresh_quote, now
) -> None:
    tiny_account = PortfolioState(
        provenance=make_provenance(DataType.PORTFOLIO, now),
        account_number="X",
        total_value=Decimal("300"),
        cash=Decimal("300"),
        buying_power=Decimal("300"),
        reconciled=True,
    )
    manager = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("300")
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, tiny_account, regime, fresh_quote, now=now
    )
    assert decision.is_rejected


def test_max_open_positions_is_enforced(
    manager, entry_signal, strategy, regime, fresh_quote, now
) -> None:
    positions = tuple(
        Position(
            provenance=make_provenance(DataType.POSITION, now, symbol=f"S{i}"),
            symbol=f"S{i}",
            quantity=Decimal("1"),
            last_price=Decimal("10"),
        )
        for i in range(8)
    )
    full = PortfolioState(
        provenance=make_provenance(DataType.PORTFOLIO, now),
        account_number="X",
        total_value=Decimal("10000"),
        cash=Decimal("9000"),
        buying_power=Decimal("9000"),
        reconciled=True,
        positions=positions,
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, full, regime, fresh_quote, now=now
    )
    assert decision.is_rejected
    assert any("max open positions" in r for r in decision.reasons)


def test_approved_decision_records_which_limits_were_consulted(
    manager, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """The audit trail must show what was checked, not just the verdict."""
    decision = manager.evaluate_entry(
        entry_signal, strategy, portfolio, regime, fresh_quote, now=now
    )
    for expected in ("freshness", "regime", "liquidity", "position_sizing", "pdt"):
        assert expected in decision.limits_consulted
