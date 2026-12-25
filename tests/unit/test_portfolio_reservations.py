"""Committed-portfolio view: resting and just-sent opening orders count
against every entry limit (the 2026-09-24 ninth-position incident)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from jarvis.config import TradingMode
from jarvis.core.enums import DataType
from jarvis.core.portfolio import PortfolioState, Position, with_reservations
from jarvis.risk.manager import RiskManager
from tests.conftest import make_provenance


@pytest.fixture
def manager(policy) -> RiskManager:
    return RiskManager(policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("100000"))


def _book(now, n: int) -> PortfolioState:
    return PortfolioState(
        provenance=make_provenance(DataType.PORTFOLIO, now),
        account_number="X", total_value=Decimal("10000"), cash=Decimal("9000"),
        buying_power=Decimal("9000"), reconciled=True,
        positions=tuple(
            Position(provenance=make_provenance(DataType.POSITION, now, symbol=f"S{i}"),
                     symbol=f"S{i}", quantity=Decimal("1"), last_price=Decimal("10"))
            for i in range(n)
        ),
    )


def test_incident_replay_seven_held_plus_one_unfilled_is_full(
    manager, entry_signal, strategy, regime, fresh_quote, now
) -> None:
    # 7 held, 1 buy sent this pass and not yet filled: an 8th-position... then a
    # 9th must be refused, exactly the WB case.
    committed = with_reservations(_book(now, 7), [("GSL", Decimal("5"), Decimal("20"))])
    assert len(committed.positions) == 8
    decision = manager.evaluate_entry(entry_signal, strategy, committed, regime, fresh_quote, now=now)
    assert decision.is_rejected
    assert any("max open positions" in r for r in decision.reasons)


def test_reservation_takes_cash_and_tops_up_a_held_name(now) -> None:
    book = _book(now, 2)
    committed = with_reservations(book, [("S0", Decimal("3"), Decimal("10")),
                                         ("NEW", Decimal("2"), Decimal("50"))])
    assert committed.cash == Decimal("9000") - Decimal("30") - Decimal("100")
    assert committed.position("S0").quantity == Decimal("4")
    assert committed.position("NEW").quantity == Decimal("2")
    assert len(committed.positions) == 3


def test_no_reservations_returns_the_same_book(now) -> None:
    book = _book(now, 3)
    assert with_reservations(book, []) is book
    assert with_reservations(book, [("Z", Decimal("0"), Decimal("5"))]) is book
