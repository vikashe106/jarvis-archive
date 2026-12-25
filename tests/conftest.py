"""Shared test fixtures.

Every fixture here is offline. The test suite must never reach a broker or a
paid provider: `no_network` is autouse and fails any test that opens a socket,
so a future accidental live call surfaces as a test failure rather than a
charge or an order.
"""

from __future__ import annotations

import datetime as dt
import socket
from decimal import Decimal

import pytest

from jarvis.config import Settings
from jarvis.core.clock import ET, UTC
from jarvis.core.enums import (
    DataType,
    MarketSession,
    Provider,
    RegimeLabel,
    SignalDirection,
    StrategyState,
)
from jarvis.core.market import Quote
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.provenance import Provenance
from jarvis.core.regime import RegimeState
from jarvis.core.signals import ExitPlan, TradeSignal
from jarvis.core.strategy import StrategyDefinition
from jarvis.risk.policy import RiskPolicy


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings fixtures must not inherit desktop credentials or live permissions."""
    import os

    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in tuple(os.environ):
        if name.lower() in Settings.model_fields:
            monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard-block outbound sockets for the whole suite."""

    def _blocked(*args: object, **kwargs: object):
        raise AssertionError(
            "network access attempted in a test; tests must never contact a "
            "broker or a live provider"
        )

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture
def now() -> dt.datetime:
    """A fixed instant during regular trading hours (Tue 2026-09-01, 14:00 ET)."""
    return dt.datetime(2026, 9, 1, 14, 0, tzinfo=ET).astimezone(UTC)


def make_provenance(
    data_type: DataType,
    event_time: dt.datetime,
    *,
    provider: Provider = Provider.ROBINHOOD,
    symbol: str | None = None,
) -> Provenance:
    return Provenance(
        provider=provider,
        data_type=data_type,
        symbol=symbol,
        event_time=event_time,
        retrieval_time=event_time,
        market_session=MarketSession.REGULAR,
    )


@pytest.fixture
def policy() -> RiskPolicy:
    return RiskPolicy.load()


@pytest.fixture
def fresh_quote(now: dt.datetime) -> Quote:
    """A clean, tight, tradeable quote."""
    return Quote(
        provenance=make_provenance(DataType.QUOTE, now, symbol="TEST"),
        symbol="TEST",
        bid=Decimal("99.98"),
        ask=Decimal("100.02"),
        last_trade_price=Decimal("100.00"),
        last_trade_time=now,
        previous_close=Decimal("99.50"),
    )


@pytest.fixture
def portfolio(now: dt.datetime) -> PortfolioState:
    """A reconciled account with one existing position."""
    return PortfolioState(
        provenance=make_provenance(DataType.PORTFOLIO, now),
        account_number="000000002",
        total_value=Decimal("10000"),
        equity_value=Decimal("4000"),
        cash=Decimal("6000"),
        buying_power=Decimal("6000"),
        reconciled=True,
        positions=(
            Position(
                provenance=make_provenance(DataType.POSITION, now, symbol="HELD"),
                symbol="HELD",
                quantity=Decimal("40"),
                average_buy_price=Decimal("100"),
                last_price=Decimal("100"),
                shares_available_for_sells=Decimal("40"),
                sector="Technology",
            ),
        ),
    )


@pytest.fixture
def regime(now: dt.datetime) -> RegimeState:
    return RegimeState(
        provenance=make_provenance(DataType.QUOTE, now),
        label=RegimeLabel.RISK_ON,
        as_of=now,
        confidence=Decimal("0.8"),
    )


@pytest.fixture
def strategy() -> StrategyDefinition:
    return StrategyDefinition(
        strategy_id="test_strategy",
        version="1.0.0",
        name="Test Strategy",
        state=StrategyState.APPROVED_LIVE,
        capital_limit_usd=Decimal("5000"),
        max_positions=5,
    )


@pytest.fixture
def entry_signal(now: dt.datetime) -> TradeSignal:
    """A well-formed long entry with a stop and a target."""
    return TradeSignal(
        strategy_id="test_strategy",
        strategy_version="1.0.0",
        symbol="TEST",
        direction=SignalDirection.LONG,
        signal_time=now,
        expected_edge_bps=Decimal("150"),
        expected_downside_bps=Decimal("100"),
        confidence=Decimal("0.7"),
        reference_price=Decimal("100"),
        regime_at_signal=RegimeLabel.RISK_ON,
        exit_plan=ExitPlan(
            stop_price=Decimal("97"),
            target_price=Decimal("106"),
            is_long=True,
        ),
    )


@pytest.fixture
def offline_settings() -> Settings:
    """Settings with no credentials and autonomy off, as shipped."""
    return Settings(
        tiingo_api_token=None,
        fred_api_key=None,
        finnhub_api_key=None,
        marketaux_api_token=None,
        sec_user_agent=None,
        autonomous_trading_enabled=False,
        live_capital_limit_usd=None,
        robinhood_account_number=None,
    )
