"""Broker adapter and reconciliation.

The fixtures are real payload shapes captured from the live account on
2026-09-01, not invented ones. Parsing bugs in this layer are the expensive
kind: a misread `shares_available_for_sells` produces a rejected exit, and a
stop order misclassified as a market order makes JARVIS believe it has
protection it does not have.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.core.enums import OrderSide, OrderState, OrderType
from jarvis.execution.reconciliation import Reconciler
from jarvis.providers.broker.adapter import BrokerAdapterError, RobinhoodBroker
from jarvis.risk.breakers import RiskState

ACCOUNT = "000000002"

ACCOUNTS_PAYLOAD = {
    "data": {
        "accounts": [
            {"account_number": "000000001", "type": "margin", "agentic_allowed": False},
            {"account_number": "000000003", "type": "cash", "agentic_allowed": False},
            {
                "account_number": ACCOUNT,
                "type": "limited_margin",
                "nickname": "Agentic",
                "agentic_allowed": True,
            },
        ]
    }
}

PORTFOLIO_PAYLOAD = {
    "data": {
        "total_value": "1000.12345678901234567",
        "equity_value": "640.12345678",
        "options_value": "0",
        "crypto_value": "10.00000000901234567",
        "cash": "350.00",
        "pending_deposits": "0",
        "currency": "USD",
        "buying_power": {
            "buying_power": "350.0000",
            "unleveraged_buying_power": "350.0000",
        },
    }
}

POSITIONS_PAYLOAD = {
    "data": {
        "positions": [
            {
                "symbol": "VOO",
                "quantity": "0.523456",
                "intraday_quantity": "0.212345",
                "average_buy_price": "500.000000",
                "shares_available_for_sells": "0.523456",
                "shares_held_for_sells": "0.000000",
                "type": "long",
            },
            {
                "symbol": "S",
                "quantity": "8.000000",
                "intraday_quantity": "5.000000",
                "average_buy_price": "25.000000",
                "shares_available_for_sells": "0.000000",
                "shares_held_for_sells": "8.000000",
                "type": "long",
            },
            # A closed position the broker still lists.
            {"symbol": "GONE", "quantity": "0.000000", "type": "long"},
        ]
    }
}

ORDERS_PAYLOAD = {
    "data": {
        "orders": [
            {
                "id": "00000000-0000-4000-8000-000000000001",
                "symbol": "S",
                "side": "sell",
                "type": "market",
                "state": "confirmed",
                "quantity": "8.000000",
                "cumulative_quantity": "0.000000",
                "price": None,
                "stop_price": "18.600000",
                "trigger": "stop",
                "time_in_force": "gtc",
                "placed_agent": "agentic",
                "created_at": "2026-09-01T15:00:00.000000Z",
                "executions": [],
            },
            {
                "id": "external-order-1",
                "symbol": "XLE",
                "side": "sell",
                "type": "limit",
                "state": "confirmed",
                "quantity": "1.000000",
                "cumulative_quantity": "0.000000",
                "price": "95.00",
                "time_in_force": "gfd",
                "placed_agent": "user",
                "created_at": "2026-09-01T15:00:00Z",
                "executions": [],
            },
            {
                "id": "already-filled",
                "symbol": "AAPL",
                "side": "buy",
                "type": "market",
                "state": "filled",
                "quantity": "1.0",
                "cumulative_quantity": "1.0",
                "placed_agent": "agentic",
                "executions": [],
            },
        ]
    }
}

QUOTES_PAYLOAD = {
    "data": {
        "results": [
            {
                "quote": {
                    "symbol": "S",
                    "last_trade_price": "20.615000",
                    "venue_last_trade_time": "2026-09-01T19:59:59.046549539Z",
                    "last_non_reg_trade_price": "20.650000",
                    "venue_last_non_reg_trade_time": "2026-09-01T23:58:57.281149532Z",
                    "previous_close": "20.630000",
                    "adjusted_previous_close": "20.630000",
                    "bid_price": "20.430000",
                    "ask_price": "20.760000",
                    "has_traded": True,
                    "state": "active",
                },
                "close": {"symbol": "S", "price": "20.63"},
            }
        ]
    }
}

TRADABILITY_PAYLOAD = {
    "data": {
        "results": [
            {
                "symbol": "SPY",
                "state": "active",
                "tradeable": True,
                "fractional_tradability": "tradable",
                "extended_hours_fractional_tradability": True,
                "all_day_tradability": "tradable",
                "short_selling_tradability": "tradable",
                "account_type_tradabilities": [
                    {"account_type": "individual", "account_type_tradability": "tradable"}
                ],
            },
            {
                "symbol": "BRK.B",
                "state": "active",
                "tradeable": True,
                "fractional_tradability": "tradable",
                "extended_hours_fractional_tradability": False,
                "all_day_tradability": "untradable",
                "short_selling_tradability": "tradable",
                "account_type_tradabilities": [],
            },
        ]
    }
}


class FakeClient:
    """Stands in for the MCP client. Records calls; never touches a network."""

    def __init__(self, **overrides: object) -> None:
        self.payloads = {
            "get_accounts": ACCOUNTS_PAYLOAD,
            "get_portfolio": PORTFOLIO_PAYLOAD,
            "get_equity_positions": POSITIONS_PAYLOAD,
            "get_equity_orders": ORDERS_PAYLOAD,
            "get_equity_quotes": QUOTES_PAYLOAD,
            "get_equity_tradability": TRADABILITY_PAYLOAD,
        }
        self.payloads.update(overrides)
        self.calls: list[str] = []

    def _get(self, name: str):
        self.calls.append(name)
        value = self.payloads[name]
        if isinstance(value, Exception):
            raise value
        return value

    def get_accounts(self):
        return self._get("get_accounts")

    def get_portfolio(self, account_number):
        return self._get("get_portfolio")

    def get_equity_positions(self, account_number):
        return self._get("get_equity_positions")

    def get_equity_orders(self, account_number, **filters):
        return self._get("get_equity_orders")

    def get_equity_quotes(self, symbols):
        return self._get("get_equity_quotes")

    def get_equity_tradability(self, account_number, symbols):
        return self._get("get_equity_tradability")


@pytest.fixture
def broker() -> RobinhoodBroker:
    return RobinhoodBroker(FakeClient(), ACCOUNT)


# -- account gating ---------------------------------------------------------


def test_agentic_account_is_accepted(broker) -> None:
    broker.verify_account_is_agentic()  # must not raise


def test_non_agentic_account_is_refused() -> None:
    """A typo in .env must fail loudly here, not later as rejected orders."""
    b = RobinhoodBroker(FakeClient(), "000000001")
    with pytest.raises(BrokerAdapterError, match="not agentic-enabled"):
        b.verify_account_is_agentic()


def test_unknown_account_is_refused() -> None:
    b = RobinhoodBroker(FakeClient(), "999999999")
    with pytest.raises(BrokerAdapterError, match="not found"):
        b.verify_account_is_agentic()


def test_adapter_requires_an_account_number() -> None:
    with pytest.raises(BrokerAdapterError, match="no account nominated"):
        RobinhoodBroker(FakeClient(), "")


# -- portfolio parsing ------------------------------------------------------


def test_money_is_parsed_as_decimal_not_float(broker) -> None:
    """Full precision survives; float would round it away."""
    portfolio = broker.get_portfolio(with_positions=False)
    assert portfolio.total_value == Decimal("1000.12345678901234567")
    assert isinstance(portfolio.cash, Decimal)


def test_buying_power_comes_from_the_nested_block(broker) -> None:
    portfolio = broker.get_portfolio(with_positions=False)
    assert portfolio.buying_power == Decimal("350.0000")
    assert portfolio.unleveraged_buying_power == Decimal("350.0000")


def test_a_raw_read_is_never_marked_reconciled(broker) -> None:
    """Only the Reconciler may set this, and the RiskManager requires it."""
    assert broker.get_portfolio().reconciled is False


def test_closed_positions_are_dropped(broker) -> None:
    symbols = {p.symbol for p in broker.get_positions()}
    assert "GONE" not in symbols
    assert symbols == {"VOO", "S"}


def test_encumbered_shares_are_not_sellable(broker) -> None:
    """S has 8 shares, all held by a resting stop. Selling 8 would be rejected."""
    position = next(p for p in broker.get_positions() if p.symbol == "S")
    assert position.quantity == Decimal("8")
    assert position.sellable_quantity == Decimal("0")


def test_fractional_positions_are_preserved_to_six_places(broker) -> None:
    position = next(p for p in broker.get_positions() if p.symbol == "VOO")
    assert position.quantity == Decimal("0.523456")
    assert position.is_fractional is True


def test_overnight_quantity_is_derived(broker) -> None:
    position = next(p for p in broker.get_positions() if p.symbol == "S")
    assert position.overnight_quantity == Decimal("3")


# -- quotes -----------------------------------------------------------------


def test_quote_freshness_is_measured_from_the_venue_timestamp(broker) -> None:
    """Not from when we fetched it: a frozen feed must look stale, not current."""
    quote = broker.get_quotes(["S"])["S"]
    assert quote.provenance.event_time == dt.datetime(
        2026, 9, 1, 23, 58, 57, 281149, tzinfo=dt.UTC
    )
    assert quote.provenance.age(dt.datetime(2026, 9, 2, 0, 0, tzinfo=dt.UTC)) > dt.timedelta(0)


def test_extended_hours_print_wins_when_more_recent(broker) -> None:
    quote = broker.get_quotes(["S"])["S"]
    assert quote.effective_price == Decimal("20.650000")


def test_wide_after_hours_spread_is_computed(broker) -> None:
    """The real observed spread on S: 20.43/20.76, about 160bps."""
    quote = broker.get_quotes(["S"])["S"]
    assert quote.spread == Decimal("0.330000")
    assert quote.spread_bps > Decimal("150")


def test_empty_symbol_list_makes_no_call(broker) -> None:
    assert broker.get_quotes([]) == {}
    assert "get_equity_quotes" not in broker.client.calls


# -- orders -----------------------------------------------------------------


def test_stop_order_is_not_misread_as_a_market_order(broker) -> None:
    """The broker reports a stop as type=market with trigger=stop.

    Reading `type` alone would classify a protective stop as a plain market
    order, and JARVIS would believe it held no protection.
    """
    order = next(o for o in broker.get_open_orders() if o.symbol == "S")
    assert order.order_type is OrderType.STOP_MARKET
    assert order.stop_price == Decimal("18.600000")
    assert order.is_stop is True


def test_terminal_orders_are_excluded(broker) -> None:
    assert all(o.state.is_open for o in broker.get_open_orders())
    assert "AAPL" not in {o.symbol for o in broker.get_open_orders()}


def test_orders_record_who_placed_them(broker) -> None:
    orders = {o.symbol: o for o in broker.get_open_orders()}
    assert orders["S"].placed_by_jarvis is True
    assert orders["XLE"].placed_by_jarvis is False


def test_order_fields_are_parsed(broker) -> None:
    order = next(o for o in broker.get_open_orders() if o.symbol == "XLE")
    assert order.side is OrderSide.SELL
    assert order.order_type is OrderType.LIMIT
    assert order.limit_price == Decimal("95.00")
    assert order.state is OrderState.CONFIRMED


# -- tradability ------------------------------------------------------------


def test_tradability_flags_are_mapped(broker) -> None:
    results = broker.get_tradability(["SPY", "BRK.B"])
    assert results["SPY"].fractional is True
    assert results["SPY"].all_day_tradable is True
    assert results["BRK.B"].all_day_tradable is False
    assert results["SPY"].is_open_for_business is True


def test_empty_account_type_tradabilities_is_not_treated_as_a_refusal(broker) -> None:
    """An empty list means undetermined, not 'not tradable'."""
    results = broker.get_tradability(["SPY", "BRK.B"])
    assert results["BRK.B"].account_type_tradable is None
    assert results["BRK.B"].is_open_for_business is True


# -- reconciliation ---------------------------------------------------------


def test_successful_reconciliation_marks_state_trustworthy(broker) -> None:
    portfolio, report = Reconciler(broker).reconcile()
    assert report.ok is True
    assert portfolio.reconciled is True
    assert report.positions_held == 2


def test_reconciliation_separates_jarvis_orders_from_external(broker) -> None:
    _, report = Reconciler(broker).reconcile()
    assert report.jarvis_orders == 1
    assert report.external_orders == 1
    assert any("not placed by JARVIS" in w for w in report.warnings)


def test_reconciliation_reports_protection_coverage(broker) -> None:
    _, report = Reconciler(broker).reconcile()
    assert "S" in report.protected_positions
    assert "VOO" in report.unprotected_positions


def test_incoherent_balances_fail_reconciliation() -> None:
    """Components that do not sum to the total mean one figure is stale."""
    bad = dict(PORTFOLIO_PAYLOAD["data"], total_value="99999.00")
    broker = RobinhoodBroker(FakeClient(get_portfolio={"data": bad}), ACCOUNT)
    portfolio, report = Reconciler(broker).reconcile()
    assert report.ok is False
    assert portfolio.reconciled is False
    assert any("balances disagree" in f for f in report.failures)


def test_zero_account_value_fails_reconciliation() -> None:
    bad = dict(PORTFOLIO_PAYLOAD["data"], total_value="0")
    broker = RobinhoodBroker(FakeClient(get_portfolio={"data": bad}), ACCOUNT)
    _, report = Reconciler(broker).reconcile()
    assert report.ok is False


def test_over_encumbered_position_fails_reconciliation() -> None:
    payload = {
        "data": {
            "positions": [
                {
                    "symbol": "S",
                    "quantity": "1.0",
                    "shares_held_for_sells": "8.0",
                }
            ]
        }
    }
    broker = RobinhoodBroker(FakeClient(get_equity_positions=payload), ACCOUNT)
    _, report = Reconciler(broker).reconcile()
    assert report.ok is False
    assert any("encumbered" in f for f in report.failures)


def test_negative_quantity_fails_on_a_long_only_account() -> None:
    payload = {"data": {"positions": [{"symbol": "S", "quantity": "-5.0"}]}}
    broker = RobinhoodBroker(FakeClient(get_equity_positions=payload), ACCOUNT)
    _, report = Reconciler(broker).reconcile()
    assert report.ok is False
    assert any("cannot short" in f for f in report.failures)


def test_failed_reconciliation_trips_the_circuit_breaker() -> None:
    bad = dict(PORTFOLIO_PAYLOAD["data"], total_value="99999.00")
    broker = RobinhoodBroker(FakeClient(get_portfolio={"data": bad}), ACCOUNT)
    state = RiskState()
    Reconciler(broker, state).reconcile()
    assert state.new_risk_blocked() is True


def test_non_agentic_account_fails_before_reading_anything() -> None:
    broker = RobinhoodBroker(FakeClient(), "000000001")
    with pytest.raises(BrokerAdapterError):
        Reconciler(broker).reconcile()


def test_unreadable_orders_fail_reconciliation() -> None:
    broker = RobinhoodBroker(
        FakeClient(get_equity_orders=RuntimeError("gateway down")), ACCOUNT
    )
    portfolio, report = Reconciler(broker).reconcile()
    assert report.ok is False
    assert portfolio.reconciled is False


def test_report_renders_without_credentials(broker) -> None:
    _, report = Reconciler(broker).reconcile()
    text = report.render()
    assert "PASSED" in text
    assert ACCOUNT not in text


@pytest.mark.parametrize("payload", [
    {}, {"data": None}, {"data": {"total_value": "broken"}},
    {"data": {"total_value": "NaN"}}, {"data": {"total_value": "Infinity"}},
    {"data": {"total_value": "0", "account_number": "different"}},
    {"error": "failed", "data": {"total_value": "0"}},
    {"data": {"total_value": "1", "currency": "CAD"}},
    {"next_cursor": "more", "data": {"total_value": "10"}},
])
def test_invalid_portfolio_does_not_become_a_zero_balance(payload):
    broker = RobinhoodBroker(FakeClient(get_portfolio=payload), "fixture")
    with pytest.raises(BrokerAdapterError):
        broker.get_portfolio(with_positions=False)


def test_reported_zero_balance_is_distinct_from_a_missing_balance():
    broker = RobinhoodBroker(FakeClient(get_portfolio={"data": {"total_value": "0"}}), "fixture")
    assert broker.get_portfolio(with_positions=False).total_value == Decimal("0")
