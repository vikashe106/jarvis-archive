"""PAPER mode can reach a verified ALPACA paper account and nothing else.

What would let a paper run touch real money, or trade unlike the real account,
if it broke:

  - the broker talks only to Alpaca's paper host; any other base URL is refused;
  - the account must carry Alpaca's paper prefix and be active, USD, unblocked;
  - the keys are re-checked: a different account behind the same keys refuses;
  - two sleeves may not share one key pair (their books would mix);
  - the data pair (ALPACA_API_*) is never used to trade;
  - a SELL larger than the shares held is refused (it would open a short);
  - only whole-share DAY LIMIT orders, regular session;
  - the engine accepts this broker by type, and still refuses an impostor.

Everything runs against an in-memory fake of Alpaca's REST API
(`httpx.MockTransport`); no socket is opened.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal

import httpx
import pytest
from pydantic import SecretStr

from jarvis.config import Settings
from jarvis.core.enums import OrderSide, OrderType, Provider
from jarvis.core.orders import OrderIntent
from jarvis.execution.engine import SubmissionRefused
from jarvis.providers.broker.alpaca_paper import (
    PAPER_HOST,
    AlpacaPaperBroker,
    PaperAccountRefused,
    alpaca_quotes,
)
from jarvis.providers.broker.paper_venues import paper_venue_types
from jarvis.providers.broker.webull_paper import WebullPaperBroker
from tests.safety.test_paper_execution import _intent, _run, paper, ready  # noqa: F401

ACCOUNT_ID = "acct-paper-1"


class FakeAlpaca:
    """Just enough of Alpaca's trading API to exercise the adapter."""

    def __init__(self, *, account: dict | None = None, positions: list | None = None,
                 asset: dict | None = None, order_status: str = "accepted") -> None:
        self.account = {"id": ACCOUNT_ID, "account_number": "PA1TEST", "status": "ACTIVE",
                        "currency": "USD", "cash": "100000", "equity": "100000",
                        "trading_blocked": False, "account_blocked": False}
        if account is not None:
            self.account.update(account)
        self.positions = positions or []
        self.asset = asset or {"symbol": "TEST", "status": "active", "tradable": True}
        self.order_status = order_status
        self.orders: list[dict] = []
        self.deleted: list[str] = []
        self.hosts: set[str] = set()

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.hosts.add(request.url.host)
        path = request.url.path
        if path == "/v2/account":
            return httpx.Response(200, json=self.account)
        if path == "/v2/positions":
            return httpx.Response(200, json=self.positions)
        if path.startswith("/v2/assets/"):
            return httpx.Response(200, json=self.asset)
        if path == "/v2/orders" and request.method == "POST":
            body = json.loads(request.content)
            order = {**body, "id": f"ord-{len(self.orders) + 1}", "status": self.order_status,
                     "filled_qty": "0", "created_at": "2026-12-14T15:00:00.123456789Z",
                     "submitted_at": "2026-12-14T15:00:00.123456789Z"}
            self.orders.append(order)
            return httpx.Response(200, json=order)
        if path == "/v2/orders" and request.method == "GET":
            return httpx.Response(200, json=[o for o in self.orders if o["status"] == "accepted"])
        if path == "/v2/orders:by_client_order_id":
            cid = request.url.params.get("client_order_id")
            for o in self.orders:
                if o["client_order_id"] == cid:
                    return httpx.Response(200, json=o)
            return httpx.Response(404, json={"message": "order not found"})
        if path.startswith("/v2/orders/") and request.method == "DELETE":
            self.deleted.append(path.rsplit("/", 1)[1])
            return httpx.Response(204)
        return httpx.Response(404, json={"message": "unknown"})

    def client(self, base_url: str = PAPER_HOST) -> httpx.Client:
        return httpx.Client(base_url=base_url, transport=httpx.MockTransport(self.handle))


def _settings(**pairs: str) -> Settings:
    return Settings(_env_file=None, **{k: SecretStr(v) for k, v in pairs.items()})


def _sell(qty: str = "3") -> OrderIntent:
    return OrderIntent(symbol="TEST", side=OrderSide.SELL, order_type=OrderType.LIMIT,
                       strategy_id="test_strategy", strategy_version="1.0.0",
                       quantity=Decimal(qty), limit_price=Decimal("100.00"))


# -- host and account identity ----------------------------------------------


@pytest.mark.parametrize("base", [
    "https://api.alpaca.markets",            # the LIVE host
    "http://paper-api.alpaca.markets",       # not TLS
    "https://paper-api.alpaca.markets.example.com",
    "https://data.alpaca.markets",
])
def test_only_the_paper_host_is_accepted(base) -> None:
    fake = FakeAlpaca()
    with pytest.raises(PaperAccountRefused, match=re.escape(f"only {PAPER_HOST}")):
        AlpacaPaperBroker(fake.client(base))
    assert fake.hosts == set()  # refused before any request


@pytest.mark.parametrize("account, why", [
    ({"account_number": "123456789"}, "not marked as an Alpaca paper account"),
    ({"account_number": ""}, "not marked as an Alpaca paper account"),
    ({"status": "ACCOUNT_CLOSED"}, "not an active USD account"),
    ({"currency": "EUR"}, "not an active USD account"),
    ({"trading_blocked": True}, "blocked"),
    ({"id": None}, "no id"),
])
def test_account_must_be_an_active_unblocked_paper_account(account, why) -> None:
    with pytest.raises(PaperAccountRefused, match=why):
        AlpacaPaperBroker(FakeAlpaca(account=account).client())


def test_refusal_never_prints_the_full_account_number() -> None:
    with pytest.raises(PaperAccountRefused) as err:
        AlpacaPaperBroker(FakeAlpaca(account={"account_number": "987654321"}).client())
    assert "987654321" not in str(err.value)


def test_a_verified_broker_is_a_paper_venue() -> None:
    broker = AlpacaPaperBroker(FakeAlpaca().client())
    assert broker.is_paper_venue is True and broker.account_id == ACCOUNT_ID


def test_keys_that_now_reach_another_account_refuse() -> None:
    fake = FakeAlpaca()
    broker = AlpacaPaperBroker(fake.client())
    fake.account["id"] = "someone-else"
    with pytest.raises(PaperAccountRefused, match="different account"):
        broker.portfolio()


# -- settings ---------------------------------------------------------------


def test_from_settings_needs_the_sleeve_paper_pair_not_the_data_pair() -> None:
    settings = _settings(alpaca_api_key="data", alpaca_api_secret="data")
    with pytest.raises(PaperAccountRefused, match="ALPACA_PAPER_API_KEY"):
        AlpacaPaperBroker.from_settings(settings, "alert")
    with pytest.raises(PaperAccountRefused, match="ALPACA_PAPER_CONTROL_API_KEY"):
        AlpacaPaperBroker.from_settings(settings, "control")


def test_two_sleeves_may_not_share_a_key_pair() -> None:
    settings = _settings(alpaca_paper_api_key="same", alpaca_paper_api_secret="s1",
                         alpaca_paper_control_api_key="same", alpaca_paper_control_api_secret="s2")
    with pytest.raises(PaperAccountRefused, match="same key pair"):
        AlpacaPaperBroker.from_settings(settings, "control", transport=httpx.MockTransport(
            FakeAlpaca().handle))


def test_unknown_sleeve_refuses() -> None:
    with pytest.raises(PaperAccountRefused, match="unknown Alpaca paper sleeve"):
        AlpacaPaperBroker.from_settings(_settings(), "apex")


def test_from_settings_talks_only_to_the_paper_host() -> None:
    fake = FakeAlpaca()
    settings = _settings(alpaca_paper_api_key="k1", alpaca_paper_api_secret="s1")
    broker = AlpacaPaperBroker.from_settings(settings, "alert",
                                             transport=httpx.MockTransport(fake.handle))
    broker.portfolio()
    assert fake.hosts == {"paper-api.alpaca.markets"}


def test_paper_keys_are_secret_fields() -> None:
    from jarvis.config import SECRET_FIELDS

    for field in ("alpaca_paper_api_key", "alpaca_paper_api_secret",
                  "alpaca_paper_control_api_key", "alpaca_paper_control_api_secret"):
        assert field in SECRET_FIELDS
    summary = str(_settings(alpaca_paper_api_key="supersecretkey").safe_summary())
    assert "supersecretkey" not in summary


# -- state ------------------------------------------------------------------


def test_portfolio_reports_cash_as_buying_power_not_margin() -> None:
    fake = FakeAlpaca(account={"cash": "2500", "equity": "4000", "buying_power": "16000"},
                      positions=[{"symbol": "TEST", "qty": "15", "side": "long",
                                  "avg_entry_price": "90", "current_price": "100",
                                  "qty_available": "15"}])
    state = AlpacaPaperBroker(fake.client()).portfolio()
    assert state.buying_power == Decimal("2500")
    assert state.total_value == Decimal("4000")
    assert state.positions[0].quantity == Decimal("15")
    assert state.provenance.provider is Provider.ALPACA


def test_a_short_position_stops_the_book() -> None:
    fake = FakeAlpaca(positions=[{"symbol": "TEST", "qty": "-5", "side": "short"}])
    with pytest.raises(RuntimeError, match="short"):
        AlpacaPaperBroker(fake.client()).positions()


# -- orders -----------------------------------------------------------------


def test_order_payload_is_whole_share_day_limit_regular_session() -> None:
    payload = AlpacaPaperBroker.order_payload(_intent())
    assert payload == {**payload, "type": "limit", "time_in_force": "day", "qty": "3",
                       "side": "buy", "extended_hours": False, "limit_price": "100.00"}
    with pytest.raises(ValueError, match="LIMIT"):
        AlpacaPaperBroker.order_payload(OrderIntent(
            symbol="TEST", side=OrderSide.BUY, order_type=OrderType.MARKET,
            strategy_id="s", strategy_version="1", quantity=Decimal("1")))
    # OrderIntent itself refuses a fractional limit order; the adapter would too.
    with pytest.raises(ValueError, match=r"fractional|whole-share"):
        AlpacaPaperBroker.order_payload(OrderIntent(
            symbol="TEST", side=OrderSide.BUY, order_type=OrderType.LIMIT,
            strategy_id="s", strategy_version="1", quantity=Decimal("1.5"),
            limit_price=Decimal("10")))


def test_sell_larger_than_holding_is_refused_before_the_wire() -> None:
    fake = FakeAlpaca(positions=[{"symbol": "TEST", "qty": "2", "side": "long"}])
    broker = AlpacaPaperBroker(fake.client())
    ok, why = broker.preview(_sell("3"))
    assert not ok and "no shorting" in why[0]
    with pytest.raises(PaperAccountRefused, match="open a short"):
        _run(broker.send(_sell("3")))
    assert fake.orders == []


def test_preview_fails_closed() -> None:
    assert not AlpacaPaperBroker(FakeAlpaca(asset={"status": "inactive", "tradable": True})
                                 .client()).preview(_intent())[0]
    assert not AlpacaPaperBroker(FakeAlpaca(asset={"status": "active", "tradable": False})
                                 .client()).preview(_intent())[0]
    assert not AlpacaPaperBroker(FakeAlpaca(account={"cash": "50"}).client()).preview(_intent())[0]
    assert AlpacaPaperBroker(FakeAlpaca().client()).preview(_intent())[0]


def test_rejected_order_is_not_acknowledged() -> None:
    broker = AlpacaPaperBroker(FakeAlpaca(order_status="rejected").client())
    result = _run(broker.send(_intent()))
    assert result["response"]["accepted"] is False and result["response"]["error"]


def test_open_orders_come_back_in_the_runner_shape_and_cancel_by_client_id() -> None:
    fake = FakeAlpaca()
    broker = AlpacaPaperBroker(fake.client())
    intent = _intent().model_copy(update={"client_ref_id": "jarvis-abc"})
    _run(broker.send(intent))
    legs = broker.open_order_legs()
    assert legs[0]["client_order_id"] == "jarvis-abc"
    assert legs[0]["side"] == "BUY" and legs[0]["symbol"] == "TEST"
    assert legs[0]["total_quantity"] == "3" and legs[0]["place_time"].isdigit()
    assert broker.pending_symbols("BUY") == {"TEST"}
    assert broker.order_detail("jarvis-abc")["status"] == "ACCEPTED"
    assert broker.order_detail("jarvis-missing") is None
    broker.cancel("jarvis-abc")
    assert fake.deleted == ["ord-1"]


# -- the engine -------------------------------------------------------------


def test_alpaca_broker_is_on_the_closed_venue_list() -> None:
    assert paper_venue_types() == (WebullPaperBroker, AlpacaPaperBroker)


def test_paper_mode_sends_to_a_verified_alpaca_broker(ready, paper) -> None:  # noqa: F811
    fake = FakeAlpaca()
    broker = AlpacaPaperBroker(fake.client())
    _run(paper.submit(ready(account=ACCOUNT_ID), _intent(), broker.send))
    assert len(fake.orders) == 1 and fake.orders[0]["symbol"] == "TEST"


def test_paper_mode_refuses_the_wrong_alpaca_account(ready, paper) -> None:  # noqa: F811
    fake = FakeAlpaca()
    broker = AlpacaPaperBroker(fake.client())
    with pytest.raises(SubmissionRefused, match="paper account or submitter mismatch"):
        _run(paper.submit(ready(account="another-account"), _intent(), broker.send))
    assert fake.orders == []


def test_an_unverified_alpaca_object_is_refused(ready, paper) -> None:  # noqa: F811
    broker = AlpacaPaperBroker.__new__(AlpacaPaperBroker)  # skips verification
    with pytest.raises(SubmissionRefused, match="verified"):
        _run(paper.submit(ready(account=ACCOUNT_ID), _intent(), broker.send))


def test_rejected_alpaca_order_leaves_submission_unknown(ready, paper) -> None:  # noqa: F811
    broker = AlpacaPaperBroker(FakeAlpaca(order_status="rejected").client())
    outcome = ready(account=ACCOUNT_ID)
    with pytest.raises(Exception):  # noqa: B017 - the engine re-raises the ack failure
        _run(paper.submit(outcome, _intent(), broker.send))
    assert outcome.submission_state == "UNKNOWN"


# -- quotes -----------------------------------------------------------------


def test_quotes_carry_their_exchange_time_and_skip_unusable_rows() -> None:
    hosts: set[str] = set()

    def handle(request: httpx.Request) -> httpx.Response:
        hosts.add(request.url.host)
        assert request.url.params["feed"] == "iex"
        return httpx.Response(200, json={
            "TEST": {"latestQuote": {"bp": 99.5, "ap": 100.5, "t": "2026-12-14T15:00:00.5Z"},
                     "latestTrade": {"p": 100.0, "t": "2026-12-14T14:59:59Z"},
                     "prevDailyBar": {"c": 98.0}},
            "EMPTY": {"latestQuote": {"bp": 0, "ap": 0}},  # no timestamp: skipped
        })

    quotes = alpaca_quotes(["TEST", "EMPTY"], _settings(alpaca_api_key="k", alpaca_api_secret="s"),
                           transport=httpx.MockTransport(handle))
    assert set(quotes) == {"TEST"}
    q = quotes["TEST"]
    assert q.bid == Decimal("99.5") and q.ask == Decimal("100.5")
    assert q.provenance.event_time.isoformat().startswith("2026-12-14T15:00:00.5")
    assert q.provenance.provider is Provider.ALPACA
    assert hosts == {"data.alpaca.markets"}


def test_quotes_without_any_key_return_nothing() -> None:
    assert alpaca_quotes(["TEST"], _settings()) == {}


def test_snapshot_times_are_independent_and_spreads_use_the_book(monkeypatch):
    import datetime as dt

    from jarvis.apex.catalyst_paper import timely_trade
    from scripts.run_paper_catalyst import _quote_diagnostic

    received = dt.datetime(2026, 12, 14, 15, tzinfo=dt.UTC)
    monkeypatch.setattr("jarvis.providers.broker.alpaca_paper.utc_now", lambda: received)
    fresh = received.isoformat()
    old = (received - dt.timedelta(seconds=31)).isoformat()

    def snapshot(book_at, trade_at):
        return {"latestQuote": {"bp": 97.5, "ap": 102.5, "t": book_at},
                "latestTrade": {"p": 100, "t": trade_at}}

    body = {"UNDATED": snapshot(None, fresh), "OLD": snapshot(old, fresh),
            "PRINT": snapshot(fresh, None), "WIDE": snapshot(fresh, fresh),
            "BAD": {"latestQuote": "broken"}, "OTHER": snapshot(fresh, fresh)}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    quotes = alpaca_quotes(["UNDATED", "OLD", "PRINT", "WIDE", "BAD"],
                           _settings(alpaca_api_key="k", alpaca_api_secret="s"), transport=transport)
    assert set(quotes) == {"OLD", "PRINT", "WIDE"}
    assert quotes["PRINT"].effective_price is None and not quotes["PRINT"].has_traded
    assert not timely_trade(quotes["OLD"], "OLD", received)
    assert quotes["WIDE"].spread_bps == Decimal(500)
    checked = received + dt.timedelta(seconds=2)
    record = _quote_diagnostic(quotes["OLD"], checked)
    assert record["quote_age_at_receipt_s"] == 31
    assert record["trade_age_at_receipt_s"] == 0
    assert record["processing_s"] == 2
    assert record["spread_bps"] == 500 and record["feed"] == "iex"
    assert _quote_diagnostic(None, checked)["missing"]
