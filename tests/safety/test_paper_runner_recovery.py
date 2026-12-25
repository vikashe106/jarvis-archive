"""The catalyst paper runner under crashes, timeouts, partial fills, outages
and concurrent launches.

These drive the REAL runner (`scripts/run_paper_catalyst.py`) end to end
against an in-memory Alpaca paper exchange served through httpx's
MockTransport: no socket is opened, and the real `AlpacaPaperBroker`,
`OrderLedger`, `DecisionEngine`, `RiskManager` and `ExecutionEngine` run
unmodified. Only the inputs a test cannot own are replaced: the clock's
session, quotes, the regime reading, the catalyst feed, the liquid universe,
the registration check and the operator's risk-state file.

Each test asserts behaviour at the exchange -- what was actually sent, and
how much -- not that a function exists.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import types
import uuid
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from jarvis.core.enums import DataType, MarketSession, Provider
from jarvis.core.market import Quote
from jarvis.core.provenance import Provenance
from jarvis.providers.broker import alpaca_paper as ap

REPO = Path(__file__).resolve().parents[2]
FAR = (dt.datetime.now(dt.UTC) + dt.timedelta(days=30)).isoformat()


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return _load("run_paper_catalyst_recovery", "run_paper_catalyst.py")


def _step(coro):
    """Step the coroutine directly: `asyncio.run` opens a socket pair on
    Windows, which the suite's socket guard rightly refuses."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("the runner awaited real I/O")


# -- an in-memory Alpaca paper account ---------------------------------------


class Exchange:
    """One Alpaca paper account: positions, orders, and failure switches."""

    def __init__(self, sleeve: str, cash: str = "10000") -> None:
        self.id = f"acct-{sleeve}"
        self.cash = Decimal(cash)
        self.positions: dict[str, Decimal] = {}
        self.orders: dict[str, dict] = {}  # by client_order_id
        self.posts: list[dict] = []
        self.timeout_after_post = False   # the order lands, the reply is lost
        self.down = False                 # every request fails

    # test helpers
    def hold(self, symbol: str, qty: int) -> None:
        self.positions[symbol] = Decimal(qty)

    def book(self, cid: str, symbol: str, side: str, qty: int, filled: int, status: str,
             minutes_ago: int = 30) -> None:
        at = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=minutes_ago)
        self.orders[cid] = {"id": f"o-{cid}", "client_order_id": cid, "symbol": symbol,
                            "side": side.lower(), "qty": str(qty), "filled_qty": str(filled),
                            "limit_price": "100", "status": status,
                            "submitted_at": at.isoformat().replace("+00:00", "Z")}

    def sells(self) -> list[dict]:
        return [p for p in self.posts if p["side"] == "sell"]

    # the HTTP surface
    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("paper account unreachable", request=request)
        path, method = request.url.path, request.method
        if path == "/v2/account":
            equity = self.cash + sum(q * 100 for q in self.positions.values())
            return httpx.Response(200, json={
                "id": self.id, "account_number": "PA" + self.id, "status": "ACTIVE",
                "currency": "USD", "equity": str(equity), "cash": str(self.cash)})
        if path == "/v2/positions":
            return httpx.Response(200, json=[
                {"symbol": s, "qty": str(q), "qty_available": str(q), "side": "long",
                 "avg_entry_price": "100", "current_price": "100"}
                for s, q in self.positions.items() if q])
        if path == "/v2/orders:by_client_order_id":
            order = self.orders.get(request.url.params["client_order_id"])
            return httpx.Response(200, json=order) if order else httpx.Response(404, json={})
        if path == "/v2/orders" and method == "GET":
            return httpx.Response(200, json=[o for o in self.orders.values()
                                             if o["status"] in {"new", "accepted", "partially_filled"}])
        if path == "/v2/orders" and method == "POST":
            body = json.loads(request.content)
            self.posts.append(body)
            order = {"id": f"o-{uuid.uuid4().hex[:8]}", "client_order_id": body["client_order_id"],
                     "symbol": body["symbol"], "side": body["side"], "qty": body["qty"],
                     "filled_qty": "0", "limit_price": body["limit_price"], "status": "new",
                     "submitted_at": dt.datetime.now(dt.UTC).isoformat().replace("+00:00", "Z")}
            self.orders[body["client_order_id"]] = order
            if self.timeout_after_post:
                raise httpx.ReadTimeout("reply lost", request=request)
            return httpx.Response(200, json=order)
        if path.startswith("/v2/orders/") and method == "DELETE":
            for order in self.orders.values():
                if order["id"] == path.rsplit("/", 1)[1]:
                    order["status"] = "canceled"
            return httpx.Response(204)
        if path.startswith("/v2/assets/"):
            return httpx.Response(200, json={"status": "active", "tradable": True})
        return httpx.Response(404, json={})


def _quote(symbol: str, price: str) -> Quote:
    now = dt.datetime.now(dt.UTC)
    p = Decimal(price)
    return Quote(
        provenance=Provenance(provider=Provider.ALPACA, data_type=DataType.QUOTE, symbol=symbol,
                              event_time=now, retrieval_time=now, market_session=MarketSession.REGULAR),
        symbol=symbol, bid=p - Decimal("0.01"), ask=p + Decimal("0.01"),
        last_trade_price=p, last_trade_time=now, previous_close=p)


class Harness:
    """Everything one runner invocation needs, offline."""

    def __init__(self, runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.runner = runner
        self.data_root = tmp_path / "data"
        self.root = self.data_root / "paper" / "catalyst"
        self.exchanges = {s: Exchange(s) for s in ("alert", "control")}
        self.prices: dict[str, str] = {}
        self.registration: str | None = None
        self.beats: list[dict] = []

        def from_settings(cls, settings=None, sleeve="alert", *, transport=None):
            exchange = self.exchanges[sleeve]
            client = httpx.Client(base_url=ap.PAPER_HOST, transport=httpx.MockTransport(exchange.handle))
            return cls(client, sleeve=sleeve)

        def quotes(symbols, settings=None, **_):
            return {s: _quote(s, self.prices[s]) for s in symbols if s in self.prices}

        apex = _load("run_paper_apex_recovery", "run_paper_apex.py")
        monkeypatch.setattr(apex, "_rebind_data_root", lambda root: None)
        monkeypatch.setattr(apex, "classify_regime", lambda *a, **k: types.SimpleNamespace(
            label="NEUTRAL", provenance=types.SimpleNamespace(event_time=dt.datetime.now(dt.UTC))))

        from jarvis.core import clock
        from jarvis.research import universe
        from jarvis.risk.breakers import RiskState

        monkeypatch.setattr(ap.AlpacaPaperBroker, "from_settings", classmethod(from_settings))
        monkeypatch.setattr(ap, "alpaca_quotes", quotes)
        monkeypatch.setattr(clock, "current_session", lambda now=None: MarketSession.REGULAR)
        monkeypatch.setattr(universe, "liquid_names", lambda root: ["TEST", "OTHER"])
        monkeypatch.setattr(RiskState, "load_default", classmethod(lambda cls: RiskState()))
        monkeypatch.setattr(runner, "_apex_runner", lambda: apex)
        monkeypatch.setattr(runner, "_events", lambda path: [])
        monkeypatch.setattr(runner, "check_registration", lambda path, hyp: self.registration)

        # The study records (signals.json and its journal) have their own
        # strict reader, tested in tests/unit/test_timing_coverage.py. These
        # tests seed orders without signals, which that reader rightly refuses
        # ("Missing study checkpoint"), so it is replaced here unless a test
        # opts back in with `real_study = True`.
        real_resume = runner._resume_study
        self.real_study = False

        def resume(root, now, *, repair=False):
            if self.real_study:
                return real_resume(root, now, repair=repair)
            path = root / "experiment.json"
            return (json.loads(path.read_text()), {}) if path.exists() else ({}, {})

        monkeypatch.setattr(runner, "_resume_study", resume)

    def args(self, **over):
        base = dict(execute=True, hypothesis="H-test", data_root=self.data_root,
                    catalysts=self.data_root / "live" / "catalysts.jsonl", env_file=None,
                    since=None, preview_value=10_000)
        return types.SimpleNamespace(**{**base, **over})

    def run(self, **over) -> int:
        return _step(self.runner.run(self.args(**over)))

    def ledger(self, sleeve: str):
        from jarvis.execution.order_ledger import OrderLedger

        return OrderLedger(self.root / sleeve)

    def owned_entry(self, sleeve: str, cid: str, *, qty: int, filled: int, status: str,
                    signal: str = "sig-1", stop: str = "95", target: str = "110") -> None:
        """A previous run's entry: reserved and sent, and what the exchange did with it."""
        led = self.ledger(sleeve)
        led.reserve(cid, "TEST", "BUY", qty, 100.0, reason="entry: catalyst",
                    measurement={"signal_id": signal, "sleeve": sleeve, "stop": stop,
                                 "target": target, "time_stop": FAR})
        led.mark(cid, "SUBMITTED")
        ex = self.exchanges[sleeve]
        ex.book(cid, "TEST", "BUY", qty, filled, status)
        ex.positions["TEST"] = ex.positions.get("TEST", Decimal(0)) + filled


@pytest.fixture
def h(runner, tmp_path, monkeypatch) -> Harness:
    harness = Harness(runner, tmp_path, monkeypatch)
    # Start the experiment (both accounts, live registration), as the first
    # scheduled run does. The shipped policy makes that run exit 4.
    assert harness.run() == runner.EXIT_INFEASIBLE
    assert (harness.root / "experiment.json").exists()
    return harness


# -- ownership and partial fills --------------------------------------------


def test_partial_fill_exit_sells_only_the_experiments_shares(h) -> None:
    """10 bought, 6 filled, rest cancelled; the account also holds 5 TEST and
    100 OTHER the experiment never bought. A stop exit sells exactly 6."""
    h.owned_entry("alert", "buy-1", qty=10, filled=6, status="canceled")
    h.exchanges["alert"].positions["TEST"] += 5
    h.exchanges["alert"].hold("OTHER", 100)
    h.prices.update(TEST="90", OTHER="1")  # TEST below its 95 stop; OTHER collapsed
    code = h.run()
    sells = h.exchanges["alert"].sells()
    assert [(s["symbol"], s["qty"]) for s in sells] == [("TEST", "6")]
    assert not h.exchanges["control"].posts
    assert code == h.runner.EXIT_INFEASIBLE  # healthy run, but no entry can pass the shipped policy
    order = h.ledger("alert").orders()["buy-1"]
    assert (order.state, order.filled_quantity) == ("CANCELLED", 6.0)


def test_a_saved_stop_for_a_position_the_experiment_does_not_own_is_dropped(h) -> None:
    """A stale paper_state.json stop on OTHER must not sell the operator's OTHER."""
    sleeve_root = h.root / "alert"
    sleeve_root.mkdir(parents=True, exist_ok=True)
    (sleeve_root / "paper_state.json").write_text(json.dumps({"stops": {
        "OTHER": {"stop": "50", "target": "200", "time_stop": FAR, "signal_id": "old"}}}))
    h.exchanges["alert"].hold("OTHER", 100)
    h.prices.update(OTHER="10")
    h.run()
    assert not h.exchanges["alert"].posts
    assert json.loads((sleeve_root / "paper_state.json").read_text())["stops"] == {}


def test_a_damaged_sleeve_state_never_strands_a_position(h) -> None:
    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    sleeve_root = h.root / "alert"
    (sleeve_root / "paper_state.json").write_text('{"stops": ')  # torn write
    h.prices.update(TEST="90")
    h.run()
    assert [(s["symbol"], s["qty"]) for s in h.exchanges["alert"].sells()] == [("TEST", "10")]
    assert (sleeve_root / "paper_state.damaged.json").read_text() == '{"stops": '


def test_exit_never_sells_more_than_the_account_releases(h) -> None:
    """Fills say 10 are ours, but the account holds 4 (sold by hand). Sell 4
    at most, and report the shortfall instead of a healthy run."""
    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    h.exchanges["alert"].positions["TEST"] = Decimal(4)
    h.prices.update(TEST="90")
    code = h.run()
    assert [s["qty"] for s in h.exchanges["alert"].sells()] == ["4"]
    assert code == h.runner.EXIT_DEGRADED


# -- exits: latched, never doubled ------------------------------------------


def test_a_triggered_stop_stays_due_after_a_rebound(h) -> None:
    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    h.prices.update(TEST="90")
    h.run()
    ex = h.exchanges["alert"]
    assert len(ex.sells()) == 1
    # The exit expires unfilled; the price rebounds above the stop.
    for order in ex.orders.values():
        if order["side"] == "sell":
            order["status"] = "canceled"
    h.prices.update(TEST="99")
    h.run()
    assert [s["qty"] for s in ex.sells()] == ["10", "10"]  # re-sent, not forgotten


def test_a_working_exit_is_not_sent_twice(h) -> None:
    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    h.prices.update(TEST="90")
    h.run()
    h.run()
    assert len(h.exchanges["alert"].sells()) == 1


def test_a_send_whose_reply_is_lost_is_never_resent(h) -> None:
    """The order reached the exchange; the reply timed out. The runner must
    record UNKNOWN, report a degraded run, and on the next run find the order
    by its client id instead of sending another."""
    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    h.prices.update(TEST="90")
    ex = h.exchanges["alert"]
    ex.timeout_after_post = True
    assert h.run() == h.runner.EXIT_DEGRADED
    sell_cid = ex.sells()[0]["client_order_id"]
    assert h.ledger("alert").orders()[sell_cid].state == "UNKNOWN"
    ex.timeout_after_post = False
    h.run()
    assert len(ex.sells()) == 1
    assert h.ledger("alert").orders()[sell_cid].state == "OPEN"


def test_a_crash_after_reserving_never_resends_within_the_grace_period(h) -> None:
    """RESERVED, then the process died: the send may or may not have happened.
    An empty lookup must not reopen the exit; nothing is sent this run."""
    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    led = h.ledger("alert")
    led.reserve("sell-1", "TEST", "SELL", 10, 89.0, reason="exit: stop hit",
                measurement={"signal_id": "sig-1", "trigger": "stop hit"})
    h.prices.update(TEST="90")
    assert h.run() == h.runner.EXIT_DEGRADED
    assert not h.exchanges["alert"].posts
    assert led.orders()["sell-1"].state == "UNKNOWN"


# -- one failure never disables the rest ------------------------------------


def test_one_account_outage_leaves_the_other_accounts_stops_running(h) -> None:
    h.owned_entry("control", "buy-c", qty=10, filled=10, status="filled")
    h.exchanges["alert"].down = True
    h.prices.update(TEST="90")
    code = h.run()
    assert [s["qty"] for s in h.exchanges["control"].sells()] == ["10"]
    assert code == h.runner.EXIT_DEGRADED


def test_a_closed_registration_still_protects_held_positions(h) -> None:
    h.registration = "H-test is CONFIRMED; the experiment is over or was abandoned"
    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    h.prices.update(TEST="90")
    before = (h.root / "experiment.json").read_bytes()
    code = h.run()
    assert [s["qty"] for s in h.exchanges["alert"].sells()] == ["10"]
    assert code == h.runner.EXIT_DEGRADED
    assert (h.root / "experiment.json").read_bytes() == before  # never restarted


def test_no_experiment_is_started_without_its_registration(runner, tmp_path, monkeypatch) -> None:
    fresh = Harness(runner, tmp_path, monkeypatch)
    fresh.registration = "H-test is not in hypothesis_registry.jsonl"
    assert fresh.run() == runner.EXIT_DEGRADED
    assert not (fresh.root / "experiment.json").exists()
    fresh.registration = None
    fresh.exchanges["control"].down = True  # nor with one account missing
    assert fresh.run() == runner.EXIT_DEGRADED
    assert not (fresh.root / "experiment.json").exists()


def test_a_missing_quote_is_reported_not_guessed(h) -> None:
    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    assert h.run() == h.runner.EXIT_DEGRADED  # no TEST price at all
    assert not h.exchanges["alert"].posts


def test_unattributed_ledger_orders_hold_entries_and_are_reported(h) -> None:
    led = h.ledger("alert")
    led.reserve("orphan", "TEST", "BUY", 5, 100.0)
    led.mark("orphan", "SUBMITTED")
    h.exchanges["alert"].book("orphan", "TEST", "BUY", 5, 5, "filled")
    h.exchanges["alert"].hold("TEST", 5)
    h.prices.update(TEST="90")
    assert h.run() == h.runner.EXIT_DEGRADED
    assert not h.exchanges["alert"].posts  # no rule, no guess


# -- concurrency and records ------------------------------------------------


def test_a_second_concurrent_runner_does_nothing(h) -> None:
    from jarvis.execution.runner_lock import exclusive_runner

    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    h.prices.update(TEST="90")
    with exclusive_runner(h.data_root / "paper" / "catalyst.runner.lock"):
        assert h.run() == h.runner.EXIT_BUSY
    assert not h.exchanges["alert"].posts
    assert h.run() == h.runner.EXIT_INFEASIBLE  # the lock is released with its holder
    assert len(h.exchanges["alert"].sells()) == 1


def test_the_shipped_policy_is_reported_infeasible_every_run(h, capsys) -> None:
    """Audit A15: the registered assumed edge cannot clear the hard net-edge
    floor even at zero cost. That must be visible as exit 4, not a quiet 0."""
    assert h.run() == h.runner.EXIT_INFEASIBLE
    assert "INFEASIBLE: assumed gross edge" in capsys.readouterr().out


def test_a_damaged_checkpoint_is_kept_refused_and_positions_still_protected(h) -> None:
    """Never a fresh history over a damaged one; never a stranded position."""
    h.real_study = True
    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    (h.root / "signals.json").write_text("{")
    h.prices.update(TEST="90")
    assert h.run() == h.runner.EXIT_DEGRADED
    assert (h.root / "signals.json").read_text() == "{"
    assert [s["qty"] for s in h.exchanges["alert"].sells()] == ["10"]


def test_plan_only_sends_nothing_and_needs_no_lock(h) -> None:
    from jarvis.execution.runner_lock import exclusive_runner

    h.owned_entry("alert", "buy-1", qty=10, filled=10, status="filled")
    h.prices.update(TEST="90")
    with exclusive_runner(h.data_root / "paper" / "catalyst.runner.lock"):
        assert h.run(execute=False, hypothesis=None) != h.runner.EXIT_BUSY
    assert not h.exchanges["alert"].posts


# -- the durable entry reservation ------------------------------------------


def _intent(symbol="TEST", qty="3", ref="ref-1", signal="sig-1"):
    from jarvis.core.enums import OrderSide, OrderType
    from jarvis.core.orders import OrderIntent

    return OrderIntent(symbol=symbol, side=OrderSide.BUY, order_type=OrderType.LIMIT,
                       strategy_id="s", strategy_version="1", quantity=Decimal(qty),
                       limit_price=Decimal("100"), client_ref_id=ref, signal_id=signal)


def test_an_orphaned_entry_reservation_settles_from_the_broker(tmp_path) -> None:
    from jarvis.execution.entry_store import EntryStore

    store = EntryStore(tmp_path / "e.sqlite3")
    intent = _intent()
    store.reserve("A", intent, "wire-1")
    now = dt.datetime.now(dt.UTC)
    grace = dt.timedelta(hours=1)
    # Unreadable broker, or nothing there yet: still PENDING, entries held.
    assert store.resolve("A", lambda ref: (_ for _ in ()).throw(OSError()), now, grace) == 1
    assert store.resolve("A", lambda ref: None, now, grace) == 1
    # The broker shows a DIFFERENT order under our id: never guessed.
    other = {"client_order_id": "wire-1", "symbol": "TEST", "side": "BUY",
             "total_quantity": "4", "limit_price": "100"}
    assert store.resolve("A", lambda ref: other, now, grace) == 1
    # The broker shows ours: acknowledged, and a NEW entry may reserve.
    assert store.resolve("A", lambda ref: {**other, "total_quantity": "3"}, now, grace) == 0
    store.reserve("A", _intent("NEXT", ref="ref-2", signal="sig-2"), "wire-2")


def test_an_entry_reservation_never_seen_closes_only_after_grace(tmp_path) -> None:
    from jarvis.execution.entry_store import EntryStore

    store = EntryStore(tmp_path / "e.sqlite3")
    store.reserve("A", _intent(), "wire-1")
    later = dt.datetime.now(dt.UTC) + dt.timedelta(hours=2)
    assert store.resolve("A", lambda ref: None, later, dt.timedelta(hours=1)) == 0
    with pytest.raises(Exception):  # noqa: B017 - the same signal is never re-sent
        store.reserve("A", _intent(ref="ref-1b"), "wire-1b")
