"""Durable order lifecycle: every crash/ack boundary resolves without a
duplicate send and without guessing (P1 #3 of the 2026-09-24 plan)."""

from __future__ import annotations

import datetime as dt

from jarvis.execution.order_ledger import UNKNOWN_GRACE, OrderLedger


class FakeBroker:
    def __init__(self, orders=None, fail=False):
        self.orders = orders or {}
        self.fail = fail

    def order_detail(self, cid):
        if self.fail:
            raise TimeoutError("network")
        return self.orders.get(cid)


class Clock:
    def __init__(self):
        self.t = dt.datetime(2026, 9, 24, 14, 0, tzinfo=dt.UTC)

    def __call__(self):
        return self.t


def _ledger(tmp_path):
    clock = Clock()
    return OrderLedger(tmp_path, clock=clock), clock


def test_reserved_row_is_never_closed_by_one_empty_lookup(tmp_path) -> None:
    """Audit A34. A process killed after the send but before recording it
    leaves RESERVED. An empty lookup cannot prove the order never left, so the
    row stays unresolved (blocking entries, counted as a pending buy) until the
    broker shows it or the grace period passes."""
    led, _clock = _ledger(tmp_path)
    led.reserve("c1", "WB", "BUY", 100, 6.55)
    assert [o.client_order_id for o in led.reconcile(FakeBroker())] == ["c1"]
    assert led.orders()["c1"].state == "UNKNOWN"
    assert [o.symbol for o in led.pending("BUY")] == ["WB"]
    # The order turns up late: the ledger follows it, and nothing is resent.
    led.reconcile(FakeBroker({"c1": {"client_order_id": "c1", "symbol": "WB", "side": "BUY",
                                     "total_quantity": "100", "status": "FILLED",
                                     "filled_quantity": "100"}}))
    assert led.orders()["c1"].state == "FILLED"


def test_reserved_row_never_seen_closes_only_after_grace(tmp_path) -> None:
    led, clock = _ledger(tmp_path)
    led.reserve("c1", "WB", "BUY", 100, 6.55)
    led.reconcile(FakeBroker())
    clock.t += UNKNOWN_GRACE + dt.timedelta(minutes=1)
    assert led.reconcile(FakeBroker()) == []
    assert led.orders()["c1"].state == "NOT_FOUND"
    assert led.pending("BUY") == []


def test_broker_order_that_differs_from_the_reservation_stays_unresolved(tmp_path) -> None:
    led, _ = _ledger(tmp_path)
    led.reserve("c1", "WB", "BUY", 100, 6.55)
    led.mark("c1", "SUBMITTED")
    other = {"client_order_id": "c1", "symbol": "WB", "side": "SELL", "total_quantity": "100",
             "status": "FILLED", "filled_quantity": "100"}
    assert len(led.reconcile(FakeBroker({"c1": other}))) == 1
    o = led.orders()["c1"]
    assert (o.state, o.filled_quantity) == ("MISMATCH", 0.0)


def test_cumulative_fill_that_shrinks_is_a_mismatch(tmp_path) -> None:
    led, _ = _ledger(tmp_path)
    led.reserve("c1", "WB", "BUY", 100, 6.55)
    led.reconcile(FakeBroker({"c1": {"status": "PARTIALLY_FILLED", "filled_quantity": "40"}}))
    assert len(led.reconcile(FakeBroker({"c1": {"status": "PARTIALLY_FILLED",
                                                 "filled_quantity": "30"}}))) == 1
    assert led.orders()["c1"].filled_quantity == 40.0


def _measured(led, cid, sid, side, qty, **extra):
    led.reserve(cid, "TEST", side, qty, 100.0, reason=f"{side.lower()}",
                measurement={"signal_id": sid, "sleeve": "alert", **extra})


def test_signal_book_counts_only_confirmed_fills(tmp_path) -> None:
    """A submission is never a position: owned comes from cumulative fills."""
    led, _ = _ledger(tmp_path)
    _measured(led, "b1", "s1", "BUY", 10, stop="97", target="106", time_stop="2026-09-30T19:30:00+00:00")
    led.mark("b1", "SUBMITTED")
    book = led.books()["s1"]
    assert (book.owned, book.working_buy, book.entry_attempted) == (0.0, 10.0, True)
    assert book.rule["stop"] == "97"
    led.reconcile(FakeBroker({"b1": {"status": "PARTIALLY_FILLED", "filled_quantity": "4"}}))
    led.reconcile(FakeBroker({"b1": {"status": "CANCELED", "filled_quantity": "4"}}))
    book = led.books()["s1"]
    assert (book.owned, book.working_buy, book.flat) == (4.0, 0.0, False)


def test_exit_attempt_latches_until_flat(tmp_path) -> None:
    led, _ = _ledger(tmp_path)
    _measured(led, "b1", "s1", "BUY", 10)
    led.reconcile(FakeBroker({"b1": {"status": "FILLED", "filled_quantity": "10"}}))
    _measured(led, "x1", "s1", "SELL", 10, trigger="stop hit")
    led.reconcile(FakeBroker({"x1": {"status": "CANCELED", "filled_quantity": "6"}}))
    book = led.books()["s1"]
    assert (book.owned, book.exit_reason, book.working_sell) == (4.0, "stop hit", 0.0)
    _measured(led, "x2", "s1", "SELL", 4, trigger="stop hit")
    led.reconcile(FakeBroker({"x2": {"status": "FILLED", "filled_quantity": "4"}}))
    assert led.books()["s1"].flat


def test_locally_refused_entry_is_not_an_attempt(tmp_path) -> None:
    led, _ = _ledger(tmp_path)
    _measured(led, "b1", "s1", "BUY", 10)
    led.mark("b1", "NOT_SENT", note="refused: blocked")
    assert not led.books()["s1"].entry_attempted


def test_lost_ack_resolves_from_the_broker_and_is_never_resent(tmp_path) -> None:
    led, _ = _ledger(tmp_path)
    led.reserve("c1", "WB", "BUY", 100, 6.55)
    led.mark("c1", "UNKNOWN", note="send raised TimeoutError")
    # Until reconciled it counts as a pending buy (not re-sent, capacity reserved).
    assert [o.symbol for o in led.pending("BUY")] == ["WB"]
    led.reconcile(FakeBroker({"c1": {"status": "FILLED", "filled_quantity": "100"}}))
    o = led.orders()["c1"]
    assert (o.state, o.filled_quantity) == ("FILLED", 100.0)
    assert led.pending("BUY") == []


def test_partial_fill_keeps_the_remainder_reserved(tmp_path) -> None:
    led, _ = _ledger(tmp_path)
    led.reserve("c1", "GSL", "BUY", 1000, 44.93)
    led.mark("c1", "SUBMITTED")
    assert led.reconcile(FakeBroker({"c1": {"status": "PARTIAL_FILLED", "filled_quantity": "400"}})) == []
    o = led.pending("BUY")[0]
    assert (o.state, o.unfilled) == ("PARTIAL", 600.0)


def test_unfindable_submitted_order_blocks_entries_then_is_closed_out(tmp_path) -> None:
    led, clock = _ledger(tmp_path)
    led.reserve("c1", "XYF", "BUY", 50, 3.9)
    led.mark("c1", "SUBMITTED")
    assert [o.client_order_id for o in led.reconcile(FakeBroker())] == ["c1"]  # unresolved
    clock.t += UNKNOWN_GRACE + dt.timedelta(minutes=1)
    assert led.reconcile(FakeBroker()) == []
    assert led.orders()["c1"].state == "NOT_FOUND"


def test_lookup_failure_fails_closed(tmp_path) -> None:
    led, _ = _ledger(tmp_path)
    led.reserve("c1", "WB", "BUY", 100, 6.55)
    led.mark("c1", "SUBMITTED")
    assert len(led.reconcile(FakeBroker(fail=True))) == 1
    assert led.orders()["c1"].state == "SUBMITTED"


def test_torn_last_line_is_ignored(tmp_path) -> None:
    led, _ = _ledger(tmp_path)
    led.reserve("c1", "WB", "BUY", 100, 6.55)
    with led.path.open("a", encoding="utf-8") as fh:
        fh.write('{"cid": "c1", "sta')  # process killed mid-write
    assert led.orders()["c1"].state == "RESERVED"
    led.mark("c1", "NOT_SENT")  # the next event after the tear survives
    assert led.orders()["c1"].state == "NOT_SENT"
