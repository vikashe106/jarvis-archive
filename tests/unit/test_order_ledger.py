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


def test_crash_after_reserve_before_send_is_not_sent(tmp_path) -> None:
    led, _ = _ledger(tmp_path)
    led.reserve("c1", "WB", "BUY", 100, 6.55)
    assert led.reconcile(FakeBroker()) == []
    assert led.orders()["c1"].state == "NOT_SENT"
    assert led.pending("BUY") == []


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
