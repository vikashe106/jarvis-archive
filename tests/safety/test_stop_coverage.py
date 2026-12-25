"""Read-only scheduler coverage from synthetic account-scoped MCP responses."""

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.portfolio.protection import describe
from scripts.run_scheduler import _agentic_account, _coverage

NOW = dt.datetime(2026, 9, 1, 15, tzinfo=dt.UTC)
MANUAL = "000000001"
AGENTIC = "000000002"
STOP = {
    "id": "s", "symbol": "ABC", "side": "sell", "type": "market", "state": "confirmed",
    "quantity": "1", "cumulative_quantity": "0", "stop_price": "10", "trigger": "stop",
    "session": "regular", "time_in_force": "gtc", "created_at": "2026-09-01T14:00:00Z",
}


class Client:
    def __init__(self):
        self.rows = [{"account_number": MANUAL, "agentic_allowed": False},
                     {"account_number": AGENTIC, "agentic_allowed": True}]
        self.accounts = {"data": {"accounts": self.rows}}
        self.positions = {"data": {"positions": [{"symbol": "ABC", "quantity": "1", "type": "long"}]}}
        self.orders = {"data": {"orders": [STOP]}}
        self.calls = []

    def get_accounts(self):
        return self.accounts

    def get_equity_positions(self, account):
        self.calls.append(("positions", account))
        return self.positions if account == MANUAL else {"positions": []}

    def get_equity_orders(self, account):
        self.calls.append(("orders", account))
        return self.orders if account == MANUAL else {"orders": []}


def test_only_exact_agentic_role_and_both_accounts_monitored():
    client = Client()
    assert _agentic_account(client) == AGENTIC
    report = _coverage(client, NOW)
    assert "****0001 ABC regular-session stop confirmed" in report
    assert "****0002 no positions" in report
    assert MANUAL not in report and AGENTIC not in report
    assert ("positions", MANUAL) in client.calls and ("positions", AGENTIC) in client.calls


@pytest.mark.parametrize("patch", [
    {"deactivated": True}, {"permanently_deactivated": True},
    {"account_number": "****0002"}, {"account_number": "0002"},
    {"agentic_allowed": False}, {"agentic_allowed": "true"}, {"agentic_allowed": None},
])
def test_wrong_or_unknown_role_cannot_select_an_account(patch):
    client = Client()
    client.rows[1].update(patch)
    with pytest.raises(ValueError, match="UNKNOWN"):
        _agentic_account(client)
    assert "****0002 UNKNOWN" in _coverage(client, NOW)
    assert all(account == MANUAL for _, account in client.calls)


def test_duplicate_account_suffix_refuses_before_any_read_of_that_account():
    client = Client()
    client.rows.append({"account_number": "111110002", "agentic_allowed": True})
    with pytest.raises(ValueError):
        _agentic_account(client)
    assert "****0002 UNKNOWN" in _coverage(client, NOW)
    assert all(account == MANUAL for _, account in client.calls)


@pytest.mark.parametrize("field", ["accounts", "orders", "positions"])
@pytest.mark.parametrize("inner", [False, True])
def test_incomplete_page_cannot_confirm_protection(field, inner):
    client = Client()
    envelope = getattr(client, field)
    (envelope["data"] if inner else envelope)["next_cursor"] = "another-page"
    report = _coverage(client, NOW)
    assert "UNKNOWN" in report and "confirmed" not in report
    if field == "accounts":
        assert not client.calls
        with pytest.raises(ValueError):
            _agentic_account(client)


def test_empty_mismatched_account_and_duplicate_positions_are_unknown():
    client = Client()
    client.positions["data"]["positions"].append({"symbol": " abc ", "quantity": "1"})
    report = _coverage(client, NOW)
    assert "****0001 UNKNOWN" in report and "confirmed" not in report
    client.positions = {"account_number": AGENTIC, "data": {"positions": []}}
    assert "****0001 UNKNOWN" in _coverage(client, NOW)


@pytest.mark.parametrize("patch", [
    {"account_number": AGENTIC}, {"quantity": "1.5"}, {"quantity": "2"},
    {"stop_price": "NaN"}, {"stop_price": "0"}, {"state": "pending_cancel"},
    {"type": "limit"}, {"session": None}, {"time_in_force": None},
    {"created_at": "2026-09-02T14:00:00Z"}, {"cumulative_quantity": "0.5"},
    {"executions": [{"quantity": "1"}]},
])
def test_ambiguous_stop_is_unknown(patch):
    assert "UNKNOWN" in describe("ABC", Decimal(1), [{**STOP, **patch}], MANUAL, NOW)


def test_duplicate_order_conflicts_are_checked_before_dropping_terminal_rows():
    for rows in ([STOP, {**STOP, "state": "cancelled"}], [{**STOP, "state": "filled"}, STOP],
                 [STOP, {**STOP, "id": "another"}]):
        assert "UNKNOWN" in describe("ABC", Decimal(1), rows, MANUAL, NOW)
    assert "PARTIAL uncovered 0.5" in describe("ABC", Decimal("1.5"), [STOP, STOP], MANUAL, NOW)


def test_sales_expired_and_cancelled_stops_and_overnight_are_not_coverage():
    for patch in ({"trigger": "immediate", "stop_price": None}, {"state": "cancelled"},
                  {"expires_at": NOW.isoformat()}, {"side": "buy"},
                  {"time_in_force": "gfd", "created_at": "2026-08-31T14:00:00Z"}):
        assert "UNPROTECTED" in describe("ABC", Decimal(1), [{**STOP, **patch}], MANUAL, NOW)
    assert "UNKNOWN" in describe("ABC", Decimal(1), [STOP], MANUAL, NOW.replace(hour=21))


def test_coverage_result_survives_restart_without_disabling_the_monitor(tmp_path):
    from jarvis.research.freshness import monitor_checks
    from jarvis.scheduler.loop import ScheduledJob, Scheduler
    from scripts.run_scheduler import _coverage_report

    client = Client()
    path = tmp_path / "scheduler_state.json"
    job = ScheduledJob("reconcile", 300, lambda: _coverage_report(client, NOW))
    scheduler = Scheduler([job])
    assert job.execute(NOW).ok and job.monitor_clear is True
    client.positions["data"]["positions"][0]["quantity"] = "2"
    for _ in range(6):
        assert job.execute(NOW).ok
    assert job.monitor_clear is False and not job.is_disabled
    assert not scheduler.health(NOW).is_healthy
    scheduler.save_state(path)

    restored = ScheduledJob("reconcile", 300, job.run)
    Scheduler([restored]).load_state(path)
    assert restored.monitor_clear is False and restored.last_success == NOW
    for value in (False, None, "true", 1):
        jobs = {"reconcile": {"last_success": NOW.isoformat(), "monitor_clear": value}}
        check = next(c for c in monitor_checks(jobs, NOW) if c.name == "job reconcile")
        assert not check.ok
    client.orders["data"]["orders"] = []
    assert restored.execute(NOW).ok and restored.monitor_clear is False
    client.orders["data"]["orders"] = [dict(STOP, quantity="2")]
    assert restored.execute(NOW).ok and restored.monitor_clear is True
    assert Scheduler([restored]).health(NOW).is_healthy
