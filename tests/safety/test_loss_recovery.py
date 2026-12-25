"""Replay actual monitor code with isolated files and a synthetic read client."""

import datetime as dt
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from jarvis.core.enums import CircuitBreakerReason
from jarvis.readiness import account_monitor_warnings, loss_reading, readiness_warnings
from jarvis.risk import breakers
from jarvis.risk.breakers import RiskState
from jarvis.risk.loss_limits import MONITORED_ACCOUNT, EquityMarks, LossStatus
from jarvis.scheduler.loop import ACCOUNT_MONITORS, ScheduledJob, Scheduler
from scripts import run_scheduler as runner

FRIDAY = dt.datetime(2026, 12, 11, 20, 57, tzinfo=dt.UTC)
MONDAY = dt.datetime(2026, 12, 14, 14, 32, tzinfo=dt.UTC)
DRAWDOWN = CircuitBreakerReason.DRAWDOWN_LIMIT


@pytest.fixture
def local(tmp_path, monkeypatch):
    live = tmp_path / "live"
    live.mkdir()
    (tmp_path / "real").mkdir()
    ledger = tmp_path / "real/flows.jsonl"
    ledger.write_text("", encoding="utf-8")
    risk = live / "risk_state.json"
    RiskState().save(risk)
    path = live / "equity_marks.json"
    marks = EquityMarks(path, account=MONITORED_ACCOUNT)
    marks.observe(Decimal("100"), FRIDAY)
    marks.basis_at = FRIDAY
    assert marks.save()
    box = SimpleNamespace(value="80", now=MONDAY, pending="0", root=tmp_path, risk=risk,
                          path=path, ledger=ledger, scheduler=live / "scheduler_state.json")

    class Fake:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get_accounts(self):
            return {"accounts": [{"account_number": "000000002", "agentic_allowed": True}]}

        def get_portfolio(self, account):
            return {"data": {"account_number": account, "total_value": box.value,
                             "pending_deposits": box.pending, "currency": "USD"}}

    monkeypatch.setattr(runner, "RobinhoodOAuthClient", object)
    monkeypatch.setattr(runner, "RobinhoodMcpClient", lambda *a, **kw: Fake())
    monkeypatch.setattr(runner, "STATE", box.scheduler)
    monkeypatch.setattr(runner, "EQUITY_MARKS", path)
    monkeypatch.setattr(runner, "DEFAULT_STATE_PATH", risk)
    monkeypatch.setattr(breakers, "DEFAULT_STATE_PATH", risk)
    monkeypatch.setattr("jarvis.providers.broker.adapter.utc_now", lambda: box.now)
    monkeypatch.setattr(runner, "utc_now", lambda: box.now)
    jobs = {name: {"last_success": MONDAY.isoformat(), "monitor_clear": True,
                   "disabled_reason": ""} for name in ACCOUNT_MONITORS}
    box.scheduler.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    return box


@pytest.mark.parametrize("value", ["80", "0"])
def test_overnight_loss_persists_with_its_original_evidence(local, value):
    local.value = value
    assert not runner.make_loss_limit_job().run().clear
    state = RiskState.load_default()
    assert {trip.reason for trip in state.active_trips(MONDAY)} == {
        DRAWDOWN, CircuitBreakerReason.DAILY_LOSS_LIMIT, CircuitBreakerReason.WEEKLY_LOSS_LIMIT,
    }
    trip = next(t for t in state.trips if t.reason is DRAWDOWN)
    assert trip.tripped_at == MONDAY and MONITORED_ACCOUNT in trip.detail
    assert "peak 100 at 2026-12-11" in trip.detail and "000000002" not in trip.detail
    assert account_monitor_warnings(local.root, MONDAY)
    status, summary = loss_reading(local.root, MONDAY)
    assert status is LossStatus.BREACHED
    if value == "0":
        assert "drawdown -100.00%" in summary
    assert state.reset(DRAWDOWN, actor="operator") == 1
    state.save(local.risk)
    restored = RiskState.load_default()
    assert restored.cleared_trips[-1].trip == trip
    assert not restored.is_tripped(DRAWDOWN, MONDAY)
    assert restored.new_risk_blocked(MONDAY)


@pytest.mark.parametrize("damage", [
    None, "bad JSON", "{}", "[]", {"peak": "NaN"}, {"peak": "90"}, {"peak": "0"},
    {"account": "other"}, {"observed_at": "2026-12-14T14:33:00+00:00"},
    {"observed_at": "2026-12-11T20:58:00"}, {"session_date": "2026-11-01"},
    {"peak_at": None}, {"week_start": None}, {"basis_at": None},
])
def test_monitor_never_reseeds_bad_history(local, damage):
    if damage is None:
        local.path.unlink()
    elif isinstance(damage, str):
        local.path.write_text(damage, encoding="utf-8")
    else:
        raw = json.loads(local.path.read_bytes())
        local.path.write_text(json.dumps({**raw, **damage}), encoding="utf-8")
    before = local.path.read_bytes() if local.path.exists() else None
    assert not runner.make_loss_limit_job().run().clear
    assert (local.path.read_bytes() if local.path.exists() else None) == before
    assert not RiskState.load_default().trips
    warnings = " ".join(readiness_warnings(local.root, MONDAY))
    assert "Current loss UNKNOWN" in warnings and "recovery has not been verified" in warnings


@pytest.mark.parametrize("kind,amount", [("withdrawal", -20), ("deposit", 20)])
def test_transfer_neither_creates_a_loss_nor_conceals_one(local, kind, amount):
    local.value = str(100 + amount)
    event = {"ts": MONDAY.isoformat(), "account": MONITORED_ACCOUNT,
             "kind": kind, "amount": amount, "id": "fixture", "approx": True}
    local.ledger.write_text(json.dumps(event), encoding="utf-8")
    (local.ledger.parent / "flows_overrides.json").write_text('{"fixture":"ignore"}', encoding="utf-8")
    before = local.path.read_bytes()
    result = runner.make_loss_limit_job().run()
    assert not result.clear and "transfer" in result.detail
    assert local.path.read_bytes() == before
    assert not RiskState.load_default().trips
    assert account_monitor_warnings(local.root, MONDAY)


def test_verification_requires_current_session_and_an_intact_flow_log(local):
    local.value = "99"
    assert loss_reading(local.root, MONDAY)[0] is LossStatus.UNKNOWN
    assert runner.make_loss_limit_job().run().clear
    assert not account_monitor_warnings(local.root, MONDAY)
    status, detail = loss_reading(local.root, MONDAY)
    assert status is LossStatus.WITHIN_LIMITS and "drawdown -1.00%" in detail
    assert loss_reading(local.root, MONDAY + dt.timedelta(minutes=16))[0] is LossStatus.UNKNOWN
    local.ledger.write_text("invalid record", encoding="utf-8")
    assert account_monitor_warnings(local.root, MONDAY)


def test_write_failure_cannot_suppress_an_observed_trip(local, monkeypatch):
    monkeypatch.setattr(EquityMarks, "save", lambda self: False)
    job = runner.make_loss_limit_job()
    assert not job.execute(MONDAY).ok and job.monitor_clear is None
    assert RiskState.load_default().is_tripped(DRAWDOWN, MONDAY)


def test_missing_equity_does_not_record_a_breach_or_mark_success(local):
    local.value = None
    assert not runner.make_loss_limit_job().execute(MONDAY).ok
    assert not RiskState.load_default().trips


def test_pending_deposit_and_monitor_gap_are_inconclusive(local):
    local.pending = "25"
    assert not runner.make_loss_limit_job().run().clear
    local.pending = "0"
    local.now += dt.timedelta(hours=1)
    assert not runner.make_loss_limit_job().run().clear
    assert not RiskState.load_default().trips


def test_scheduler_exit_codes_and_no_automatic_reactivation(local, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run_scheduler.py", "--once"])
    monkeypatch.setattr(runner, "build", lambda: Scheduler([
        ScheduledJob(name, 300, lambda: pytest.fail("disabled monitor ran")) for name in ACCOUNT_MONITORS
    ]))
    local.scheduler.write_text("bad", encoding="utf-8")
    assert runner.main() == 2
    assert local.scheduler.read_text(encoding="utf-8") == "bad"
    payload = {"jobs": {name: {"disabled_reason": "offline"} for name in ACCOUNT_MONITORS}}
    local.scheduler.write_text(json.dumps(payload), encoding="utf-8")
    assert runner.main() == 1
    monkeypatch.setattr(Scheduler, "save_state", lambda self, path: False)
    assert runner.main() == 2


def test_monitor_failure_detail_is_sanitized():
    def fail():
        raise RuntimeError("untrusted text")

    job = ScheduledJob("loss_limits", 300, fail, max_consecutive_failures=1)
    result = job.execute(MONDAY)
    assert not result.ok and "RuntimeError" in result.detail
    assert "untrusted text" not in result.detail + job.disabled_reason
