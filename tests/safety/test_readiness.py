"""Offline regressions for the shared risk state and operator warnings."""

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from jarvis.cli.main import _print_sized_book
from jarvis.core.clock import ET
from jarvis.core.enums import CircuitBreakerReason
from jarvis.paths import data_root
from jarvis.readiness import readiness_warnings
from jarvis.research.freshness import monitor_checks
from jarvis.risk import breakers
from jarvis.risk.breakers import RiskState, state_write_lock


def test_default_tracks_shared_root_and_requires_positive_state(tmp_path, monkeypatch):
    assert data_root() / "live/risk_state.json" == breakers.DEFAULT_STATE_PATH
    path = tmp_path / "risk_state.json"
    monkeypatch.setattr(breakers, "DEFAULT_STATE_PATH", path)
    assert RiskState.load_default().new_risk_blocked()
    path.write_text("{}", encoding="utf-8")
    assert RiskState.load_default().new_risk_blocked()
    RiskState().save(path)
    assert not RiskState.load_default().new_risk_blocked()


def test_concurrent_halt_and_trip_survive(tmp_path):
    path = tmp_path / "risk_state.json"
    RiskState().save(path)

    def writer(operation):
        with state_write_lock(path):
            state = RiskState.load(path)
            operation(state)
            state.save(path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(writer, [lambda s: s.halt("fixture"),
                               lambda s: s.trip(CircuitBreakerReason.DRAWDOWN_LIMIT)]))
    state = RiskState.load(path)
    assert state.manual_halt and state.is_tripped(CircuitBreakerReason.DRAWDOWN_LIMIT)


def test_weekend_does_not_age_monitors_but_disabled_always_warns():
    friday = dt.datetime(2026, 12, 11, 15, 55, tzinfo=ET)
    jobs = {n: {"last_success": friday.isoformat(), "monitor_clear": True}
            for n in ("reconcile", "loss_limits", "position_monitor")}
    before = dt.datetime(2026, 12, 14, 9, 35, tzinfo=ET)
    assert all(c.ok for c in monitor_checks(jobs, before))
    assert not any(c.ok for c in monitor_checks(jobs, before + dt.timedelta(minutes=11)))
    jobs["reconcile"]["disabled_reason"] = "internal detail"
    jobs["position_monitor"]["last_success"] = (before + dt.timedelta(minutes=1)).isoformat()
    assert {c.name for c in monitor_checks(jobs, before) if not c.ok} == {
        "job reconcile", "job position_monitor",
    }


def test_dashboard_explains_simultaneous_blockers_without_raw_errors(tmp_path):
    now = dt.datetime(2026, 12, 14, 12, tzinfo=ET)
    live = tmp_path / "live"
    live.mkdir()
    jobs = {"reconcile": {"disabled_reason": "private diagnostic"}}
    (live / "scheduler_state.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    state = RiskState()
    state.trip(CircuitBreakerReason.DRAWDOWN_LIMIT, now=now)
    state.save(live / "risk_state.json")
    result = " ".join(readiness_warnings(tmp_path, now))
    assert "drawdown" in result and "both catalyst" in result
    assert "11.9" in result and "15" in result and "zero costs" in result
    assert "DISABLED" in result and "private diagnostic" not in result
    assert "A35" in result


@pytest.mark.parametrize("price", [110, 0, None, float("nan")])
def test_sizing_does_not_claim_approval_for_infeasible_or_unknown_prices(price, capsys):
    _print_sized_book([SimpleNamespace(symbol="UNIT", conviction=0.78)],
                      {"UNIT": 0.40}, {"UNIT": price}, capital=2000, top=1)
    result = capsys.readouterr().out
    assert "Infeasible as sized" in result
    assert "within the hard envelope" not in result
    if price == 110:
        assert "$43.95 exceeds $20.00" in result
        assert "Whole shares under target and limits: 0" in result
