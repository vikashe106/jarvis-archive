"""The flow and volatility jobs date their output by the last completed session.

The first scheduled run was a weekend catch-up on Sunday 2026-12-13. It asked
FINRA and Cboe for Sunday's files, which are never published, so every source
failed. A catch-up run must ask for the last session instead.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.research import flow, universe, vol_snapshot
from scripts import run_scheduler

SUNDAY = dt.datetime(2026, 12, 13, 7, 38, tzinfo=dt.UTC)          # 02:38 ET Sunday
FRIDAY = dt.date(2026, 12, 11)


@pytest.fixture
def seen(monkeypatch, tmp_path):
    days: dict[str, dt.date] = {}
    monkeypatch.setattr(run_scheduler, "REPO", tmp_path)
    monkeypatch.setattr(run_scheduler, "utc_now", lambda: SUNDAY)
    monkeypatch.setattr(universe, "research_universe", lambda data, limit=None: ["SPY"])

    def backfill(root, day, sessions, http):
        days["backfill"] = day
        return 0

    def collect(root, day, **kwargs):
        days["flow"] = day
        return {"ok": ["finra_short"], "failed": {}, "finra_symbols": 1, "options_names": 0}

    def snapshot(store, out_dir, symbols, day):
        days["volatility"] = day
        return {"names": 1, "missing": 0, "vol_shift_over_1_5": 0}

    monkeypatch.setattr(flow, "backfill_finra", backfill)
    monkeypatch.setattr(flow, "collect_daily", collect)
    monkeypatch.setattr(vol_snapshot, "write_snapshot", snapshot)
    return days


def test_weekend_catch_up_asks_for_fridays_files(seen) -> None:
    note = run_scheduler.make_flow_job().run()
    assert seen["flow"] == FRIDAY and seen["backfill"] == FRIDAY
    assert str(FRIDAY) in note


def test_volatility_snapshot_is_named_for_the_bars_session(seen) -> None:
    run_scheduler.make_volatility_job().run()
    assert seen["volatility"] == FRIDAY
