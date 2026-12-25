"""Heartbeats: no false 'overdue' on weekends or right after the open."""

import datetime as dt
import json

from jarvis import heartbeat


def _beat(tmp_path, monkeypatch, job, at):
    monkeypatch.setenv("JARVIS_DATA_ROOT", str(tmp_path))
    d = tmp_path / "paper" / "heartbeats"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{job}.json").write_text(json.dumps({"job": job, "at": at.isoformat(), "ok": True}))


def _row(rows, job):
    return next(r for r in rows if r["job"] == job)


def test_snapshot_not_overdue_on_a_weekend(tmp_path, monkeypatch) -> None:
    _beat(tmp_path, monkeypatch, "paper_snapshot", dt.datetime(2026, 9, 25, 20, 30, tzinfo=dt.UTC))
    sunday = dt.datetime(2026, 9, 27, 23, 50, tzinfo=dt.UTC)
    assert not _row(heartbeat.status(sunday, market_open=False), "paper_snapshot")["overdue"]


def test_grace_right_after_the_open_then_overdue(tmp_path, monkeypatch) -> None:
    _beat(tmp_path, monkeypatch, "paper_trade", dt.datetime(2026, 9, 25, 19, 45, tzinfo=dt.UTC))
    at_0940 = dt.datetime(2026, 9, 28, 13, 40, tzinfo=dt.UTC)   # 09:40 ET
    at_1100 = dt.datetime(2026, 9, 28, 15, 0, tzinfo=dt.UTC)    # 11:00 ET, still no run
    assert not _row(heartbeat.status(at_0940, market_open=True, retired=frozenset()), "paper_trade")["overdue"]
    assert _row(heartbeat.status(at_1100, market_open=True, retired=frozenset()), "paper_trade")["overdue"]


def test_retired_webull_jobs_are_never_overdue(tmp_path, monkeypatch) -> None:
    _beat(tmp_path, monkeypatch, "paper_review", dt.datetime(2026, 12, 4, 21, 20, tzinfo=dt.UTC))
    later = dt.datetime(2026, 12, 15, 23, 50, tzinfo=dt.UTC)
    row = _row(heartbeat.status(later, market_open=False), "paper_review")
    assert row["retired"] and not row["overdue"]
    assert _row(heartbeat.status(later, market_open=False, retired=frozenset()), "paper_review")["overdue"]
