import datetime as dt
import json
import sqlite3

import pytest

from jarvis.research import daily_signals as daily

# Tuesday Dec 15 at 8 pm Eastern.
DUE = dt.datetime(2026, 12, 16, 1, tzinfo=dt.UTC)


def test_close_buffer_weekend_and_dst():
    assert daily.target(DUE - dt.timedelta(seconds=1)) == dt.date(2026, 12, 14)
    assert daily.target(DUE) == dt.date(2026, 12, 15)
    assert daily.target(dt.datetime(2026, 12, 20, tzinfo=dt.UTC)) == dt.date(2026, 12, 18)
    assert daily.target(dt.datetime(2026, 6, 17, tzinfo=dt.UTC)) == dt.date(2026, 6, 16)


def test_catch_up_once_retries_missing_and_ignores_saved_only(tmp_path, monkeypatch):
    root = tmp_path / "paper/catalyst"
    root.mkdir(parents=True)
    (root / "experiment.json").write_text(json.dumps(dict(hypothesis="h", start="t")))
    job = daily.DailySignals(tmp_path)
    calls = []

    def save(db, study, repo, now, source):
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS outcome_reports(study, model, as_of, report)")
            report = dict(source=source, study=study, as_of=now.isoformat(),
                          horizons={"assigned": {"1": {"missing_stock": int(len(calls) == 1)}}})
            db.execute("INSERT INTO outcome_reports VALUES(?,?,?,?)",
                       (study, daily.MODEL, now.isoformat(), json.dumps(report)))

    monkeypatch.setattr(daily, "track", save)
    monkeypatch.setattr(daily, "replay", lambda *args: calls.append(1))
    job.tick(DUE - dt.timedelta(minutes=10))
    assert not calls
    job.tick(DUE)
    assert job.view(DUE)["status"] == "incomplete"
    later = DUE + dt.timedelta(minutes=30)
    job.tick(later)
    assert job.view(later)["status"] == "current"
    restarted = daily.DailySignals(tmp_path)
    restarted.tick(later)
    assert len(calls) == 2
    tomorrow = DUE + dt.timedelta(days=1)
    with sqlite3.connect(job.path) as db:
        save(db, "h/t", None, tomorrow, "Saved only")
    assert job.view(tomorrow)["status"] == "stale"
    job.tick(tomorrow)
    assert len(calls) == 3
    assert job.view(tomorrow)["status"] == "current"
    assert job.view(DUE)["status"] == "unavailable"


def test_failure_without_report_is_visible(tmp_path, monkeypatch):
    job = daily.DailySignals(tmp_path)
    assert job.view(DUE)["status"] == "unavailable"
    monkeypatch.setattr(daily, "study_id", lambda _: "study")

    def broken(*args):
        raise ValueError("bad input")

    monkeypatch.setattr(daily, "replay", broken)
    with pytest.raises(ValueError):
        job.tick(DUE)
    assert not job.running
    assert job.view(DUE)["status"] == "waiting"
