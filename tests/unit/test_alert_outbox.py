"""Local delivery queue: stable ids, receipts, bounded retries, crash uncertainty."""

import json
import sqlite3

from jarvis.alerting.outbox import Outbox, RecordingSink
from jarvis.apex.notify import NotifyResult


def test_stable_id_enqueued_once_and_recorded_locally(tmp_path):
    box = Outbox(tmp_path / "outbox.sqlite3")
    assert box.enqueue("evt-1", "JARVIS catalyst", "AAA 8-K 4.02")
    assert not box.enqueue("evt-1", "JARVIS catalyst", "AAA 8-K 4.02")
    sink = RecordingSink(tmp_path / "sink.jsonl")
    assert box.deliver(sink)["sent"] == 1
    assert box.deliver(sink)["sent"] == 0  # never resent
    lines = (tmp_path / "sink.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["body"] == "AAA 8-K 4.02"
    (receipt,) = box.receipts()
    assert receipt["state"] == "SENT" and receipt["attempts"] == 1


def test_definite_failure_retries_then_fails_bounded(tmp_path):
    box = Outbox(tmp_path / "o.sqlite3", max_attempts=2)
    box.enqueue("evt-2", "t", "b")
    calls = []

    def refuse(title, body):
        calls.append(title)
        return NotifyResult("ntfy", False, "not configured")

    assert box.deliver(refuse)["retry"] == 1
    assert box.deliver(refuse)["failed"] == 1
    assert box.deliver(refuse) == dict(sent=0, retry=0, failed=0, unknown=0, recovered=0)
    assert len(calls) == 2 and box.receipts()[0]["state"] == "FAILED"


def test_exception_is_unknown_and_never_resent(tmp_path):
    box = Outbox(tmp_path / "o.sqlite3")
    box.enqueue("evt-3", "t", "b")
    calls = []

    def timeout(title, body):
        calls.append(title)
        raise TimeoutError("request may have reached the server")

    assert box.deliver(timeout)["unknown"] == 1
    box.deliver(timeout)
    assert len(calls) == 1
    receipt = box.receipts()[0]
    assert receipt["state"] == "UNKNOWN" and "TimeoutError" in receipt["receipt"]


def test_crash_after_sending_commit_becomes_unknown(tmp_path):
    path = tmp_path / "o.sqlite3"
    box = Outbox(path)
    box.enqueue("evt-4", "t", "b")
    with sqlite3.connect(path) as db:  # simulate a process killed mid-send
        db.execute("UPDATE outbox SET state='SENDING', attempts=1 WHERE id='evt-4'")
    sink = RecordingSink(tmp_path / "sink.jsonl")
    assert box.deliver(sink)["recovered"] == 1
    assert not (tmp_path / "sink.jsonl").exists()
    assert box.receipts()[0]["state"] == "UNKNOWN"


def test_notify_sink_separates_definite_from_ambiguous(monkeypatch):
    import pytest

    from jarvis.apex import notify

    def results(*details, sent=False):
        return lambda *a, **kw: [NotifyResult(f"c{i}", sent, d) for i, d in enumerate(details)]

    monkeypatch.setattr(notify, "send_all", results("HTTP 200", "x not set", sent=True))
    assert notify.outbox_sink("t", "lead\n\nbody").sent is True
    monkeypatch.setattr(notify, "send_all", results("X not set", "URLError"))
    assert notify.outbox_sink("t", "b").sent is False
    monkeypatch.setattr(notify, "send_all", results("TimeoutError", "Y not set"))
    with pytest.raises(RuntimeError):
        notify.outbox_sink("t", "b")


def test_catalyst_job_retries_failed_push_without_duplicating(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from jarvis.apex import notify
    from jarvis.research import context as ctx
    from scripts import run_scheduler

    event = SimpleNamespace(id="acc-1", symbol="AAA", kind="filing:8-K:4.02", title="SYNTHETIC",
                            time="2026-01-05T23:00:00+00:00", first_seen="2026-01-06T01:00:00+00:00",
                            source="synthetic fixture", materiality="high")
    batches = [[event], [], []]
    monkeypatch.setattr(run_scheduler, "REPO", tmp_path)
    monkeypatch.setattr(run_scheduler, "get_settings", lambda: None)
    monkeypatch.setattr(run_scheduler, "configured_channels", lambda: ["ntfy"])
    import jarvis.datalayer
    monkeypatch.setattr(jarvis.datalayer, "DataLayer", lambda *a: SimpleNamespace(stack=None))
    monkeypatch.setattr(ctx, "watchlist", lambda _: ["AAA"])
    monkeypatch.setattr(ctx, "macro_panel", lambda _: [])
    monkeypatch.setattr(ctx, "collect", lambda *a, health, **kw: (
        health.update(sec_ok=True), (None, batches.pop(0)))[1])
    pushes = []

    def flaky(title, body, summary=None):
        pushes.append(title)
        ok = len(pushes) > 1
        return [NotifyResult("ntfy", ok, "HTTP 200" if ok else "URLError")]

    monkeypatch.setattr(notify, "send_all", flaky)
    job = run_scheduler.make_catalyst_job()
    assert "retry=1" in job.run()   # definite failure: kept for the next run
    assert "sent=1" in job.run()    # delivered once on retry
    assert "alerts" not in job.run()
    assert pushes == ["JARVIS catalyst", "JARVIS catalyst"]
