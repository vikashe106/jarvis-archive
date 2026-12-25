"""Several Ask JARVIS agents working at once (scripts/web_features.AgentManager).

A fake runner stands in for Claude Code: no process is started. Each fake turn
waits on an Event, so a test controls when a turn finishes.
"""

from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _wf():
    spec = importlib.util.spec_from_file_location("web_features", REPO / "scripts/web_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeRunner:
    count = 0

    def __init__(self):
        FakeRunner.count += 1
        self.sid = f"sess-{FakeRunner.count}"
        self.release = threading.Event()
        self.stopped = False
        self.seen = []

    def stream(self, message, session_id, model=None):
        self.seen.append((message, session_id))
        self.model = model
        yield {"type": "session", "session_id": session_id or self.sid,
               "model": model or "default-model"}
        yield {"type": "text", "text": f"echo {message}"}
        if message == "suggest":
            yield {"type": "usage", "info": {"rateLimitType": "five_hour", "utilization": 0.42,
                                             "resetsAt": 4102444800, "status": "allowed"}}
            yield {"type": "text", "text": "\n\nSUGGEST: Yes, commit it"}
        self.release.wait(5)
        if self.stopped:
            yield {"type": "error", "text": "Stopped."}
            return
        if message == "fail":
            yield {"type": "error", "text": "boom"}
        yield {"type": "done", "session_id": session_id or self.sid, "cost": 0.01,
               "error": message == "fail"}

    def stop(self):
        self.stopped = True
        self.release.set()
        return True


def _wait(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _manager(tmp_path, max_parallel=3):
    wf = _wf()
    store = wf.ChatStore(tmp_path / "chat")
    runners = []

    def factory():
        r = FakeRunner()
        runners.append(r)
        return r

    return wf.AgentManager(store, factory, max_parallel), store, runners


def test_two_agents_work_at_the_same_time(tmp_path):
    mgr, _, runners = _manager(tmp_path)
    a = mgr.send("first")["agent"]
    b = mgr.send("second")["agent"]
    assert a["id"] != b["id"]
    listed = mgr.list()
    assert listed["working"] == 2
    assert {x["status"] for x in listed["agents"]} == {"working"}
    for r in runners:
        r.release.set()
    assert _wait(lambda: mgr.list()["working"] == 0)


def test_events_stream_and_turn_is_saved_to_history(tmp_path):
    mgr, store, runners = _manager(tmp_path)
    a = mgr.send("hello")["agent"]
    assert _wait(lambda: mgr.events(a["id"])["next"] >= 2)
    first = mgr.events(a["id"], 0)
    assert [e["type"] for e in first["events"]] == ["session", "text"]
    runners[0].release.set()
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    rest = mgr.events(a["id"], first["next"])
    assert [e["type"] for e in rest["events"]] == ["done"]
    saved = store.get(runners[0].sid)
    assert saved["messages"][-1]["text"] == "echo hello"
    assert mgr.events(a["id"])["session_id"] == runners[0].sid


def test_a_follow_up_resumes_the_same_session(tmp_path):
    mgr, _, runners = _manager(tmp_path)
    a = mgr.send("one")["agent"]
    runners[0].release.set()
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    runners[0].release.clear()
    again = mgr.send("two", agent_id=a["id"])["agent"]
    assert again["id"] == a["id"] and again["turn"] == 2
    assert runners[0].seen[-1] == ("two", runners[0].sid)
    # a stale turn number restarts the event index for the new turn
    assert mgr.events(a["id"], since=99, turn=1)["events"][0]["type"] == "session"
    runners[0].release.set()


def test_one_turn_at_a_time_per_agent(tmp_path):
    mgr, _, runners = _manager(tmp_path)
    a = mgr.send("busy")["agent"]
    again = mgr.send("more", agent_id=a["id"])
    assert "still working" in again["error"]
    runners[0].release.set()


def test_the_parallel_limit_is_enforced(tmp_path):
    mgr, _, runners = _manager(tmp_path, max_parallel=2)
    mgr.send("a")
    mgr.send("b")
    third = mgr.send("c")
    assert "already working" in third["error"]
    assert len(runners) == 2
    for r in runners:
        r.release.set()


def test_stop_ends_the_turn_and_frees_the_agent(tmp_path):
    mgr, _, _ = _manager(tmp_path)
    a = mgr.send("long job")["agent"]
    assert mgr.stop(a["id"])["stopped"] is True
    assert _wait(lambda: mgr.events(a["id"])["status"] == "error")
    assert mgr.dismiss(a["id"])["dismissed"] is True
    assert mgr.list()["agents"] == []


def test_a_working_agent_cannot_be_dismissed(tmp_path):
    mgr, _, runners = _manager(tmp_path)
    a = mgr.send("x")["agent"]
    assert mgr.dismiss(a["id"])["dismissed"] is False
    runners[0].release.set()


def test_an_error_turn_is_marked_and_saved(tmp_path):
    mgr, store, runners = _manager(tmp_path)
    a = mgr.send("fail")["agent"]
    runners[0].release.set()
    assert _wait(lambda: mgr.events(a["id"])["status"] == "error")
    assert "boom" in store.get(runners[0].sid)["messages"][-1]["text"]


def test_opening_a_saved_chat_reuses_its_agent(tmp_path):
    mgr, _, runners = _manager(tmp_path)
    a = mgr.send("start")["agent"]
    runners[0].release.set()
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    b = mgr.send("continue", session_id=runners[0].sid)["agent"]
    assert b["id"] == a["id"]
    runners[0].release.set()


def test_empty_message_is_refused(tmp_path):
    mgr, _, runners = _manager(tmp_path)
    assert "error" in mgr.send("   ")
    assert runners == []


def test_model_choice_reaches_the_runner_and_bad_models_are_refused(tmp_path):
    mgr, _, runners = _manager(tmp_path)
    assert "Unknown model" in mgr.send("x", model="gpt-9")["error"]
    assert runners == []
    a = mgr.send("hi", model="claude-sonnet-5-5")["agent"]
    assert _wait(lambda: mgr.events(a["id"])["model_used"] == "claude-sonnet-5-5")
    assert runners[0].model == "claude-sonnet-5-5"
    runners[0].release.set()
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    runners[0].release.clear()
    mgr.send("again", agent_id=a["id"])  # default model: no --model
    assert _wait(lambda: runners[0].model is None)
    runners[0].release.set()


def test_suggestion_is_split_off_and_usage_recorded(tmp_path):
    wf = _wf()
    store = wf.ChatStore(tmp_path / "chat")
    usage = wf.UsageTracker(tmp_path / "chat" / "usage.json", statusline=tmp_path / "none.json")
    runner = FakeRunner()
    mgr = wf.AgentManager(store, lambda: runner, 3, usage=usage)
    a = mgr.send("suggest")["agent"]
    runner.release.set()
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    state = mgr.events(a["id"])
    assert state["suggestion"] == "Yes, commit it"
    assert state["events"][-1] == {"type": "suggest", "text": "Yes, commit it"}
    assert "usage" not in [e["type"] for e in state["events"]]
    assert "SUGGEST" not in store.get(runner.sid)["messages"][-1]["text"]
    assert "SUGGEST" not in state["preview"]
    snap = usage.snapshot()
    assert snap["five_hour"]["pct"] == 42.0 and snap["five_hour"]["source"] == "claude"


def test_split_suggestion_variants():
    wf = _wf()
    assert wf.split_suggestion("Done.\n\nSUGGEST: Run the tests") == ("Done.", "Run the tests")
    assert wf.split_suggestion("Done.\n`SUGGEST: \"ok go\"`\n") == ("Done.", "ok go")
    assert wf.split_suggestion("No suggestion here") == ("No suggestion here", "")


def test_usage_windows_rollover_and_status_line(tmp_path):
    import json as _json
    wf = _wf()
    sl = tmp_path / "sl.json"
    usage = wf.UsageTracker(tmp_path / "usage.json", statusline=sl)
    usage.record({"rateLimitType": "seven_day", "utilization": 0.3, "resetsAt": 4102444800})
    usage.record({"rateLimitType": "seven_day", "status": "allowed", "resetsAt": 4102444800})
    usage.record({"rateLimitType": "five_hour", "utilization": 0.9, "resetsAt": 1})  # expired
    usage.record({"rateLimitType": "nonsense", "utilization": 0.5})
    usage.record("not a dict")
    snap = usage.snapshot()
    assert snap["seven_day"]["pct"] == 30.0  # kept when a later event has no figure
    assert snap["five_hour"]["pct"] == 0.0 and snap["five_hour"]["expired"]
    assert "nonsense" not in snap
    sl.write_text(_json.dumps({"pct": 61, "resets_at": 4102444800, "updated": 9999999999}))
    assert usage.snapshot()["five_hour"] == {"pct": 61, "resets_at": 4102444800,
                                             "updated": 9999999999, "source": "status line"}


def test_event_without_utilization_does_not_hide_status_line(tmp_path):
    # Shape seen from Claude Code on 2026-12-13: no utilization field.
    import json as _json
    wf = _wf()
    sl = tmp_path / "sl.json"
    sl.write_text(_json.dumps({"pct": 60, "resets_at": 4102444800, "updated": 1}))
    usage = wf.UsageTracker(tmp_path / "usage.json", statusline=sl)
    usage.record({"rateLimitType": "five_hour", "status": "allowed", "resetsAt": 4102444800})
    assert usage.snapshot()["five_hour"]["pct"] == 60
