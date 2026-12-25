"""GPT agents in Ask JARVIS (scripts/web_features.CodexRunner) and chats that
switch between Claude and GPT. No process starts: Popen and runners are faked.
"""

from __future__ import annotations

import importlib.util
import io
import json
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _wf():
    spec = importlib.util.spec_from_file_location("web_features", REPO / "scripts/web_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wait(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


class FakeProc:
    def __init__(self, lines, code=0):
        self.stdout = io.StringIO("".join(json.dumps(x) + "\n" if isinstance(x, dict) else x
                                          for x in lines))
        self.pid, self.code = 4242, code

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        pass


def _run(wf, monkeypatch, lines, code=0, session=None, model="gpt-6.3-astra"):
    seen = {}

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        return FakeProc(lines, code)

    monkeypatch.setattr(wf, "codex_executable", lambda: "codex.exe")
    monkeypatch.setattr(wf, "codex_rate_limits", lambda t: None)
    monkeypatch.setattr(wf.subprocess, "Popen", popen)
    return list(wf.CodexRunner().stream("hello", session, model=model)), seen["cmd"]


def test_codex_events_become_chat_events(monkeypatch):
    wf = _wf()
    events, cmd = _run(wf, monkeypatch, [
        {"type": "thread.started", "thread_id": "t-1"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "Checking."}},
        {"type": "item.started", "item": {"type": "command_execution",
                                          "command": "\"powershell.exe\" -Command 'git status'"}},
        {"type": "item.started", "item": {"type": "mcp_tool_call", "server": "jarvis",
                                          "tool": "status"}},
        {"type": "item.completed", "item": {"type": "file_change",
                                            "changes": [{"path": "C:/x/scripts/web/app.js"}]}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "Done.\nSUGGEST: ok"}},
        {"type": "turn.completed", "usage": {"input_tokens": 5}},
    ])
    assert events[0] == {"type": "session", "session_id": "t-1", "model": "gpt-6.3-astra"}
    tools = [e["name"] for e in events if e["type"] == "tool"]
    assert tools == ["shell: git status", "mcp__jarvis__status", "edit: app.js"]
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert text == "Checking.\n\nDone.\nSUGGEST: ok"
    assert events[-1]["type"] == "done" and events[-1]["error"] is False
    # a new thread: the JARVIS rules open the message; add-ons and apps are off
    assert cmd[1] == "exec" and "<jarvis-rules>" in cmd[-1] and cmd[-1].endswith("hello")
    assert "--ignore-user-config" in cmd and cmd[cmd.index("--disable") + 1] == "apps"
    assert 'sandbox_mode="workspace-write"' in cmd
    assert "danger-full-access" not in " ".join(cmd)


def test_resume_sends_only_the_message(monkeypatch):
    wf = _wf()
    _, cmd = _run(wf, monkeypatch, [{"type": "turn.completed"}], session="t-9")
    assert cmd[1:3] == ["exec", "resume"] and cmd[-2:] == ["t-9", "hello"]


def test_a_refused_model_is_explained(monkeypatch):
    wf = _wf()
    api = json.dumps({"type": "error", "status": 400, "error": {
        "message": "The 'gpt-x' model is not supported when using Codex with a ChatGPT account."}})
    events, _ = _run(wf, monkeypatch, [{"type": "thread.started", "thread_id": "t"},
                                       {"type": "turn.failed", "error": {"message": api}}])
    err = next(e for e in events if e["type"] == "error")
    assert "does not include this model" in err["text"]
    assert events[-1] == {"type": "done", "session_id": "t", "cost": None, "error": True}


def test_no_result_reports_the_stray_output(monkeypatch):
    wf = _wf()
    events, _ = _run(wf, monkeypatch, ["Error: not logged in\n"], code=1)
    assert "exit code 1" in events[-1]["text"] and "not logged in" in events[-1]["text"]


def test_rate_limits_are_read_from_the_session_log(tmp_path, monkeypatch):
    wf = _wf()
    day = tmp_path / "2026" / "12" / "13"
    day.mkdir(parents=True)
    rec = {"payload": {"rate_limits": {"primary": {"used_percent": 14.0, "resets_at": 4102444800},
                                       "secondary": {"used_percent": 30.0, "resets_at": 4102444800}}}}
    (day / "rollout-2026-12-13T23-10-23-abc-1.jsonl").write_text(
        '{"x": 1}\n' + json.dumps(rec) + "\n", encoding="utf-8")
    monkeypatch.setattr(wf, "CODEX_SESSIONS", tmp_path)
    limits = wf.codex_rate_limits("abc-1")
    assert limits["primary"]["used_percent"] == 14.0
    usage = wf.UsageTracker(tmp_path / "usage.json", statusline=tmp_path / "none.json")
    usage.record_codex(limits)
    snap = usage.snapshot()
    assert snap["gpt_five_hour"]["pct"] == 14.0 and snap["gpt_weekly"]["pct"] == 30.0


class Fake:
    """A runner for either provider: records what it was asked."""

    def __init__(self, prefix):
        self.prefix, self.calls, self.n = prefix, [], 0
        self.release = threading.Event()
        self.release.set()

    def stream(self, message, session_id, model=None):
        self.calls.append((message, session_id, model))
        self.n += 1
        sid = session_id or f"{self.prefix}-{self.n}"
        yield {"type": "session", "session_id": sid, "model": model or "claude-opus-5-5"}
        yield {"type": "text", "text": f"{self.prefix} says hi"}
        yield {"type": "done", "session_id": sid, "cost": None, "error": False}

    def stop(self):
        return True


def test_a_chat_switches_between_claude_and_gpt(tmp_path):
    wf = _wf()
    store = wf.ChatStore(tmp_path / "chat")
    claude, codex = Fake("claude"), Fake("codex")
    mgr = wf.AgentManager(store, lambda: claude, 3, codex_factory=lambda: codex)
    a = mgr.send("first question", model="claude-opus-5-5")["agent"]
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    chat_id = mgr.events(a["id"])["session_id"]
    assert chat_id == "claude-1"

    mgr.send("now you, GPT", agent_id=a["id"], model="gpt-6.3-astra")
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    msg, resume, model = codex.calls[0]
    assert resume is None and model == "gpt-6.3-astra"
    assert "<earlier-conversation" in msg and "first question" in msg and "claude says hi" in msg
    assert msg.endswith("now you, GPT")
    state = mgr.events(a["id"])
    assert state["session_id"] == chat_id and state["provider"] == "codex"

    mgr.send("back to Claude", agent_id=a["id"], model="claude-opus-5-5")
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    assert claude.calls[-1][:2] == ("back to Claude", "claude-1")  # resumed, no handoff

    saved = store.get(chat_id)
    assert saved["threads"] == {"claude": "claude-1", "codex": "codex-1"}
    assert [m.get("model") for m in saved["messages"] if m["role"] == "assistant"] == \
        ["Opus 5.5", "GPT-6.3-Astra", "Opus 5.5"]

    # reopened from History after a restart: GPT resumes its own thread
    mgr2 = wf.AgentManager(store, lambda: claude, 3, codex_factory=lambda: codex)
    mgr2.send("again GPT", session_id=chat_id, model="gpt-6.3-astra")
    assert _wait(lambda: len(codex.calls) == 2 and mgr2.list()["working"] == 0)
    assert codex.calls[-1][:2] == ("again GPT", "codex-1")


def test_models_offered_and_fable_left_out():
    wf = _wf()
    ids = {m["id"] for m in wf.CHAT_MODELS}
    assert {"claude-opus-5-5", "gpt-6.3-astra"} <= ids
    assert not any("fable" in i for i in ids)
    assert wf.provider_of("gpt-6.3-astra") == "codex" and wf.provider_of("") == "claude"


def test_history_skips_the_usage_file(tmp_path):
    wf = _wf()
    store = wf.ChatStore(tmp_path / "chat")
    store.save_turn("s-1", "hi", "hello", [], None)
    wf.UsageTracker(tmp_path / "chat" / "usage.json", statusline=tmp_path / "x").record(
        {"rateLimitType": "five_hour", "utilization": 0.5})
    assert [c["id"] for c in store.list()] == ["s-1"]


def test_effort_reaches_both_command_lines(monkeypatch):
    wf = _wf()
    cmd = wf.CodexRunner.command("codex.exe", "hi", None, "gpt-6.3-astra", "high")
    assert 'model_reasoning_effort="high"' in cmd
    assert not any("reasoning_effort" in c for c in
                   wf.CodexRunner.command("codex.exe", "hi", None, "gpt-6.3-astra", "bogus"))
    claude = wf.ChatRunner._command("claude.exe", None, "claude-opus-5-5", "max")
    assert claude[claude.index("--effort") + 1] == "max"


class EffortFake(Fake):
    def stream(self, message, session_id, model=None, effort=None):
        self.effort = effort
        yield from super().stream(message, session_id, model)


def test_agent_manager_checks_and_passes_effort(tmp_path):
    wf = _wf()
    store = wf.ChatStore(tmp_path / "chat")
    codex = EffortFake("codex")
    mgr = wf.AgentManager(store, lambda: Fake("claude"), 3, codex_factory=lambda: codex)
    assert "error" in mgr.send("hi", model="gpt-6.3-astra", effort="ludicrous")
    a = mgr.send("hi", model="gpt-6.3-astra", effort="high")["agent"]
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    assert codex.effort == "high" and mgr.events(a["id"])["effort"] == "high"
    # a runner without an effort argument still works when none is chosen
    b = mgr.send("hello", model="claude-opus-5-5")["agent"]
    assert _wait(lambda: mgr.events(b["id"])["status"] == "idle")


def test_events_wait_returns_as_soon_as_text_arrives(tmp_path):
    wf = _wf()
    gate = threading.Event()

    class Slow(Fake):
        def stream(self, message, session_id, model=None):
            yield {"type": "session", "session_id": "s-1", "model": "claude-opus-5-5"}
            gate.wait(5)
            yield {"type": "text", "text": "late"}
            yield {"type": "done", "session_id": "s-1", "cost": None, "error": False}

    mgr = wf.AgentManager(wf.ChatStore(tmp_path / "chat"), lambda: Slow("c"), 3)
    a = mgr.send("hi")["agent"]
    assert _wait(lambda: len(mgr.events(a["id"])["events"]) == 1)
    threading.Timer(0.3, gate.set).start()
    t0 = time.monotonic()
    got = mgr.events(a["id"], since=1, turn=a["turn"], wait=10)
    took = time.monotonic() - t0
    assert [e["type"] for e in got["events"]][:1] == ["text"] and 0.2 < took < 3


def test_a_warmed_process_is_used_by_the_next_new_chat(tmp_path):
    wf = _wf()

    class Warm(Fake):
        made = []

        def __init__(self):
            super().__init__("claude")
            Warm.made.append(self)
            self.warmed = None

        def warm(self, session, model, effort):
            self.warmed = (session, model, effort)
            return True

        def stream(self, message, session_id, model=None, effort=None):
            yield from super().stream(message, session_id, model)

    mgr = wf.AgentManager(wf.ChatStore(tmp_path / "chat"), Warm, 3)
    assert mgr.warm(None, "claude-opus-5-5", "high") == {"warm": True}
    assert mgr.warm(None, "gpt-6.3-astra", "high") == {"warm": False}  # GPT is not warmed
    a = mgr.send("hi", model="claude-opus-5-5", effort="high")["agent"]
    assert _wait(lambda: mgr.events(a["id"])["status"] == "idle")
    assert len(Warm.made) == 1 and Warm.made[0].calls  # the warmed runner took the turn
