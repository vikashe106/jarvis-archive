"""The web chat reports why a turn failed instead of saving a blank reply.

On 2026-12-13 two chats came back empty: Claude Code was signed out, and its
"Failed to authenticate" message arrived as a finished assistant message plus an
error result, neither of which the runner displayed. No real process is started
here; subprocess.Popen is replaced by a fake that replays recorded output.
"""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _wf():
    spec = importlib.util.spec_from_file_location("web_features", REPO / "scripts/web_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeProc:
    """Replays output. `alive` mimics the kept-open process: poll() is None
    until killed (or, with alive=False, once it has exited with `code`)."""

    def __init__(self, lines, code=0, alive=False):
        self.stdout = iter(lines)
        self.stdin = io.StringIO()
        self._code, self._alive = code, alive

    def poll(self):
        return None if self._alive else self._code

    def wait(self, timeout=None):
        return self._code

    def kill(self):
        self._alive = False


def _run(monkeypatch, lines, code=0, popen_error=None):
    wf = _wf()
    monkeypatch.setattr(wf, "claude_executable", lambda: "claude.exe")

    def fake_popen(*args, **kwargs):
        if popen_error:
            raise popen_error
        return FakeProc(lines, code)

    monkeypatch.setattr(wf.subprocess, "Popen", fake_popen)
    return list(wf.ChatRunner().stream("hi", None))


def _j(obj):
    return json.dumps(obj) + "\n"


AUTH = "Failed to authenticate: OAuth session expired and could not be refreshed"


def test_signed_out_turn_shows_the_error_and_how_to_sign_in(monkeypatch):
    events = _run(monkeypatch, [
        _j({"type": "system", "subtype": "init", "session_id": "s1"}),
        _j({"type": "assistant", "error": "authentication_failed",
            "message": {"content": [{"type": "text", "text": AUTH}]}}),
        _j({"type": "result", "is_error": True, "result": AUTH, "session_id": "s1",
            "total_cost_usd": 0}),
    ], code=1)
    errors = [e["text"] for e in events if e["type"] == "error"]
    assert len(errors) == 1
    assert AUTH in errors[0] and "/login" in errors[0]
    assert events[-1]["type"] == "done" and events[-1]["error"] is True


def test_exit_without_a_result_is_reported_with_its_output(monkeypatch):
    events = _run(monkeypatch, ["Segmentation fault\n", "\n"], code=3)
    assert events[-1]["type"] == "error"
    assert "exit code 3" in events[-1]["text"]
    assert "Segmentation fault" in events[-1]["text"]


def test_a_process_that_cannot_start_is_reported(monkeypatch):
    events = _run(monkeypatch, [], popen_error=OSError("[WinError 1455] paging file"))
    assert len(events) == 1 and events[0]["type"] == "error"
    assert "Could not start Claude Code" in events[0]["text"]


def test_a_normal_turn_has_no_error(monkeypatch):
    events = _run(monkeypatch, [
        _j({"type": "system", "subtype": "init", "session_id": "s1"}),
        _j({"type": "stream_event", "event": {"type": "content_block_delta",
                                              "delta": {"type": "text_delta", "text": "ok"}}}),
        _j({"type": "result", "is_error": False, "result": "ok", "session_id": "s1",
            "total_cost_usd": 0.01}),
    ])
    assert [e["type"] for e in events] == ["session", "text", "done"]


def test_the_runner_is_free_again_after_a_failure(monkeypatch):
    wf = _wf()
    monkeypatch.setattr(wf, "claude_executable", lambda: "claude.exe")
    monkeypatch.setattr(wf.subprocess, "Popen", lambda *a, **k: FakeProc([], code=1))
    runner = wf.ChatRunner()
    list(runner.stream("hi", None))
    assert not runner.busy()


def _turn(sid, text):
    return [_j({"type": "system", "subtype": "init", "session_id": sid}),
            _j({"type": "stream_event", "event": {"type": "content_block_delta",
                                                  "delta": {"type": "text_delta", "text": text}}}),
            _j({"type": "result", "is_error": False, "result": text, "session_id": sid,
                "total_cost_usd": 0})]


def test_the_process_stays_open_for_the_next_message(monkeypatch):
    """One Claude Code process answers both turns: no 4-second restart."""
    wf = _wf()
    monkeypatch.setattr(wf, "claude_executable", lambda: "claude.exe")
    started = []

    def popen(cmd, **kw):
        started.append(cmd)
        return FakeProc([*_turn("s1", "one"), *_turn("s1", "two")], alive=True)

    monkeypatch.setattr(wf.subprocess, "Popen", popen)
    runner = wf.ChatRunner()
    first = list(runner.stream("hi", None, model="claude-opus-5-5"))
    second = list(runner.stream("again", "s1", model="claude-opus-5-5"))
    assert [e["text"] for e in first if e["type"] == "text"] == ["one"]
    assert [e["text"] for e in second if e["type"] == "text"] == ["two"]
    assert len(started) == 1 and "--input-format" in started[0] and "--resume" not in started[0]
    sent = [json.loads(x) for x in runner._proc.stdin.getvalue().splitlines()]
    assert [m["message"]["content"] for m in sent] == ["hi", "again"]
    runner.close()


def test_a_new_model_or_effort_opens_a_new_process(monkeypatch):
    wf = _wf()
    monkeypatch.setattr(wf, "claude_executable", lambda: "claude.exe")
    started = []

    def popen(cmd, **kw):
        started.append(cmd)
        return FakeProc(_turn("s1", "x"), alive=True)

    monkeypatch.setattr(wf.subprocess, "Popen", popen)
    runner = wf.ChatRunner()
    list(runner.stream("hi", None, model="claude-opus-5-5"))
    list(runner.stream("hi", "s1", model="claude-opus-5-5", effort="high"))
    assert len(started) == 2
    assert started[1][started[1].index("--resume") + 1] == "s1"
    assert started[1][started[1].index("--effort") + 1] == "high"
    runner.close()


def test_open_processes_are_capped(monkeypatch):
    wf = _wf()
    monkeypatch.setattr(wf, "claude_executable", lambda: "claude.exe")
    monkeypatch.setattr(wf.subprocess, "Popen", lambda *a, **k: FakeProc([], alive=True))
    runners = [wf.ChatRunner() for _ in range(wf.ChatRunner.MAX_OPEN_PROCESSES + 2)]
    for r in runners:
        assert r.warm(None, "claude-opus-5-5")
    assert sum(r.is_open() for r in runners) == wf.ChatRunner.MAX_OPEN_PROCESSES
    assert runners[-1].is_open() and not runners[0].is_open()  # least recently used went
    for r in runners:
        r.close()
