"""The chat's Open PowerShell button (scripts/web_features.open_terminal).

It opens a fixed, visible PowerShell window in the JARVIS folder and runs
nothing else. Popen is faked: no window opens during tests.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _wf():
    spec = importlib.util.spec_from_file_location("web_features", REPO / "scripts/web_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_opens_a_fixed_powershell_window_and_rate_limits(monkeypatch):
    wf = _wf()
    calls = []
    monkeypatch.setattr(wf.os, "name", "nt")
    monkeypatch.setattr(wf.subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)))
    first = wf.open_terminal()
    assert first["opened"] is True
    assert calls[0][0] == ["powershell.exe", "-NoExit", "-NoLogo"]  # no command from the request
    assert calls[0][1]["cwd"] == str(wf.MAIN)
    assert "just opened" in wf.open_terminal()["error"]
    assert len(calls) == 1


def test_reports_a_failure_instead_of_raising(monkeypatch):
    wf = _wf()
    monkeypatch.setattr(wf.os, "name", "nt")

    def boom(*a, **k):
        raise OSError("no console")

    monkeypatch.setattr(wf.subprocess, "Popen", boom)
    assert "no console" in wf.open_terminal()["error"]
