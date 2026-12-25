"""Tests for scripts/jarvis_autopush.py against local git repos (no network: the
"GitHub" remote is a bare repo in tmp_path)."""

from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest

from scripts import jarvis_autopush as ap

PASS = [sys.executable, "-c", "pass"]
FAIL = [sys.executable, "-c", "raise SystemExit(1)"]


def sh(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def repos(tmp_path, monkeypatch):
    for k, v in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(k, v)
    hub = tmp_path / "hub.git"
    sh(tmp_path, "init", "-q", "--bare", "-b", "main", str(hub))
    desk, other = tmp_path / "desk", tmp_path / "other"
    sh(tmp_path, "clone", "-q", str(hub), str(desk))
    sh(desk, "checkout", "-q", "-b", "main")
    (desk / "a.txt").write_text("1\n")
    sh(desk, "add", "-A"); sh(desk, "commit", "-q", "-m", "seed")
    sh(desk, "push", "-q", "-u", "origin", "main")
    sh(tmp_path, "clone", "-q", str(hub), str(other))
    return hub, desk, other


def commit(repo, name, text, msg="work"):
    (repo / name).write_text(text)
    sh(repo, "add", name); sh(repo, "commit", "-q", "-m", msg)


def hub_main(hub):
    return sh(hub, "log", "--format=%s", "main")


def test_nothing_to_push(repos):
    _, desk, _ = repos
    res = ap.publish(desk, PASS)
    assert not res["pushed"] and not res["error"]


def test_pushes_committed_work_on_main(repos):
    hub, desk, _ = repos
    commit(desk, "tool.py", "x\n", "build tool")
    res = ap.publish(desk, PASS)
    assert res["pushed"] == "1 commit(s) to main"
    assert hub_main(hub).splitlines()[0] == "build tool"


def test_failing_tests_block_the_push(repos):
    hub, desk, _ = repos
    commit(desk, "tool.py", "x\n", "broken tool")
    res = ap.publish(desk, FAIL)
    assert "tests failed" in res["error"] and "broken tool" not in hub_main(hub)


def test_rebases_when_github_moved(repos):
    hub, desk, other = repos
    commit(other, "mac.py", "m\n", "from the mac"); sh(other, "push", "-q", "origin", "main")
    commit(desk, "tool.py", "x\n", "desktop tool")
    res = ap.publish(desk, PASS)
    assert res["pushed"] and hub_main(hub).splitlines()[:2] == ["desktop tool", "from the mac"]


def test_rebase_conflict_is_aborted_and_reported(repos):
    hub, desk, other = repos
    commit(other, "a.txt", "mac\n"); sh(other, "push", "-q", "origin", "main")
    commit(desk, "a.txt", "desk\n")
    res = ap.publish(desk, PASS)
    assert "conflicted" in res["error"]
    assert sh(desk, "status", "--porcelain") == ""            # rebase aborted cleanly
    assert (desk / "a.txt").read_text() == "desk\n"


def test_uncommitted_changes_are_reported_not_pushed(repos):
    hub, desk, _ = repos
    (desk / "wip.py").write_text("w\n")
    res = ap.publish(desk, PASS)
    assert res["uncommitted"] == ["wip.py"] and not res["pushed"]


def test_feature_branch_is_pushed_not_merged(repos):
    hub, desk, _ = repos
    sh(desk, "checkout", "-q", "-b", "feat/x")
    commit(desk, "f.py", "f\n", "feature")
    res = ap.publish(desk, PASS)
    assert "feat/x" in res["pushed"] and "not merged" in res["pushed"]
    assert "feature" not in hub_main(hub)
    assert sh(hub, "log", "--format=%s", "feat/x").splitlines()[0] == "feature"


def _hook(desk, **payload):
    out, err = io.StringIO(), io.StringIO()
    code = ap.hook(desk, {"cwd": str(desk), **payload}, out=out, err=err, cmd=PASS)
    return code, out.getvalue(), err.getvalue()


def test_hook_ignores_other_directories(repos, tmp_path):
    _, desk, _ = repos
    assert ap.hook(desk, {"cwd": str(tmp_path)}, cmd=PASS) == 0


def test_hook_pushes_and_reports(repos):
    hub, desk, _ = repos
    commit(desk, "tool.py", "x\n", "hooked tool")
    code, out, _ = _hook(desk)
    assert code == 0 and "pushed to GitHub" in json.loads(out)["systemMessage"]
    assert hub_main(hub).splitlines()[0] == "hooked tool"


def test_hook_raises_uncommitted_once(repos):
    _, desk, _ = repos
    (desk / "wip.py").write_text("w\n")
    code, _, err = _hook(desk)
    assert code == 2 and "commit them" in err
    assert _hook(desk)[0] == 0
    assert _hook(desk, stop_hook_active=True)[0] == 0


def test_install_hook_is_idempotent_and_local(repos):
    _, desk, _ = repos
    p = ap.install_hook(desk, python="py")
    ap.install_hook(desk, python="py")
    stop = json.loads(p.read_text())["hooks"]["Stop"]
    assert p.name == "settings.local.json" and len(stop) == 1
    assert "--hook" in stop[0]["hooks"][0]["command"]
