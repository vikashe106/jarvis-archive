"""Tests for jarvis_sync: real git repos in tmp_path mirroring the real topology
(a bare "GitHub", a desktop clone with mac/ under it, and a Mac repo whose history
is unrelated to main). Publishing is a direct push, so no GitHub is involved."""

import io
import json
import subprocess
import sys

import pytest

import jarvis_sync as js

OK_TEST = "def test_ok():\n    assert True\n"
BAD_TEST = "def test_bad():\n    assert False\n"


def sh(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout


def write(root, rel, text):
    f = root / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)


@pytest.fixture
def world(tmp_path, monkeypatch):
    for k, v in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(k, v)
    hub = tmp_path / "hub.git"
    sh(tmp_path, "init", "-q", "--bare", "-b", "main", str(hub))
    desk = tmp_path / "desk"
    sh(tmp_path, "clone", "-q", str(hub), str(desk))
    sh(desk, "checkout", "-q", "-b", "main")
    write(desk, "root.py", "desktop only\n")
    write(desk, "mac/a.py", "A = 1\n")
    write(desk, "mac/tests/test_ok.py", OK_TEST)
    sh(desk, "add", "-A"); sh(desk, "commit", "-q", "-m", "seed")
    sh(desk, "push", "-q", "origin", "main")

    mac = tmp_path / "mac"
    sh(tmp_path, "init", "-q", "-b", "master", str(mac))
    write(mac, "a.py", "A = 1\n")
    write(mac, "tests/test_ok.py", OK_TEST)
    sh(mac, "add", "-A"); sh(mac, "commit", "-q", "-m", "mac history")
    sh(mac, "remote", "add", "origin", str(hub))

    def direct_publish(sync, wt, branch, title, body):
        sync.git("push", "-q", "origin", f"HEAD:{js.MAIN}", cwd=wt)
        return "direct"
    sync = js.Sync(repo=mac, state_path=tmp_path / "state.json", publish=direct_publish,
                   python=sys.executable)
    sync.init()

    class W:
        pass
    w = W()
    w.hub, w.desk, w.mac, w.sync = hub, desk, mac, sync

    def desk_commit(rel, text, msg="desktop edit"):
        sh(desk, "pull", "-q", "--rebase", "origin", "main")
        if text is None:
            sh(desk, "rm", "-q", rel)
        else:
            write(desk, rel, text); sh(desk, "add", rel)
        sh(desk, "commit", "-q", "-m", msg); sh(desk, "push", "-q", "origin", "main")

    def mac_commit(rel, text, msg="mac edit"):
        if text is None:
            sh(mac, "rm", "-q", rel)
        else:
            write(mac, rel, text); sh(mac, "add", rel)
        sh(mac, "commit", "-q", "-m", msg)

    def on_main(rel):
        r = subprocess.run(["git", "show", f"main:{rel}"], cwd=hub, capture_output=True,
                           text=True)
        return r.stdout if r.returncode == 0 else None
    w.desk_commit, w.mac_commit, w.on_main = desk_commit, mac_commit, on_main
    return w


# --- pure planning ----------------------------------------------------------- #
def test_classify_three_way():
    base = {"same": "1", "mac_mod": "1", "main_mod": "1", "both": "1", "mac_del": "1",
            "main_del": "1"}
    mac = {"same": "1", "mac_mod": "2", "main_mod": "1", "both": "2", "main_del": "1",
           "mac_new": "9"}
    main = {"same": "1", "mac_mod": "1", "main_mod": "3", "both": "3", "mac_del": "1",
            "main_new": "8", "nobase": "x"}
    mac["nobase"] = "y"
    plan = js.classify(mac, main, base)
    assert dict(plan["push"]) == {"mac_mod": "2", "mac_new": "9", "mac_del": None}
    assert dict(plan["pull"]) == {"main_mod": "3", "main_new": "8", "main_del": None}
    assert plan["conflict"] == ["both", "nobase"]
    assert plan["in_sync"] == ["same"]


# --- end to end -------------------------------------------------------------- #
def test_initial_state_is_in_sync(world):
    rep = world.sync.run()
    assert rep.lines() == ["in sync"]


def test_new_mac_tool_is_published_under_mac(world):
    world.mac_commit("b.py", "B = 2\n", "build tool b")
    rep = world.sync.run()
    assert rep.pushed == ["b.py"] and not rep.errors
    assert world.on_main("mac/b.py") == "B = 2\n"
    assert world.on_main("root.py") == "desktop only\n"          # desktop files untouched
    assert world.sync.run().lines() == ["in sync"]                # idempotent


def test_desktop_edit_is_pulled_and_committed_on_the_mac(world):
    world.desk_commit("mac/a.py", "A = 42\n")
    rep = world.sync.run()
    assert rep.pulled == ["a.py"]
    assert (world.mac / "a.py").read_text() == "A = 42\n"
    assert "Sync from GitHub main" in sh(world.mac, "log", "-1", "--format=%s")
    assert sh(world.mac, "status", "--porcelain") == ""


def test_new_desktop_file_under_mac_arrives_on_the_mac(world):
    world.desk_commit("mac/c.cmd", "echo hi\n")
    assert world.sync.run().pulled == ["c.cmd"]
    assert (world.mac / "c.cmd").exists()


def test_conflict_touches_nothing_until_resolved(world):
    world.desk_commit("mac/a.py", "A = 'desk'\n")
    world.mac_commit("a.py", "A = 'mac'\n")
    rep = world.sync.run()
    assert rep.conflicts == ["a.py"] and not rep.pushed and not rep.pulled
    assert world.on_main("mac/a.py") == "A = 'desk'\n"
    assert (world.mac / "a.py").read_text() == "A = 'mac'\n"
    world.sync.prefer("mac", ["a.py"])
    assert world.sync.run().pushed == ["a.py"]
    assert world.on_main("mac/a.py") == "A = 'mac'\n"


def test_failing_tests_block_the_push(world):
    world.mac_commit("tests/test_bad.py", BAD_TEST)
    rep = world.sync.run()
    assert rep.errors and "mac/tests failed" in rep.errors[0] and not rep.pushed
    assert world.on_main("mac/tests/test_bad.py") is None
    world.mac_commit("tests/test_bad.py", OK_TEST, "fix")
    assert world.sync.run().pushed == ["tests/test_bad.py"]      # retried once fixed


def test_deletions_are_held_unless_allowed(world):
    world.mac_commit("a.py", None)
    rep = world.sync.run()
    assert rep.held == ["a.py"] and world.on_main("mac/a.py") is not None
    rep = world.sync.run(allow_delete=True)
    assert rep.pushed == ["a.py"] and world.on_main("mac/a.py") is None


def test_switching_to_an_older_branch_syncs_nothing(world):
    sh(world.mac, "branch", "old")
    world.mac_commit("b.py", "B\n")
    assert world.sync.run().pushed == ["b.py"]
    sh(world.mac, "checkout", "-q", "old")                         # lacks b.py
    rep = world.sync.run()
    assert "not a descendant" in rep.skipped and not rep.pushed
    assert world.on_main("mac/b.py") == "B\n"                     # not "deleted"


def test_uncommitted_work_is_reported_not_published(world):
    write(world.mac, "wip.py", "half done\n")
    rep = world.sync.run()
    assert "wip.py" in rep.uncommitted and world.on_main("mac/wip.py") is None


def test_dirty_file_blocks_pulling_over_it(world):
    world.desk_commit("mac/a.py", "A = 'desk'\n")
    write(world.mac, "a.py", "local edit\n")
    rep = world.sync.run()
    assert rep.conflicts == ["a.py"] and (world.mac / "a.py").read_text() == "local edit\n"


def test_status_is_dry(world):
    world.mac_commit("b.py", "B\n")
    rep = world.sync.run(dry=True)
    assert rep.planned["push"] and world.on_main("mac/b.py") is None


# --- hook -------------------------------------------------------------------- #
def _hook(world, **payload):
    out, err = io.StringIO(), io.StringIO()
    code = js.hook(world.sync, {"cwd": str(world.mac), **payload}, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_hook_ignores_other_projects(world, tmp_path):
    code, out, err = js.hook(world.sync, {"cwd": str(tmp_path)}), "", ""
    assert code == 0


def test_hook_publishes_and_tells_the_user(world):
    world.mac_commit("b.py", "B\n")
    code, out, err = _hook(world)
    assert code == 0 and world.on_main("mac/b.py") == "B\n"
    assert "pushed to GitHub main" in json.loads(out)["systemMessage"]


def test_hook_raises_uncommitted_work_once(world):
    write(world.mac, "wip.py", "x\n")
    code, _, err = _hook(world)
    assert code == 2 and "commit them" in err
    assert _hook(world)[0] == 0                        # same problem: not raised again
    assert _hook(world, stop_hook_active=True)[0] == 0


def test_hook_hands_failures_to_claude(world):
    world.mac_commit("tests/test_bad.py", BAD_TEST)
    code, _, err = _hook(world)
    assert code == 2 and "mac/tests failed" in err


def test_hook_lock_is_exclusive_on_this_platform(tmp_path):
    """The Stop-hook lock (fcntl on the Mac, msvcrt on Windows) refuses a second
    holder while the first has it, and frees it on unlock."""
    path = tmp_path / "sync.lock"
    with open(path, "w") as first, open(path, "w") as second:
        assert js._try_lock(first)
        assert not js._try_lock(second)
        js._unlock(first)
        assert js._try_lock(second)
        js._unlock(second)
