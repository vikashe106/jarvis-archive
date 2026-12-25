"""
jarvis_autopush.py — publish the desktop's committed Jarvis work to GitHub
automatically, so the Mac (and any other checkout) gets it.

The Mac side is `mac/jarvis_sync.py`: it pushes Mac-built tools into mac/ and
pulls desktop edits of mac/ back to the Mac. This script is the desktop half:
it pushes the desktop's own commits.

What it does, when run (by hand or as a Claude Code Stop hook with --hook):
  * on `main` with commits not yet on GitHub: fetch, rebase onto origin/main
    if GitHub moved (a rebase conflict is aborted and reported), run the test
    suite (CLAUDE.md: pytest must pass before publishing), then `git push`;
  * on any other branch: run the tests and push the branch (it is NOT merged:
    a branch is deliberate, open a PR to merge it);
  * uncommitted changes are reported, never pushed or auto-committed.

Switching it on is the operator's choice, made once on the desktop:

    python scripts\\jarvis_autopush.py --install-hook

That adds a Stop hook to .claude/settings.local.json (personal, not committed).
NOTE: .claude/settings.json asks before every `git push` typed by Claude. A hook
is not a Claude tool call, so once installed this script pushes WITHOUT that
prompt — that is the point of installing it, and the reason it is opt-in.
Remove the hook entry to switch it off.

Never touches broker code, secrets or settings.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REMOTE, MAIN = "origin", "main"
STATE_NAME = "jarvis_autopush.json"          # kept inside .git, never committed
TEST_TIMEOUT = 1800
LOCK_STALE = 3600


class PushError(RuntimeError):
    pass


def git(repo: Path, *args, check=True) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if check and r.returncode:
        raise PushError(f"git {' '.join(args[:3])}: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout.strip()


def test_command() -> list[str]:
    env = os.environ.get("JARVIS_AUTOPUSH_TEST")
    if env:
        return shlex.split(env, posix=os.name != "nt")
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]


def run_tests(repo: Path, cmd: list[str]) -> None:
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=TEST_TIMEOUT)
    if r.returncode:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-12:])
        raise PushError(f"tests failed, nothing pushed:\n{tail}")


def dirty(repo: Path) -> list[str]:
    out = git(repo, "status", "--porcelain")
    return [ln[3:] for ln in out.splitlines() if ln.strip()]


def publish(repo: Path, cmd: list[str] | None = None) -> dict:
    """Returns {"pushed": str, "uncommitted": [...], "error": str, "note": str}."""
    res = {"pushed": "", "uncommitted": dirty(repo), "error": "", "note": ""}
    cmd = cmd or test_command()
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":
        res["note"] = "detached HEAD: nothing to push"
        return res
    try:
        git(repo, "fetch", "-q", REMOTE)
        if branch == MAIN:
            ahead = int(git(repo, "rev-list", "--count", f"{REMOTE}/{MAIN}..HEAD"))
            if not ahead:
                return res
            behind = int(git(repo, "rev-list", "--count", f"HEAD..{REMOTE}/{MAIN}"))
            if behind:
                if res["uncommitted"]:
                    raise PushError("GitHub main moved and there are uncommitted changes: "
                                    "commit or stash them, then run again")
                r = subprocess.run(["git", "rebase", "-q", f"{REMOTE}/{MAIN}"], cwd=repo,
                                   capture_output=True, text=True)
                if r.returncode:
                    subprocess.run(["git", "rebase", "--abort"], cwd=repo,
                                   capture_output=True)
                    raise PushError("rebase onto GitHub main conflicted and was aborted; "
                                    "merge by hand: git pull --rebase origin main")
            run_tests(repo, cmd)
            git(repo, "push", "-q", REMOTE, f"HEAD:{MAIN}")
            res["pushed"] = f"{ahead} commit(s) to {MAIN}"
        else:
            upstream = git(repo, "rev-parse", "--abbrev-ref", "@{u}", check=False)
            ahead = (int(git(repo, "rev-list", "--count", f"{upstream}..HEAD"))
                     if upstream else 1)
            if not ahead:
                return res
            run_tests(repo, cmd)
            git(repo, "push", "-q", "-u", REMOTE, branch)
            res["pushed"] = f"branch {branch} (not merged: open a PR to merge it)"
    except (PushError, subprocess.TimeoutExpired, ValueError) as e:
        res["error"] = str(e)
    return res


def lines(res: dict) -> list[str]:
    L = []
    if res["pushed"]:
        L.append(f"pushed to GitHub: {res['pushed']}")
    if res["error"]:
        L.append(f"ERROR: {res['error']}")
    if res["uncommitted"]:
        u = res["uncommitted"]
        L.append("uncommitted (not pushed until committed): " + ", ".join(u[:15])
                 + (" ..." if len(u) > 15 else ""))
    if res["note"]:
        L.append(res["note"])
    return L


# --------------------------------------------------------------------------- #
# hook
# --------------------------------------------------------------------------- #
def _same_dir(a: Path, b: Path) -> bool:
    return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))


def _state_path(repo: Path) -> Path:
    return Path(git(repo, "rev-parse", "--absolute-git-dir")) / STATE_NAME


def _acquire(lock: Path) -> bool:
    try:
        if lock.exists() and time.time() - lock.stat().st_mtime > LOCK_STALE:
            lock.unlink()
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except OSError:
        return False


def hook(repo: Path, payload: dict, out=sys.stdout, err=sys.stderr, cmd=None) -> int:
    """Exit 0 lets Claude stop; exit 2 hands a problem to Claude once."""
    if not _same_dir(Path(payload.get("cwd") or os.getcwd()), repo):
        return 0
    state_path = _state_path(repo)
    lock = state_path.with_suffix(".lock")
    if not _acquire(lock):
        return 0
    try:
        res = publish(repo, cmd)
        try:
            state = json.loads(state_path.read_text())
        except (OSError, ValueError):
            state = {}
        problem = res["error"] or res["uncommitted"]
        if problem and not payload.get("stop_hook_active"):
            fp = hashlib.sha1("\n".join(lines(res)).encode()).hexdigest()
            if fp != state.get("raised"):
                state["raised"] = fp
                state_path.write_text(json.dumps(state))
                msg = ["jarvis_autopush (GitHub sync hook):", *lines(res)]
                if res["uncommitted"] and not res["error"]:
                    msg.append("If you changed these in this session and the work is done "
                               "with tests passing, commit them so they are pushed. If the "
                               "user asked not to commit yet, leave them and stop.")
                print("\n".join(msg), file=err)
                return 2
        if not problem and state.pop("raised", None):
            state_path.write_text(json.dumps(state))
        if res["pushed"] or res["error"]:
            print(json.dumps({"systemMessage": "Jarvis autopush: " + " | ".join(lines(res))}),
                  file=out)
        return 0
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def install_hook(repo: Path, python: str = sys.executable) -> Path:
    path = repo / ".claude" / "settings.local.json"
    try:
        settings = json.loads(path.read_text())
    except (OSError, ValueError):
        settings = {}
    script = Path(__file__).resolve()
    command = f'"{python}" "{script}" --hook'
    stop = settings.setdefault("hooks", {}).setdefault("Stop", [])
    if not any("jarvis_autopush" in h.get("command", "")
               for grp in stop for h in grp.get("hooks", [])):
        stop.append({"hooks": [{"type": "command", "command": command,
                                "timeout": TEST_TIMEOUT + 120,
                                "statusMessage": "Publishing Jarvis commits to GitHub..."}]})
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Push the desktop's committed Jarvis work.")
    ap.add_argument("--hook", action="store_true", help="Claude Code Stop hook mode")
    ap.add_argument("--install-hook", action="store_true",
                    help="switch on automatic pushing (.claude/settings.local.json)")
    a = ap.parse_args(argv)
    if a.install_hook:
        p = install_hook(REPO)
        print(f"Stop hook installed in {p}. Restart Claude Code on this machine to load it.")
        return 0
    if a.hook:
        try:
            payload = json.loads(sys.stdin.read() or "{}")
        except ValueError:
            payload = {}
        return hook(REPO, payload)
    res = publish(REPO)
    print("\n".join(lines(res)) or "nothing to push")
    return 1 if res["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
