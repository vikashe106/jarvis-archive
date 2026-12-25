"""
jarvis_sync.py — keep the Mac's Jarvis tools and GitHub main's mac/ folder in step,
in both directions, without anyone having to remember to do it.

Topology (why this is not a plain `git push`): the Mac repo is the home directory
(default-deny .gitignore, flat *.py + tests/), and its history is unrelated to
GitHub main, where the same files live under mac/ next to the Windows desktop's
project. So files are compared by content, not by history.

Three-way, per file, against the version both sides last agreed on (the "base",
kept in ~/.jarvis_sync.json):

  Mac changed, main unchanged       -> PUSH: worktree from origin/main, copy into
                                       mac/, mac/tests must pass, PR, rebase-merge
  main changed (desktop), Mac not   -> PULL: write the file, commit on the Mac
  both changed differently          -> CONFLICT: touch nothing, report it
                                       (resolve with --prefer mac|main PATH)

Only COMMITTED Mac work is published: uncommitted edits are reported, never
pushed. Safety rails:
  * a deletion is never pushed unless --allow-delete is given;
  * if the Mac's HEAD is not a descendant of the last-synced commit (someone
    switched to an older or unrelated branch), nothing is synced — otherwise
    an old branch would look like "the Mac deleted the new tools";
  * a failing mac/tests run blocks the push;
  * one sync at a time (file lock), so parallel sessions cannot race.

Run by a Claude Code Stop hook (`--hook`) at the end of every turn in ~, so a
tool built on the Mac reaches GitHub, and a desktop edit reaches the Mac,
without being asked. The hook is cheap when nothing changed: a local tree
comparison, and a fetch at most every 15 minutes.

Usage:
  python3 jarvis_sync.py --init          # first run: adopt GitHub main as the base
  python3 jarvis_sync.py --status        # what would happen (no changes)
  python3 jarvis_sync.py                 # sync now
  python3 jarvis_sync.py --prefer mac README.md   # resolve a conflict
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

try:                                   # POSIX (the Mac)
    import fcntl
except ImportError:                    # Windows: same non-blocking lock via msvcrt
    fcntl = None
    import msvcrt


def _try_lock(f) -> bool:
    """Take an exclusive, non-blocking lock on an open file; False if held."""
    try:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return False
    return True


def _unlock(f) -> None:
    if fcntl is not None:
        fcntl.flock(f, fcntl.LOCK_UN)
    else:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


REPO = Path(os.environ.get("JARVIS_SYNC_REPO", str(Path.home())))
STATE = Path(os.environ.get("JARVIS_SYNC_STATE", str(Path.home() / ".jarvis_sync.json")))
REMOTE, MAIN, PREFIX = "origin", "main", "mac/"
FETCH_EVERY = 15 * 60          # seconds between fetches when nothing changed locally
TEST_TIMEOUT = 900


class SyncError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# pure planning
# --------------------------------------------------------------------------- #
def classify(mac: dict, main: dict, base: dict) -> dict:
    """Each map is path -> blob sha (absent = file does not exist there).
    Returns {"push": [(path, sha|None)], "pull": [...], "conflict": [path],
    "in_sync": [path]}; sha None means delete."""
    plan = {"push": [], "pull": [], "conflict": [], "in_sync": []}
    for p in sorted(set(mac) | set(main) | set(base)):
        m, g, b = mac.get(p), main.get(p), base.get(p)
        if m == g:
            plan["in_sync"].append(p)
        elif g == b:                       # only the Mac moved
            plan["push"].append((p, m))
        elif m == b:                       # only main (the desktop) moved
            plan["pull"].append((p, g))
        else:                              # both moved, or no common base
            plan["conflict"].append(p)
    return plan


@dataclass
class Report:
    pushed: list = field(default_factory=list)
    pulled: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    held: list = field(default_factory=list)       # deletions not pushed
    uncommitted: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    skipped: str = ""
    pr: str = ""
    planned: dict = field(default_factory=dict)

    @property
    def needs_attention(self) -> bool:
        return bool(self.conflicts or self.errors or self.skipped or self.held)

    def lines(self) -> list[str]:
        L = []
        if self.skipped:
            L.append(f"skipped: {self.skipped}")
        if self.planned:
            for k in ("push", "pull"):
                for p, sha in self.planned.get(k, []):
                    L.append(f"would {k}: {p}" + (" (delete)" if sha is None else ""))
        if self.pushed:
            L.append(f"pushed to GitHub main ({self.pr or 'merged'}): " + ", ".join(self.pushed))
        if self.pulled:
            L.append("pulled desktop edits onto the Mac (committed): " + ", ".join(self.pulled))
        if self.conflicts:
            L.append("CONFLICT (changed on both sides; nothing touched): "
                     + ", ".join(self.conflicts)
                     + " — resolve with: python3 jarvis_sync.py --prefer mac|main PATH")
        if self.held:
            L.append("deleted on the Mac but NOT deleted on GitHub (run with --allow-delete "
                     "to publish the deletion): " + ", ".join(self.held))
        if self.uncommitted:
            L.append("uncommitted Jarvis files (not synced until committed): "
                     + ", ".join(self.uncommitted[:15])
                     + (" ..." if len(self.uncommitted) > 15 else ""))
        L += [f"ERROR: {e}" for e in self.errors]
        return L or ["in sync"]


# --------------------------------------------------------------------------- #
# git plumbing
# --------------------------------------------------------------------------- #
def default_publish(sync: "Sync", wt: Path, branch: str, title: str, body: str) -> str:
    """Push the branch, open a PR and rebase-merge it. Returns the PR URL."""
    sync.git("push", "-q", "-u", sync.remote, branch, cwd=wt)
    url = _run(["gh", "pr", "create", "--base", MAIN, "--head", branch,
                "--title", title, "--body", body], cwd=wt).strip().splitlines()[-1]
    _run(["gh", "pr", "merge", branch, "--rebase", "--delete-branch"], cwd=wt, check=False)
    state = _run(["gh", "pr", "view", branch, "--json", "state", "-q", ".state"],
                 cwd=wt, check=False).strip()
    if state and state != "MERGED":
        raise SyncError(f"PR opened but not merged ({state}): {url}")
    return url


def _run(cmd, cwd, check=True, timeout=300) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise SyncError(f"{' '.join(cmd[:3])} failed: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout


class Sync:
    def __init__(self, repo: Path = REPO, state_path: Path = STATE, remote: str = REMOTE,
                 publish: Callable = default_publish, python: str = sys.executable):
        self.repo, self.state_path, self.remote = Path(repo), Path(state_path), remote
        self.publish, self.python = publish, python

    # -- helpers -------------------------------------------------------------- #
    def git(self, *args, cwd=None, check=True, binary=False):
        r = subprocess.run(["git", *args], cwd=cwd or self.repo, capture_output=True)
        if check and r.returncode:
            raise SyncError(f"git {' '.join(args[:3])}: "
                            f"{r.stderr.decode(errors='replace').strip()[-400:]}")
        return r.stdout if binary else r.stdout.decode()

    def tree(self, ref: str, prefix: str = "") -> dict:
        out = self.git("ls-tree", "-r", "-z", ref, *(["--", prefix] if prefix else []))
        res = {}
        for rec in out.split("\0"):
            if not rec:
                continue
            meta, path = rec.split("\t", 1)
            _mode, typ, sha = meta.split()
            if typ != "blob":
                continue
            if prefix:
                if not path.startswith(prefix):
                    continue
                path = path[len(prefix):]
            res[path] = sha
        return res

    def dirty_paths(self) -> list[str]:
        out = self.git("status", "--porcelain", "-z", "--untracked-files=all")
        paths, recs = [], out.split("\0")
        i = 0
        while i < len(recs):
            rec = recs[i]
            if rec:
                paths.append(rec[3:])
                if rec[0] in "RC":          # rename/copy: next record is the source
                    i += 1
            i += 1
        return sorted(set(paths))

    def is_ancestor(self, a: str, b: str) -> bool:
        return subprocess.run(["git", "merge-base", "--is-ancestor", a, b],
                              cwd=self.repo, capture_output=True).returncode == 0

    def main_ref(self) -> str:
        return f"{self.remote}/{MAIN}"

    def fetch(self, state: dict) -> None:
        self.git("fetch", "-q", self.remote, MAIN)
        state["last_fetch"] = time.time()

    # -- state ---------------------------------------------------------------- #
    def load(self) -> dict | None:
        try:
            return json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            return None

    def save(self, state: dict) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
        tmp.replace(self.state_path)

    def init(self) -> dict:
        """Adopt GitHub main's mac/ as the agreed base. Afterwards every Mac file
        that differs from main counts as a Mac change (to be pushed)."""
        state = {"base": {}, "last_fetch": 0}
        self.fetch(state)
        state["base"] = self.tree(self.main_ref(), PREFIX)
        state["base_commit"] = self.git("rev-parse", "HEAD").strip()
        state["initialized"] = dt.datetime.now().isoformat(timespec="seconds")
        self.save(state)
        return state

    def prefer(self, side: str, paths: list[str]) -> list[str]:
        """Resolve conflicts: make the chosen side the only one that 'changed'."""
        state = self._require_state()
        mac, main = self.tree("HEAD"), self.tree(self.main_ref(), PREFIX)
        done = []
        for p in paths:
            other = main.get(p) if side == "mac" else mac.get(p)
            if other is None:
                state["base"].pop(p, None)
            else:
                state["base"][p] = other
            done.append(p)
        self.save(state)
        return done

    def _require_state(self) -> dict:
        state = self.load()
        if state is None:
            raise SyncError("not initialized: run `python3 jarvis_sync.py --init` once")
        return state

    # -- the sync ------------------------------------------------------------- #
    def run(self, dry: bool = False, allow_delete: bool = False, quick: bool = False) -> Report:
        rep = Report()
        state = self._require_state()
        head = self.git("rev-parse", "HEAD").strip()
        if state.get("base_commit") and not self.is_ancestor(state["base_commit"], head):
            rep.skipped = (f"the Mac's HEAD ({head[:7]}) is not a descendant of the last "
                           f"synced commit ({state['base_commit'][:7]}): the branch was "
                           "switched. Switch back, or re-run --init if this is intended.")
            return rep
        mac, base = self.tree("HEAD"), state["base"]
        rep.uncommitted = self.dirty_paths()
        local_moved = any(mac.get(p) != base.get(p) for p in set(mac) | set(base))
        if quick and not local_moved and time.time() - state.get("last_fetch", 0) < FETCH_EVERY:
            return rep                       # nothing local, fetched recently: done
        self.fetch(state)
        main = self.tree(self.main_ref(), PREFIX)
        plan = classify(mac, main, base)

        dirty = set(rep.uncommitted)
        pulls = []
        for p, sha in plan["pull"]:
            (plan["conflict"].append(p) if p in dirty else pulls.append((p, sha)))
        pushes = []
        for p, sha in plan["push"]:
            if sha is None and not allow_delete:
                rep.held.append(p)
            else:
                pushes.append((p, sha))
        rep.conflicts = sorted(plan["conflict"])
        if dry:
            rep.planned = {"push": pushes, "pull": pulls}
            self.save(state)
            return rep

        for p in plan["in_sync"]:
            if mac.get(p) is None:
                base.pop(p, None)
            else:
                base[p] = mac[p]
        if pulls:
            try:
                self._apply_pulls(pulls, state)
                rep.pulled = [p for p, _ in pulls]
            except SyncError as e:
                rep.errors.append(f"pull: {e}")
        if pushes:
            try:
                rep.pr = self._apply_pushes(pushes, state)
                rep.pushed = [p for p, _ in pushes]
            except (SyncError, subprocess.TimeoutExpired) as e:
                rep.errors.append(f"push: {e}")
        state["base_commit"] = self.git("rev-parse", "HEAD").strip()
        state["last_sync"] = dt.datetime.now().isoformat(timespec="seconds")
        self.save(state)
        return rep

    def _apply_pulls(self, items, state) -> None:
        main_sha = self.git("rev-parse", self.main_ref()).strip()
        for p, sha in items:
            dest = self.repo / p
            if sha is None:
                self.git("rm", "-q", "--", p)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(self.git("cat-file", "blob", sha, binary=True))
                # files from main are already published, so the home directory's
                # default-deny .gitignore must not stop them being tracked
                self.git("add", "-f", "--", p)
        msg = ("Sync from GitHub main: desktop edits to mac/\n\n"
               + "\n".join(f"- {p}" + (" (deleted)" if s is None else "") for p, s in items)
               + f"\n\nmain at {main_sha[:7]}; applied by jarvis_sync.py.")
        self.git("commit", "-q", "-m", msg, "--", *[p for p, _ in items])
        for p, sha in items:
            if sha is None:
                state["base"].pop(p, None)
            else:
                state["base"][p] = sha

    def _apply_pushes(self, items, state) -> str:
        tmp = Path(tempfile.mkdtemp(prefix="jarvis-sync-"))
        wt = tmp / "wt"
        branch = f"mac/sync-{dt.datetime.now():%Y%m%d-%H%M%S}"
        self.git("worktree", "add", "-q", "-b", branch, str(wt), self.main_ref())
        try:
            for p, sha in items:
                target = f"{PREFIX}{p}"
                if sha is None:
                    self.git("rm", "-q", "--", target, cwd=wt)
                    continue
                dest = wt / target
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(self.git("cat-file", "blob", sha, binary=True))
                self.git("add", "-f", "--", target, cwd=wt)
            tests = wt / PREFIX / "tests"
            if tests.is_dir():
                r = subprocess.run([self.python, "-m", "pytest", "tests", "-q",
                                    "-p", "no:cacheprovider"], cwd=wt / PREFIX,
                                   capture_output=True, text=True, timeout=TEST_TIMEOUT)
                if r.returncode:
                    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-12:])
                    raise SyncError(f"mac/tests failed, nothing published:\n{tail}")
            names = [p for p, _ in items]
            title = ("mac: sync " + (names[0] if len(names) == 1 else f"{len(names)} files")
                     + " from the Mac")
            since = state.get("last_sync") or state.get("initialized") or ""
            log = self.git("log", "--format=- %h %s", *(["--since", since] if since else []),
                           "-15", "HEAD", "--", *[p for p, s in items if s]).strip()
            body = ("Files:\n" + "\n".join(f"- {p}" + (" (deleted)" if s is None else "")
                                           for p, s in items)
                    + ("\n\nMac commits:\n" + log if log else "")
                    + "\n\nmac/tests passed. Published automatically by jarvis_sync.py.")
            self.git("commit", "-q", "-m", f"{title}\n\n{body}", cwd=wt)
            url = self.publish(self, wt, branch, title, body)
        finally:
            self.git("worktree", "remove", "--force", str(wt), check=False)
            self.git("branch", "-D", branch, check=False)
            shutil.rmtree(tmp, ignore_errors=True)
        self.fetch(state)
        for p, sha in items:
            if sha is None:
                state["base"].pop(p, None)
            else:
                state["base"][p] = sha
        return url


# --------------------------------------------------------------------------- #
# Claude Code Stop hook
# --------------------------------------------------------------------------- #
def hook(sync: Sync, payload: dict, out=sys.stdout, err=sys.stderr) -> int:
    """Exit 0 = let Claude stop (with a status line for the user if anything
    happened). Exit 2 = hand the problem to Claude once (it keeps working and
    sees stderr); the same problem is never raised twice in a row."""
    cwd = Path(payload.get("cwd") or os.getcwd()).resolve()
    if cwd != sync.repo.resolve():
        return 0                                     # another project: not ours
    lock = open(sync.state_path.with_suffix(".lock"), "w")
    if not _try_lock(lock):
        lock.close()
        return 0                                     # another session is syncing
    try:
        if sync.load() is None:
            return 0
        try:
            rep = sync.run(quick=True)
        except SyncError as e:
            rep = Report(errors=[str(e)])
        state = sync.load() or {}
        problem = rep.needs_attention or rep.uncommitted
        if problem and not payload.get("stop_hook_active"):
            fp = hashlib.sha1("\n".join(rep.lines()).encode()).hexdigest()
            if fp != state.get("raised"):
                state["raised"] = fp
                sync.save(state)
                msg = ["jarvis_sync (GitHub sync hook):", *rep.lines()]
                if rep.uncommitted and not rep.needs_attention:
                    msg.append("If you changed these in this session and the work is done "
                               "with tests passing, commit them so the sync publishes them. "
                               "If the user asked not to commit yet, or they are another "
                               "session's work, leave them and stop.")
                print("\n".join(msg), file=err)
                return 2
        if not problem and state.get("raised"):
            state.pop("raised")                      # cleared: raise it again if it recurs
            sync.save(state)
        if rep.pushed or rep.pulled or rep.needs_attention:
            print(json.dumps({"systemMessage": "Jarvis sync: " + " | ".join(rep.lines())}),
                  file=out)
        return 0
    finally:
        _unlock(lock)
        lock.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--init", action="store_true", help="adopt GitHub main as the base")
    ap.add_argument("--status", action="store_true", help="show the plan; change nothing")
    ap.add_argument("--allow-delete", action="store_true", help="publish Mac deletions")
    ap.add_argument("--prefer", nargs="+", metavar=("SIDE", "PATH"),
                    help="resolve conflicts: mac|main then paths")
    ap.add_argument("--hook", action="store_true", help="Claude Code Stop hook mode")
    a = ap.parse_args(argv)
    sync = Sync()
    if a.hook:
        try:
            payload = json.loads(sys.stdin.read() or "{}")
        except ValueError:
            payload = {}
        return hook(sync, payload)
    try:
        if a.init:
            st = sync.init()
            print(f"initialized: base = {sync.main_ref()} mac/ ({len(st['base'])} files), "
                  f"Mac HEAD {st['base_commit'][:7]}")
            a.status = True
        if a.prefer:
            side, paths = a.prefer[0], a.prefer[1:]
            if side not in ("mac", "main") or not paths:
                ap.error("--prefer mac|main PATH [PATH...]")
            print(f"{side} wins for: " + ", ".join(sync.prefer(side, paths)))
            return 0
        rep = sync.run(dry=a.status, allow_delete=a.allow_delete)
    except SyncError as e:
        print(f"jarvis_sync: {e}", file=sys.stderr)
        return 1
    print("\n".join(rep.lines()))
    return 1 if rep.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
