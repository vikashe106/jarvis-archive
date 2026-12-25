"""Release the tested code that the TRADING tasks run.

    python scripts/release.py            # test, then pin C:\\Users\\you\\jarvis-live to HEAD
    python scripts/release.py --status   # what is live, and is it behind

Development happens in this worktree (C:\\Users\\you\\jarvis-paper), and the
Ask JARVIS chat edits it too. The trading tasks -- paper trade, paper trade AI,
snapshot, weekly review -- run from a SEPARATE worktree, jarvis-live, pinned
to one commit. An edit therefore changes nothing that trades until this script
has run the full unit + safety suite on a clean tree and moved the pin.

The web app keeps running from the development worktree (UI changes apply on a
web restart); only strategy/risk code is gated here. Data never lives in either
worktree: it is C:\\Users\\you\\jarvis\\data, passed to every task.

Refuses when: the tree has uncommitted tracked changes, or any test fails.
Records data/paper/release.json: commit, time, interpreter, risk-policy hash.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

DEV = Path(__file__).resolve().parents[1]
LIVE = Path(r"C:\Users\you\jarvis-live")
DATA = Path(r"C:\Users\you\jarvis\data")
PY = Path(r"C:\Users\you\jarvis\.venv\Scripts\python.exe")
RECORD = DATA / "paper" / "release.json"


def git(*args: str, cwd: Path = DEV) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def status() -> int:
    head = git("rev-parse", "HEAD")
    live = git("rev-parse", "HEAD", cwd=LIVE) if LIVE.exists() else None
    rec = json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.exists() else {}
    print(f"dev  HEAD {head[:10]}  ({git('log', '-1', '--format=%s')[:70]})")
    print(f"live pin  {live[:10] if live else 'NOT CREATED'}  released {rec.get('released_at', '?')}")
    if live and live != head:
        behind = git("rev-list", "--count", f"{live}..{head}")
        print(f"live is {behind} commit(s) behind dev; run scripts/release.py to promote after review")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        return status()

    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        print("REFUSED: uncommitted tracked changes:\n" + dirty)
        return 2
    head = git("rev-parse", "HEAD")
    print(f"testing {head[:10]} ...", flush=True)
    t = subprocess.run([str(PY), "-m", "pytest", "-q", "-p", "no:cacheprovider", "--color=no", "tests/unit", "tests/safety"],
                       cwd=DEV, capture_output=True, text=True)
    summary = (t.stdout.strip().splitlines() or ["no output"])[-1]
    if t.returncode != 0:
        print("REFUSED: tests failed\n" + "\n".join(t.stdout.splitlines()[-15:]))
        return 3
    print(f"tests: {summary}")

    if not LIVE.exists():
        git("worktree", "add", "--detach", str(LIVE), head)
    else:
        git("checkout", "--detach", head, cwd=LIVE)
    assert git("rev-parse", "HEAD", cwd=LIVE) == head

    policy = LIVE / "config" / "risk_policy.yaml"
    rec = {
        "commit": head,
        "subject": git("log", "-1", "--format=%s"),
        "released_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "interpreter": str(PY),
        "risk_policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest() if policy.exists() else None,
        "tests": summary,
    }
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    with (RECORD.parent / "releases.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"released {head[:10]} to {LIVE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
