r"""Restart the JARVIS web server safely; roll back if it does not come back.

    python scripts/web_restart.py            # detaches itself and returns at once

The "Ask JARVIS" chat runs INSIDE the web server, so it cannot restart the
server in the foreground without killing itself mid-reply. This script
re-launches itself fully detached, waits a few seconds for the reply to
finish, restarts the "JARVIS paper live" task and health-checks the site.
If that task is disabled, it runs the task's command (scripts/paper_live.cmd)
directly instead, the way the desktop launcher scripts/jarvis_app.pyw does.

  healthy   -> the current commit is tagged `web-last-good`
  unhealthy -> uncommitted web files are copied to logs\web_rollback\<time>\, then
               the web files are restored from `web-last-good`, the server is
               restarted again, and the failure is written to the log

So a broken edit made from the website cannot leave the operator locked out.
Log: C:\Users\you\jarvis\data\paper\logs\web_restart.log
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG = Path(r"C:\Users\you\jarvis\data\paper\logs\web_restart.log")
TASK = "JARVIS paper live"
LAUNCH_CMD = REPO / "scripts" / "paper_live.cmd"
WEB_FILES = ["scripts/paper_live.py", "scripts/web_features.py", "scripts/web",
             "jarvis/providers/free_stack.py", "jarvis/apex/real_book.py"]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')}  {msg}\n")


def ps(cmd: str) -> None:
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True,
                   timeout=60, creationflags=NO_WINDOW)


def task_enabled() -> bool:
    """True when the scheduled task exists and is not Disabled."""
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"(Get-ScheduledTask -TaskName '{TASK}' -ErrorAction SilentlyContinue).State"],
                       capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW)
    state = r.stdout.strip()
    return bool(state) and state != "Disabled"


def restart() -> None:
    ps(f"Stop-ScheduledTask -TaskName '{TASK}' -ErrorAction SilentlyContinue; "
       "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
       "Where-Object { $_.CommandLine -like '*paper_live.py*' } | "
       "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }")
    if task_enabled():
        ps(f"Start-ScheduledTask -TaskName '{TASK}'")
    else:
        # The task is disabled (2026-12-13): start the same command it ran, the
        # way scripts/jarvis_app.pyw does, detached so it outlives this script.
        subprocess.Popen(["cmd.exe", "/c", str(LAUNCH_CMD)], cwd=REPO,
                         creationflags=(getattr(subprocess, "DETACHED_PROCESS", 0)
                                        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | NO_WINDOW),
                         close_fds=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def healthy(timeout: float = 90) -> bool:  # a cold start reads Robinhood and Fidelity first
    end = time.time() + timeout
    while time.time() < end:
        try:
            for path in ("/", "/api/tape", "/static/app.js"):
                with urllib.request.urlopen("http://127.0.0.1:8765" + path, timeout=5) as r:
                    if r.status != 200:
                        raise OSError(path)
            return True
        except Exception:
            time.sleep(2)
    return False


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                          creationflags=NO_WINDOW).stdout.strip()


def save_uncommitted() -> Path | None:
    """Copy each modified or new file under WEB_FILES to a timestamped folder next
    to the log, keeping its repo path. Returns the folder, or None if nothing changed."""
    changed = []
    for line in git("status", "--porcelain", "--untracked-files=all", "--", *WEB_FILES).splitlines():
        rel = line[3:].strip().strip('"')
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        if (REPO / rel).is_file():
            changed.append(rel)
    if not changed:
        return None
    dest = LOG.parent / "web_rollback" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    for rel in changed:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, target)
    return dest


def main() -> int:
    if "--detached" not in sys.argv:
        flags = (getattr(subprocess, "DETACHED_PROCESS", 0)
                 | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | NO_WINDOW)
        subprocess.Popen([sys.executable, __file__, "--detached"], cwd=REPO,
                         creationflags=flags, close_fds=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=os.environ.copy())
        print("Restart scheduled: the server restarts in ~5 s, health-checks itself, and rolls "
              "back automatically if it does not come up. Reload the page in ~20 s.")
        return 0
    time.sleep(5)  # let the chat reply that requested this finish streaming
    log(f"restart requested at {git('rev-parse', '--short', 'HEAD')}")
    restart()
    if healthy():
        git("tag", "-f", "web-last-good", "HEAD")
        log("healthy; tagged web-last-good")
        return 0
    good = git("rev-parse", "--short", "web-last-good")
    log(f"UNHEALTHY after restart; restoring web files from web-last-good ({good})")
    if good:
        # Uncommitted edits are work, not junk: copy every changed web file aside
        # before the checkout overwrites it (2026-12-13, a rollback wiped a redesign).
        saved = save_uncommitted()
        if saved:
            log(f"uncommitted web files saved to {saved}")
        git("checkout", "web-last-good", "--", *WEB_FILES)
        restart()
        log("rollback " + ("succeeded" if healthy() else "ALSO FAILED -- needs a human"))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
