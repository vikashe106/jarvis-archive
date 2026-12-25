r"""Restart the JARVIS web server safely; roll back if it does not come back.

    python scripts/web_restart.py            # detaches itself and returns at once

The "Ask JARVIS" chat runs INSIDE the web server, so it cannot restart the
server in the foreground without killing itself mid-reply. This script
re-launches itself fully detached, waits a few seconds for the reply to
finish, restarts the "JARVIS paper live" task and health-checks the site.

  healthy   -> the current commit is tagged `web-last-good`
  unhealthy -> the web files are restored from `web-last-good`, the server is
               restarted again, and the failure is written to the log

So a broken edit made from the website cannot leave the operator locked out.
Log: C:\Users\you\jarvis\data\paper\logs\web_restart.log
"""

from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG = Path(r"C:\Users\you\jarvis\data\paper\logs\web_restart.log")
TASK = "JARVIS paper live"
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


def restart() -> None:
    ps(f"Stop-ScheduledTask -TaskName '{TASK}' -ErrorAction SilentlyContinue; "
       "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
       "Where-Object { $_.CommandLine -like '*paper_live.py*' } | "
       "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; "
       f"Start-ScheduledTask -TaskName '{TASK}'")


def healthy(timeout: float = 45) -> bool:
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
        git("checkout", "web-last-good", "--", *WEB_FILES)
        restart()
        log("rollback " + ("succeeded" if healthy() else "ALSO FAILED -- needs a human"))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
