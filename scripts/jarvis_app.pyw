r"""JARVIS desktop launcher: start the web server if it is down, then open the app.

    pythonw scripts\jarvis_app.pyw            # what the desktop/Start-menu shortcut runs
    python  scripts\jarvis_app.pyw --install  # (re)create those shortcuts

The web app (scripts/paper_live.py, http://127.0.0.1:8765, local only) used to
be started at logon by the "JARVIS paper live" scheduled task. That task is
disabled, so this launcher starts the server on demand instead -- the same
command the task ran (scripts/paper_live.cmd), fully detached so it keeps
running after this launcher exits -- and opens the site in its own app window
(Edge or Chrome --app mode: no tabs, no address bar).

Read-only with respect to trading: it starts the web server and a browser
window, nothing else.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8765/"
CODE = Path(__file__).resolve().parents[1]
JARVIS = Path(r"C:\Users\you\jarvis")
LIVE_LOG = JARVIS / "data" / "paper" / "logs" / "live.txt"
LAUNCH_CMD = CODE / "scripts" / "paper_live.cmd"
ICON_PNG = CODE / "scripts" / "web" / "icon-512.png"
ICON_ICO = JARVIS / "data" / "paper" / "jarvis.ico"
BROWSERS = [
    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft/Edge/Application/msedge.exe",
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google/Chrome/Application/chrome.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DETACHED = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def up(timeout: float = 3) -> bool:
    try:
        with urllib.request.urlopen(URL, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def start_server() -> None:
    subprocess.Popen(["cmd.exe", "/c", str(LAUNCH_CMD)], cwd=str(CODE),
                     creationflags=DETACHED | NO_WINDOW, close_fds=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_up(seconds: float = 60) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if up():
            return True
        time.sleep(1.5)
    return False


def open_window() -> None:
    for exe in BROWSERS:
        if exe.is_file():
            subprocess.Popen([str(exe), f"--app={URL}"], close_fds=True)
            return
    os.startfile(URL)  # no Edge/Chrome found: default browser, ordinary tab


def message(text: str) -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "JARVIS", 0x10)
    except Exception:
        print(text, file=sys.stderr)


def tail(path: Path, n: int = 12) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


def run() -> int:
    if not up():
        start_server()
        if not wait_up():
            message("The JARVIS web server did not start within 60 seconds.\n\n"
                    f"Last lines of {LIVE_LOG}:\n\n{tail(LIVE_LOG)}")
            return 1
    open_window()
    return 0


def make_icon() -> Path | None:
    try:
        from PIL import Image
        ICON_ICO.parent.mkdir(parents=True, exist_ok=True)
        Image.open(ICON_PNG).save(ICON_ICO, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
        return ICON_ICO
    except Exception:
        return None


def install() -> int:
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.is_file():
        pythonw = Path(sys.executable)
    icon = make_icon()
    # Ask Windows for the real folders: the Desktop may be redirected (OneDrive).
    # Named "JARVIS App" so it never overwrites an existing "Jarvis" shortcut.
    for folder in ("Desktop", "Programs"):
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            f"(New-Object -ComObject WScript.Shell).SpecialFolders('{folder}')"],
                           capture_output=True, text=True, creationflags=NO_WINDOW)
        lnk = Path(r.stdout.strip()) / "JARVIS App.lnk"
        ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}');"
              "$s.TargetPath='{exe}';$s.Arguments='\"{script}\"';$s.WorkingDirectory='{cwd}';"
              "$s.Description='JARVIS web app (starts the local server if needed)';"
              "{icon}$s.Save()").format(lnk=lnk, exe=pythonw, script=Path(__file__).resolve(), cwd=CODE,
                                       icon=f"$s.IconLocation='{icon}';" if icon else "")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                           creationflags=NO_WINDOW)
        print(("created " if r.returncode == 0 else "FAILED ") + str(lnk) + (r.stderr.strip() and f"\n{r.stderr.strip()}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(install() if "--install" in sys.argv else run())
