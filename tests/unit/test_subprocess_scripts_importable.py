"""Every script the scheduler launches must be able to import the package.

The scheduler runs these as subprocesses by ABSOLUTE path. Python then puts the
script's own directory -- `scripts/` -- on sys.path, and not the repo root, so
`import jarvis` raises ModuleNotFoundError before a single line of the file
executes. It works when run by hand from the repo root, which is exactly why it
went unnoticed.

build_apex_snapshot.py lacked the guard. That was the THIRD independent reason
its scheduled job had never run: the dict-return bug aborted the tick before
reaching it, the WakeToRun=False sleep window meant it was rarely reached at
all, and had it been reached it would have died here. Every other script
launched this way already had the insert.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCHEDULER = REPO / "scripts/run_scheduler.py"


def _launched_by_the_scheduler() -> list[str]:
    """Script filenames the scheduler passes to subprocess.run."""
    source = SCHEDULER.read_text(encoding="utf-8")
    return sorted(set(re.findall(r'REPO / "scripts/([A-Za-z0-9_]+\.py)"', source)))


def test_the_scheduler_launches_scripts_we_know_about():
    """A guard on the guard: if this finds nothing, the test below is vacuous."""
    found = _launched_by_the_scheduler()
    assert found, "no subprocess scripts found; has the invocation style changed?"
    assert "build_apex_snapshot.py" in found


@pytest.mark.parametrize("name", _launched_by_the_scheduler())
def test_each_launched_script_puts_the_repo_root_on_sys_path(name):
    path = REPO / "scripts" / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    source = path.read_text(encoding="utf-8")

    if "import jarvis" not in source and "from jarvis" not in source:
        pytest.skip(f"{name} does not import the package")

    assert "sys.path.insert" in source, (
        f"{name} imports jarvis but never puts the repo root on sys.path. "
        "The scheduler runs it by absolute path, so Python will put scripts/ "
        "on the path instead and the import will fail."
    )
