"""One paper runner at a time, across processes.

Two runners reading the same account and ledger before either sends can both
decide the same entry is due and both send it: the durable reservations stop a
second PENDING row, but not a second order once the first is acknowledged. The
scheduled task refuses overlapping instances, but a manual run, a Controls
action or a task re-registration does not go through that setting.

The lock is an OS byte-range lock on a separate file. The OS releases it when
the handle closes or the process dies, so a crashed runner never leaves a stale
lock behind, and no timestamp or PID heuristic is needed.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path


class RunnerBusy(RuntimeError):
    """Another process holds the runner lock."""


@contextmanager
def exclusive_runner(path: Path) -> Iterator[None]:
    """Hold an exclusive, non-blocking lock for the whole run, or raise RunnerBusy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RunnerBusy(f"another runner holds {path.name}") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                with suppress(OSError):  # closing the handle releases it anyway
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
