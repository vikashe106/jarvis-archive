"""Where JARVIS's data lives, independent of the working directory.

Scheduled tasks start in their own log folders, so a path like
Path("data/reference/betas.json") resolved against the CWD found nothing -- and
the cluster, beta and sector limits and the earnings blackout all degrade
permissively when their file is missing. From 2026-09-23 to 09-25 every paper
run gated entries with no clusters, no betas and every sector UNKNOWN.

$JARVIS_DATA_ROOT wins (the task wrappers set it to the one real data folder,
which also lives outside any code release); otherwise the package's own data/.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    env = os.environ.get("JARVIS_DATA_ROOT")
    return Path(env) if env else PACKAGE_ROOT / "data"


def reference(name: str) -> Path:
    return data_root() / "reference" / name
