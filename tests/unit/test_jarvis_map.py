"""The JARVIS map stays complete: every module belongs to exactly one wing."""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "build_jarvis_map", REPO / "scripts" / "build_jarvis_map.py"
)
bjm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bjm  # dataclasses look the module up by name
_spec.loader.exec_module(bjm)


def test_real_map_has_no_errors():
    """Fails when a new module is added without a wing, or lands in two wings."""
    _, report = bjm.build()
    assert report.errors == []


@pytest.mark.parametrize(
    ("pattern", "path", "hit"),
    [
        ("mac/webull_*.py", "mac/webull_adapter.py", True),
        ("mac/webull_*.py", "mac/sub/webull_x.py", False),
        ("jarvis/risk/**", "jarvis/risk/manager.py", True),
        ("jarvis/risk/**", "jarvis/riskier.py", False),
        ("scripts/test_h_?.py", "scripts/test_h_a.py", True),
    ],
)
def test_glob_to_regex(pattern, path, hit):
    assert bool(bjm.glob_to_regex(pattern).match(path)) is hit


def test_import_names():
    assert bjm.import_names("mac/dcf.py") == ["dcf"]
    assert bjm.import_names("jarvis/research/ledger.py") == ["jarvis.research.ledger"]
    assert bjm.import_names("jarvis/risk/__init__.py") == ["jarvis.risk"]
    assert bjm.import_names("scripts/__init__.py") == ["scripts"]
    assert bjm.import_names("scripts/web/app.js") == []


def _repo(tmp_path: Path, files: dict[str, str], map_text: str) -> Path:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    (tmp_path / "jarvis_map.yaml").write_text(map_text, encoding="utf-8")
    when = "2026-01-01T00:00:00"
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    run = lambda *a: subprocess.run(a, cwd=tmp_path, check=True, capture_output=True, env=env)  # noqa: E731
    run("git", "init", "-q")
    run("git", "add", "-A")
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return tmp_path


MAP = """
stages: [{id: data, name: Data}]
wings:
  - {id: a, name: A, stage: data, status: active, verdict: tool, summary: s,
     files: ["mac/one.py", "mac/*.py"]}
  - {id: b, name: B, stage: nope, status: live, verdict: tool, summary: s,
     files: ["mac/one.py", "mac/ghost.py"]}
"""


def test_build_flags_overlap_unmapped_and_bad_fields(tmp_path):
    repo = _repo(
        tmp_path,
        {
            "mac/one.py": "x = 1\n",
            "jarvis/loose.py": "x = 2\n",
            "mac/tests/test_one.py": "import one\n",
        },
        MAP,
    )
    data, report = bjm.build(repo, repo / "jarvis_map.yaml", today=dt.date(2026, 3, 1))
    errors = "\n".join(report.errors)
    assert "mac/one.py: in more than one wing (a, b)" in errors
    assert "jarvis/loose.py: belongs to no wing" in errors
    assert "b: unknown stage 'nope'" in errors
    assert "b: unknown status 'live'" in errors
    assert any("matches nothing: mac/ghost.py" in w for w in report.warnings)
    assert report.unmapped == ["jarvis/loose.py"]

    wing_a = data["wings"][0]
    assert wing_a["_files"] == ["mac/one.py"]      # test files are never mapped
    assert wing_a["_tests"] == 1
    assert wing_a["_stale"] is True                 # active, untouched > 30 days


FEEDS_MAP = """
stages: [{id: data, name: Data}]
wings:
  - {id: a, name: A, stage: data, status: active, verdict: tool, summary: s,
     files: ["mac/*.py"], feeds: [b, ghost, a]}
  - {id: b, name: B, stage: data, status: active, verdict: tool, summary: s,
     files: ["jarvis/*.py"], feeds: c}
"""


def test_feeds_must_name_real_wings(tmp_path):
    """The Map page's arrows come from `feeds`; a typo must fail the check."""
    repo = _repo(tmp_path, {"mac/one.py": "x = 1\n", "jarvis/two.py": "x = 2\n"}, FEEDS_MAP)
    _, report = bjm.build(repo, repo / "jarvis_map.yaml", today=dt.date(2026, 3, 1))
    errors = "\n".join(report.errors)
    assert "a: feeds unknown wing 'ghost'" in errors
    assert "a: feeds itself" in errors
    assert "b: 'feeds' must be a list of wing ids" in errors
    assert "feeds unknown wing 'b'" not in errors


def test_real_map_flow_is_connected():
    """Every wing on the main line hands its output on, except the last stage."""
    data, _ = bjm.build()
    main = [w for w in data["wings"] if w["stage"] not in ("research", "platform", "review")
            and w["status"] in ("active", "gated")]
    assert main and all(w.get("feeds") for w in main)
