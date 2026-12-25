"""Build the JARVIS map: check jarvis_map.yaml against the code, and enrich it.

jarvis_map.yaml is written by hand: wings, their stage, status, verdict and
files. This script adds what must never be typed by hand, because it would go
stale: which files each pattern actually matches, when each wing was last
touched in git, and how many test files import it. It also enforces the map's
one rule: every Python file under mac/, jarvis/ and scripts/ belongs to exactly
one wing.

    python scripts/build_jarvis_map.py            # report
    python scripts/build_jarvis_map.py --check    # exit 1 on any problem
    python scripts/build_jarvis_map.py --json out.json   # enriched map for a viewer

Read-only apart from --json. No network, no broker.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
MAP_FILE = REPO / "jarvis_map.yaml"

# Every .py under these roots must belong to a wing.
MAPPED_ROOTS = ("mac/", "jarvis/", "scripts/")
# Test code is counted against wings, not mapped into them.
TEST_ROOTS = ("tests/", "mac/tests/")

STATUSES = {"active", "gated", "dormant", "retired"}
VERDICTS = {
    "tool", "adopted", "partly_supported", "in_test",
    "tested_failed", "measured", "untested",
}
REQUIRED = ("id", "name", "stage", "status", "verdict", "summary", "files")
STALE_DAYS = 30


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unmapped: list[str] = field(default_factory=list)


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """`**` crosses folders, `*` and `?` stay inside one path segment."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def tracked_files(repo: Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files"], cwd=repo, capture_output=True, text=True, check=True
    )
    return [line for line in result.stdout.splitlines() if line]


def is_test(path: str) -> bool:
    return path.startswith(TEST_ROOTS) or "/tests/" in path


def must_be_mapped(path: str) -> bool:
    return path.endswith(".py") and path.startswith(MAPPED_ROOTS) and not is_test(path)


def last_touched(repo: Path, files: list[str]) -> str | None:
    if not files:
        return None
    result = subprocess.run(
        ["git", "log", "-1", "--format=%cs", "--", *files],
        cwd=repo, capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() or None


def import_names(path: str) -> list[str]:
    """Names a test would import this file by."""
    if not path.endswith(".py"):
        return []
    stem = path[:-3]
    if stem.endswith("/__init__"):
        stem = stem[: -len("/__init__")]
    dotted = stem.replace("/", ".")
    if "." not in dotted:                          # a root package's __init__
        return [dotted]
    if path.startswith("mac/"):
        return [dotted.split(".", 1)[1]]          # mac tools import flat: `import dcf`
    if path.startswith("scripts/"):
        return [dotted, dotted.split(".", 1)[1]]  # scripts.x or x
    return [dotted]                                # jarvis.research.ledger


def tests_importing(names: list[str], test_sources: dict[str, str]) -> int:
    if not names:
        return 0
    alternatives = "|".join(re.escape(n) for n in names)
    pattern = re.compile(
        rf"^\s*(?:from\s+(?:{alternatives})(?:\s|\.)|import\s+(?:{alternatives})\b)",
        re.MULTILINE,
    )
    return sum(1 for text in test_sources.values() if pattern.search(text))


def build(repo: Path = REPO, map_file: Path = MAP_FILE, today: dt.date | None = None):
    today = today or dt.date.today()
    data = yaml.safe_load(map_file.read_text(encoding="utf-8"))
    report = Report()

    stages = {s["id"]: s for s in data.get("stages", [])}
    wings = data.get("wings", [])
    files = tracked_files(repo)
    test_sources = {
        f: (repo / f).read_text(encoding="utf-8", errors="replace")
        for f in files
        if f.endswith(".py") and is_test(f) and (repo / f).exists()
    }

    owner: dict[str, list[str]] = {}
    seen_ids: set[str] = set()
    for wing in wings:
        wid = wing.get("id", "?")
        for key in REQUIRED:
            if not wing.get(key):
                report.errors.append(f"{wid}: missing '{key}'")
        if wid in seen_ids:
            report.errors.append(f"{wid}: duplicate wing id")
        seen_ids.add(wid)
        if wing.get("stage") not in stages:
            report.errors.append(f"{wid}: unknown stage '{wing.get('stage')}'")
        if wing.get("status") not in STATUSES:
            report.errors.append(f"{wid}: unknown status '{wing.get('status')}'")
        if wing.get("verdict") not in VERDICTS:
            report.errors.append(f"{wid}: unknown verdict '{wing.get('verdict')}'")

        matched: list[str] = []
        for pattern in wing.get("files") or []:
            rx = glob_to_regex(pattern)
            hits = [f for f in files if rx.match(f) and not is_test(f)]
            if not hits:
                report.warnings.append(f"{wid}: pattern matches nothing: {pattern}")
            matched.extend(hits)
        matched = sorted(set(matched))
        for f in matched:
            owner.setdefault(f, []).append(wid)

        touched = last_touched(repo, matched)
        names = [n for f in matched for n in import_names(f)]
        wing["_files"] = matched
        wing["_n_files"] = len(matched)
        wing["_last_touched"] = touched
        wing["_tests"] = tests_importing(names, test_sources)
        wing["_stale"] = bool(
            touched
            and wing.get("status") == "active"
            and (today - dt.date.fromisoformat(touched)).days > STALE_DAYS
        )
        for doc in wing.get("docs") or []:
            if not (repo / doc).exists():
                report.warnings.append(f"{wid}: doc not found: {doc}")

    # `feeds` draws the arrows on the Map page: each must name a real wing.
    for wing in wings:
        feeds = wing.get("feeds") or []
        if not isinstance(feeds, list):
            report.errors.append(f"{wing.get('id', '?')}: 'feeds' must be a list of wing ids")
            continue
        for target in feeds:
            if target not in seen_ids:
                report.errors.append(f"{wing.get('id', '?')}: feeds unknown wing '{target}'")
            elif target == wing.get("id"):
                report.errors.append(f"{target}: feeds itself")

    for f, owners in sorted(owner.items()):
        if len(owners) > 1 and must_be_mapped(f):
            report.errors.append(f"{f}: in more than one wing ({', '.join(owners)})")
    report.unmapped = sorted(f for f in files if must_be_mapped(f) and f not in owner)
    for f in report.unmapped:
        report.errors.append(f"{f}: belongs to no wing (add it to jarvis_map.yaml)")

    data["_generated"] = today.isoformat()
    return data, report


def render(data: dict, report: Report) -> str:
    lines = [f"JARVIS map, built {data['_generated']}", ""]
    order = {s["id"]: s.get("order", 99) for s in data["stages"]}
    names = {s["id"]: s["name"] for s in data["stages"]}
    current = None
    for wing in sorted(data["wings"], key=lambda w: (order.get(w["stage"], 99), w["id"])):
        if wing["stage"] != current:
            current = wing["stage"]
            lines.append(f"== {names.get(current, current)}")
        flag = "  STALE" if wing["_stale"] else ""
        lines.append(
            f"  {wing['name']:<44} {wing['status']:<8} {wing['verdict']:<17}"
            f" {wing['_n_files']:>3} files {wing['_tests']:>3} tests"
            f"  last {wing['_last_touched'] or '-'}{flag}"
        )
    lines.append("")
    total = sum(w["_n_files"] for w in data["wings"])
    lines.append(f"{len(data['wings'])} wings, {total} files mapped, {len(report.unmapped)} unmapped.")
    for title, items in (("ERRORS", report.errors), ("WARNINGS", report.warnings)):
        if items:
            lines.append(f"{title} ({len(items)}):")
            lines.extend(f"  - {item}" for item in items)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 on any error")
    parser.add_argument("--json", type=Path, help="write the enriched map here")
    args = parser.parse_args(argv)

    data, report = build()
    print(render(data, report))
    if args.json:
        args.json.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 1 if (args.check and report.errors) else 0


if __name__ == "__main__":
    sys.exit(main())
