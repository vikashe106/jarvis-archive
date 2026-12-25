"""The one stock universe shared by the jarvis package and the Mac tools.

The list lives in config/unified_universe.json (built by scripts/build_unified_universe.py,
committed so every machine reads the same one). It fixes WHICH names are in scope; each
stack still applies its own price and liquidity filters when it scans.
"""
from __future__ import annotations

import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "config" / "unified_universe.json"


def load(path: Path = PATH) -> dict:
    """The universe blob, or {} if the file is absent."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def symbols(path: Path = PATH) -> list[str]:
    return sorted(load(path).get("names", {}))


def coverage(have_data: set[str], path: Path = PATH) -> dict:
    """How much of the universe a data store can actually screen.

    `missing` are in scope but have no price history here, so a screen cannot rank
    them. They are reported, never imputed or silently dropped."""
    syms = set(symbols(path))
    return {"total": len(syms), "screenable": len(syms & have_data),
            "missing": sorted(syms - have_data)}
