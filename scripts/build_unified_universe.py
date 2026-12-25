"""Build config/unified_universe.json: the one stock universe for JARVIS and the Mac tools.

Union of (a) the S&P 1500 constituents the Mac scanner loads and (b) the names the
jarvis factor screen passes. Each ticker records which source(s) it came from, so
nothing is hidden. Liquidity and price filters stay where they were: each stack still
applies its own at scan time. This file only fixes WHICH names are in scope.

    python scripts/build_unified_universe.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "config" / "unified_universe.json"


def norm(sym: str) -> str:
    return str(sym).upper().strip().replace(".", "-")


def mac_constituents() -> tuple[dict[str, dict], dict]:
    sys.path.insert(0, str(REPO / "mac"))
    import universe as mac_universe

    records, counts = mac_universe.load_sp1500_records()
    return {norm(r["ticker"]): r for r in records}, counts


def jarvis_screen_names() -> set[str]:
    import pandas as pd

    from jarvis.cli.main import _layer
    from jarvis.research.screen import factor_screen

    layer = _layer(argparse.Namespace(data=None))
    sectors = json.loads((layer.data / "reference/sectors.json").read_text(encoding="utf-8"))
    snap = pd.read_parquet(layer.data / "panels/apex_snapshot.parquet")

    def frames(sym):
        f = layer.bars.read(sym, adjustment="total_return")
        return None if f is None or f.empty else f

    scr = factor_screen(snap, frames, sectors, today=layer.today)
    return {norm(s) for s in scr.index}


def main() -> int:
    sys.path.insert(0, str(REPO))
    mac, counts = mac_constituents()
    jv = jarvis_screen_names()
    if not mac or not jv:
        print("refusing to write: one source came back empty "
              f"(mac={len(mac)}, jarvis={len(jv)})", file=sys.stderr)
        return 1
    names = {}
    for t in sorted(set(mac) | jv):
        src = [s for s, ok in (("sp1500", t in mac), ("jarvis_screen", t in jv)) if ok]
        rec = mac.get(t, {})
        names[t] = {"name": rec.get("name", ""), "sector": rec.get("sector", ""), "sources": src}
    blob = {"date": date.today().isoformat(), "count": len(names),
            "source_counts": {"sp1500": len(mac), "jarvis_screen": len(jv),
                              "both": len(set(mac) & jv), **counts},
            "rule": "union of S&P 1500 constituents and the jarvis factor-screen universe",
            "names": names}
    OUT.write_text(json.dumps(blob, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)}: {len(names)} names", blob["source_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
