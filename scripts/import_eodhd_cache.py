"""Load cached EODHD JSON into a bar store, offline. Research data only.

    python scripts/import_eodhd_cache.py --cache ~/.eodhd_cache --out DATA_ROOT

Writes DATA_ROOT/historical/daily/<SYMBOL>.parquet. Point the signal lab at it
with JARVIS_DATA_ROOT=DATA_ROOT. Two cache directories are spliced per symbol:
`eod` (2015-06 to 2023-12) up to and including the first session of
`eod_oos2023` (2022-06 onward), and `eod_oos2023` after that. Each file is
converted on its own, because the two were adjusted to different bases, and
the earlier segment's volume is also divided by any split in the later one,
since both were fetched after those splits and are adjusted for them.

No network, no credentials, no broker. A file that cannot be converted
faithfully is skipped and counted, never guessed at.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from jarvis.research.signal_lab.cache_import import (
    CacheImportError,
    cache_rows_to_frame,
)
from jarvis.storage.bars import BarRepository

SEGMENTS = ("eod", "eod_oos2023")


def _load(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    return cache_rows_to_frame(rows if isinstance(rows, list) else [])


def splice(early: pd.DataFrame | None, late: pd.DataFrame | None) -> pd.DataFrame:
    if early is None or early.empty:
        return late if late is not None else pd.DataFrame()
    if late is None or late.empty:
        return early
    junction = late["date"].iloc[0]
    head = early[early["date"] <= junction].copy()
    tail = late[late["date"] > junction]
    later_splits = float(tail["split_factor"].prod())
    head["volume"] = head["volume"] / later_splits
    return pd.concat([head, tail], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, default=Path.home() / ".eodhd_cache")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    names = sorted({p.stem for seg in SEGMENTS for p in (args.cache / seg).glob("*.json")})
    repo = BarRepository(args.out / "historical")
    counts: Counter = Counter()
    for name in names:
        symbol = name.upper()
        if "_OLD" in symbol or not symbol.replace("-", "").replace(".", "").isalnum():
            counts["skipped_not_a_listing"] += 1
            continue
        try:
            early = _load(args.cache / "eod" / f"{name}.json")
            late = _load(args.cache / "eod_oos2023" / f"{name}.json")
        except (CacheImportError, json.JSONDecodeError) as exc:
            counts[f"refused: {exc}"] += 1
            continue
        frame = splice(early, late)
        if frame.empty:
            counts["empty"] += 1
            continue
        repo.write(symbol.replace(".", "-"), frame)
        counts["written"] += 1
    for reason, n in sorted(counts.items()):
        print(f"  {reason:<70} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
