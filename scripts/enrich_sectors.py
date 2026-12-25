"""Fill the gaps in the sector map from broker fundamentals.

The SIC-derived map at data/reference/sectors.json classifies most of the
liquid universe and leaves 31.2% of it -- 1,129 names on the 2026-06-30
snapshot -- as UNKNOWN. That residual is larger than any real sector, and
`max_sector_pct` treats it as one bucket, so a book could hold eleven
unclassified names and breach nothing.

Most of that residual is ETFs outside the fund map and foreign issuers with no
SEC filing history, both of which the broker classifies for free. This fetches
them ten at a time and merges the translations in.

Run it against the universe rather than the whole 8,826-symbol file: a sector
lookup only matters for a name that could be traded, and the residual outside
the universe is not worth the calls.

    .\\jarvis.cmd broker authorize          # once, if not already authorized
    .\\.venv\\Scripts\\python.exe scripts\\enrich_sectors.py --dry-run
    .\\.venv\\Scripts\\python.exe scripts\\enrich_sectors.py

Existing entries are never overwritten. SIC is deterministic, offline and
reproducible; the broker's answer is a live third-party opinion that can change
under us, so it fills gaps rather than settling disagreements.
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
from jarvis.providers.broker.oauth import RobinhoodOAuthClient
from jarvis.providers.broker.sectors import (
    DEFAULT_STORE_PATH,
    SectorStore,
    parse_fundamentals_sectors,
)
from jarvis.providers.etf_sectors import fund_sector

BATCH = 10  # the tool's documented maximum


def liquid_universe() -> list[str]:
    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    if not snapshots:
        raise SystemExit("no liquid universe snapshot; run `jarvis.cmd universe refresh`")
    frame = pd.read_parquet(snapshots[-1])
    print(f"universe snapshot: {Path(snapshots[-1]).name}")
    return sorted(
        {str(s).strip().upper() for s in frame.loc[frame["passed"], "symbol"].dropna()}
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="report, write nothing")
    ap.add_argument("--limit", type=int, default=0, help="cap symbols fetched")
    ap.add_argument("--sleep", type=float, default=0.2, help="seconds between calls")
    args = ap.parse_args()

    store = SectorStore.load()
    universe = liquid_universe()

    # A fund's mandate already answers the question for the ETFs, and the store
    # answers it for everything SIC classified. What is left is the real gap.
    missing = [
        s for s in universe if fund_sector(s) is None and store.get(s) is None
    ]
    print(
        f"universe {len(universe)}, classified {len(universe) - len(missing)}, "
        f"missing {len(missing)} ({100.0 * len(missing) / len(universe):.1f}%)"
    )
    if args.limit:
        missing = missing[: args.limit]
    if not missing:
        print("nothing to fetch")
        return 0

    batches = [missing[i : i + BATCH] for i in range(0, len(missing), BATCH)]
    print(f"fetching {len(missing)} symbols in {len(batches)} calls")
    if args.dry_run:
        print("dry run: no calls made, nothing written")
        return 0

    resolved: dict[str, str] = {}
    failures = 0
    oauth = RobinhoodOAuthClient()
    with RobinhoodMcpClient(oauth, allow_writes=False) as client:
        for i, batch in enumerate(batches, 1):
            try:
                payload = client.call_tool(
                    "get_equity_fundamentals", {"symbols": batch}
                )
            except Exception as exc:
                # discard the ones already resolved; report and keep going.
                failures += 1
                print(f"  batch {i}/{len(batches)} failed: {type(exc).__name__}: {exc}")
                continue
            found = parse_fundamentals_sectors(payload)
            resolved.update(found)
            if i % 10 == 0 or i == len(batches):
                print(f"  {i}/{len(batches)} calls, {len(resolved)} resolved")
            time.sleep(args.sleep)

    changed = store.update(resolved)
    print(
        f"\nresolved {len(resolved)} of {len(missing)} "
        f"({100.0 * len(resolved) / len(missing):.1f}%), {changed} new entries"
        + (f", {failures} batches failed" if failures else "")
    )

    if not changed:
        print("no change to write")
        return 0

    # Flat shape, written alongside the record-shaped file the repo already
    # has. `SectorStore.load` reads both.
    out = Path(DEFAULT_STORE_PATH).with_name("sectors_broker.json")
    store_out = SectorStore(resolved)
    store_out.save(out)
    print(f"wrote {len(store_out)} broker-derived sectors to {out}")
    print(
        "loaded automatically as an overlay: the SIC map still wins wherever "
        "it has an opinion, so this only fills gaps"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
