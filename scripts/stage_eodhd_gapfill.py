"""EODHD refresh of the daily bar store: staged by default, the store only on request.

    # stage (default): writes only under --staging, never the store
    python scripts/stage_eodhd_gapfill.py --staging C:/Users/you/jarvis-staging/historical \
        --env-file C:/Users/you/jarvis/.env [--bulk] [--max-calls 15000] [--limit N] [--dry-run]

    # write the operational store (the nightly job's path; operator-approved only)
    python scripts/stage_eodhd_gapfill.py --into-store --bulk --env-file ...

Universe: the passed symbols of the newest dated liquid-universe snapshot, plus
SPY. Reads `$JARVIS_DATA_ROOT/historical/daily`. `--bulk` takes one bulk day
(~100 EODHD credits, plus two bulk corporate-action calls) for every symbol one
session short with no split or dividend, and the validated per-symbol window
for the rest. Not scheduled by this script.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from jarvis.core.clock import utc_now
from jarvis.paths import data_root
from jarvis.storage.gapfill import (
    CALLS_PER_SYMBOL,
    gap_fill,
    last_completed_session,
    refresh,
    write_manifest,
)


def refuses_staging(staging: Path, data: Path) -> bool:
    """True when `staging` is the data folder, inside it, or contains it."""
    return staging == data or data in staging.parents or staging in data.parents


def universe(data: Path) -> tuple[str, list[str]]:
    snaps = sorted((data / "reference/liquid_universe").glob("*.parquet"))
    if not snaps:
        raise SystemExit("no dated liquid-universe snapshot")
    frame = pd.read_parquet(snaps[-1])
    syms = sorted({str(s).strip().upper() for s in frame.loc[frame["passed"], "symbol"].dropna()})
    return snaps[-1].stem, ["SPY", *[s for s in syms if s != "SPY"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--staging", type=Path)
    where.add_argument("--into-store", action="store_true",
                       help="write data/historical/daily itself (operator-approved only)")
    ap.add_argument("--bulk", action="store_true")
    ap.add_argument("--wide", action="store_true",
                    help="also every SEC-registered stock >= $3 and >= $1M/day "
                         "(jarvis/storage/wide_universe.py), not just the liquid snapshot")
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--max-calls", type=int, default=15_000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    data = data_root()
    store = (data / "historical/daily").resolve()
    if args.into_store:
        write_root, manifest_root = store.parent, data / "live"
    else:
        write_root = manifest_root = args.staging.resolve()
        if refuses_staging(write_root, data.resolve()):
            raise SystemExit("refusing: staging must be outside the operational data folder")

    as_of, symbols = universe(data)
    if args.wide:
        from jarvis.storage.wide_universe import refresh_symbols

        symbols = refresh_symbols(data, utc_now().date())
        as_of += " + wide"
    if args.limit:
        symbols = symbols[: args.limit]
    now = utc_now()
    end = last_completed_session(now)
    print(f"universe snapshot {as_of}: {len(symbols)} symbols; target session {end}; "
          f"writing {'the STORE' if args.into_store else 'staging'}")
    if args.dry_run:
        print(f"dry run: at most {len(symbols) * CALLS_PER_SYMBOL} per-symbol EODHD calls"
              f"{' + 3 bulk calls' if args.bulk else ''}; budget {args.max_calls}")
        return 0

    from jarvis.config import Settings
    from jarvis.providers.market.eodhd import EodhdClient

    settings = Settings(_env_file=str(args.env_file)) if args.env_file else Settings()

    async def run():
        async with EodhdClient(settings) as client:
            if not client.credential:
                raise SystemExit("EODHD access UNKNOWN (no key)")
            if args.bulk:
                return await refresh(client, symbols, store, write_root, now,
                                     max_calls=args.max_calls)
            return await gap_fill(client, symbols, store, write_root, end,
                                  max_calls=args.max_calls)

    report = asyncio.run(run())
    manifest = write_manifest(report, manifest_root, utc_now().isoformat())
    for k, v in report.summary().items():
        print(f"{k}: {v}")
    print(f"manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
