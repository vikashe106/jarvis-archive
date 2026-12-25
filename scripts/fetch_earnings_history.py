"""Build a historical earnings archive from the broker calendar.

The calendar tool answers 31 days at a time and reaches back at least five
years, so a few dozen read-only calls buy a research dataset the project has
never had: roughly 5,000 reports a month with estimated and actual EPS, which
is the raw material for a post-earnings-drift study.

Windows are stored raw, one file per window, and existing files are skipped.
The archive is append-only in practice: a window already fetched is never
re-requested, so a later run cannot silently replace history with a revised
view of it.

Run:

    .\\.venv\\Scripts\\python.exe scripts\\fetch_earnings_history.py --years 5
    .\\.venv\\Scripts\\python.exe scripts\\fetch_earnings_history.py --years 5 --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.providers.broker.mcp_client import RobinhoodMcpClient

OUT = Path("data/events/earnings")
WINDOW = 31  # the tool's documented maximum


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=float, default=5.0)
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    end = dt.date.fromisoformat(args.end)
    windows: list[dt.date] = []
    start = end - dt.timedelta(days=int(args.years * 365))
    cursor = start
    while cursor <= end:
        windows.append(cursor)
        cursor += dt.timedelta(days=WINDOW)

    OUT.mkdir(parents=True, exist_ok=True)
    todo = [w for w in windows if not (OUT / f"{w.isoformat()}.json").exists()]
    print(f"{len(windows)} windows from {start} to {end}; {len(todo)} to fetch")
    if args.dry_run:
        return 0
    if not todo:
        print("archive complete")
        return 0

    fetched = rows_total = failures = 0
    with RobinhoodMcpClient(allow_writes=False) as client:
        for i, window in enumerate(todo, 1):
            try:
                payload = client.get_earnings_calendar(
                    start_date=window.isoformat(), days=WINDOW
                )
            except Exception as exc:
                failures += 1
                print(f"  {window}: {type(exc).__name__}: {exc}")
                continue

            rows = (payload.get("data", payload) or {}).get("results", [])
            (OUT / f"{window.isoformat()}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            fetched += 1
            rows_total += len(rows)
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {rows_total:,} rows")
            time.sleep(args.sleep)

    print(f"\nfetched {fetched} windows, {rows_total:,} rows, {failures} failures")
    print(f"archive: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
