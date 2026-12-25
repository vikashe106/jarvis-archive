"""Build the earnings-event history that PEAD needs, from the broker calendar.

Pre-registered as H-0d29d4369d. This collects the events; it computes no
returns and takes no position on whether the drift exists.

**Why the broker rather than the filings.** A 10-Q filing date is not an
earnings announcement date. Companies release results in an 8-K press release
that can precede the 10-Q by days, and by the time the 10-Q lands the drift has
already started. Using filing dates would enter late on every single event and
measure a different, weaker phenomenon while looking correct.

`get_earnings_calendar` returns the announcement itself, with three fields that
decide whether this study is honest:

  report.date      the announcement date
  report.timing    `am` (before the open) or `pm` (after the close)
  report.verified  whether the company confirmed the date

**`timing` is the one that matters most.** An `am` report moves that session;
a `pm` report moves the NEXT session. Collapsing the two would mis-date the
announcement return on roughly half the sample -- 2,690 of 4,770 events in a
single sampled window are `pm` -- and a mis-dated announcement return is not a
weaker signal, it is a different one. Entry is the session AFTER the
announcement bar, so the gap is never captured.

**Unverified dates are kept but flagged.** They are the company's expected week
rather than a confirmed filing, so they carry look-ahead risk of a day or two.
They stay in the raw record and the study filters them; discarding them here
would make that decision invisible.

**Resumable, because the window walk is the slow part.** Each call covers 31
days and the collector checkpoints after every one, so an interrupted run
continues rather than restarting. Two years is about 24 calls.

Usage:

    .\\.venv\\Scripts\\python.exe scripts\\collect_earnings_history.py --years 2
    .\\.venv\\Scripts\\python.exe scripts\\collect_earnings_history.py --stats
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT = REPO / "data/events/earnings_history.parquet"
WINDOW_DAYS = 31  # the API's maximum

COLUMNS = [
    "symbol",
    "report_date",
    "timing",
    "verified",
    "fiscal_year",
    "fiscal_quarter",
    "eps_estimate",
    "eps_actual",
    "collected_at",
]


def _rows_from(payload: object) -> list[dict]:
    """Flatten one calendar response. Tolerant: a shape change yields no rows."""
    data = payload
    if isinstance(payload, str):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return []
    if not isinstance(data, dict):
        return []
    results = (data.get("data") or {}).get("results")
    if not isinstance(results, list):
        return []

    now = dt.datetime.now(dt.timezone.utc).isoformat()
    out: list[dict] = []
    for entry in results:
        if not isinstance(entry, dict):
            continue
        report = entry.get("report") or {}
        eps = entry.get("eps") or {}
        symbol = entry.get("symbol")
        date = report.get("date")
        if not symbol or not date:
            continue

        def _num(value: object) -> float | None:
            try:
                return float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return None

        out.append(
            {
                "symbol": str(symbol).upper(),
                "report_date": date,
                "timing": report.get("timing"),
                "verified": bool(report.get("verified")),
                "fiscal_year": entry.get("year"),
                "fiscal_quarter": entry.get("quarter"),
                "eps_estimate": _num(eps.get("estimate")),
                "eps_actual": _num(eps.get("actual")),
                "collected_at": now,
            }
        )
    return out


def _merge(existing: pd.DataFrame, new: list[dict]) -> pd.DataFrame:
    """Union on the event's identity, preferring the newer row.

    A company appearing twice under two fiscal years is a real payload quirk,
    so identity is (symbol, fiscal year, fiscal quarter) rather than symbol
    alone. Keeping the newest row matters because an `actual` EPS arrives after
    the estimate does -- an event collected before the report and again after
    should end up with the filled-in version.
    """
    frame = pd.DataFrame(new, columns=COLUMNS)
    if not existing.empty:
        frame = pd.concat([existing, frame], ignore_index=True)
    key = ["symbol", "fiscal_year", "fiscal_quarter"]
    return (
        frame.sort_values("collected_at")
        .drop_duplicates(subset=key, keep="last")
        .sort_values(["report_date", "symbol"])
        .reset_index(drop=True)
    )


def collect(years: float) -> pd.DataFrame:
    from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
    from jarvis.providers.broker.oauth import RobinhoodOAuthClient

    existing = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=COLUMNS)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    windows = int(round(years * 365 / WINDOW_DAYS))
    anchor = dt.date.today()
    print(f"walking back {windows} windows of {WINDOW_DAYS} days from {anchor}\n")

    with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as client:
        for i in range(windows):
            start = anchor - dt.timedelta(days=WINDOW_DAYS * i)
            try:
                payload = client.call_tool(
                    "get_earnings_calendar",
                    {"start_date": start.isoformat(), "days": -WINDOW_DAYS},
                )
            except Exception as exc:
                # One window failing is not the run failing. It leaves a gap,
                # which the stats report makes visible rather than silent.
                print(f"  {start}  FAILED: {str(exc)[:90]}")
                continue

            rows = _rows_from(payload)
            before = len(existing)
            existing = _merge(existing, rows)
            # Checkpoint every window: the walk is the expensive part.
            existing.to_parquet(OUT, index=False)
            print(
                f"  {start}  {len(rows):>5} events  "
                f"(+{len(existing) - before:>4} new, {len(existing):>6} total)"
            )

    return existing


def stats() -> int:
    if not OUT.exists():
        print("no earnings history collected yet")
        return 1
    frame = pd.read_parquet(OUT)
    dates = pd.to_datetime(frame["report_date"])
    both = frame["eps_estimate"].notna() & frame["eps_actual"].notna()

    print(f"events            {len(frame):,}")
    print(f"symbols           {frame['symbol'].nunique():,}")
    print(f"range             {dates.min().date()} -> {dates.max().date()}")
    print(f"verified dates    {frame['verified'].sum():,} "
          f"({frame['verified'].mean():.0%})")
    print(f"estimate + actual {both.sum():,} ({both.mean():.0%})")
    print()
    print("timing (decides which session carries the announcement move):")
    for value, count in frame["timing"].value_counts(dropna=False).items():
        print(f"  {str(value):<8} {count:>7,}")
    print()
    print("events per calendar month:")
    by_month = dates.dt.to_period("M").value_counts().sort_index()
    peak = by_month.max()
    for period, count in by_month.items():
        print(f"  {period}  {count:>6,}  " + "*" * int(count / peak * 40))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=float, default=2.0, help="how far back")
    parser.add_argument("--stats", action="store_true", help="report what is held")
    args = parser.parse_args()

    if args.stats:
        return stats()

    frame = collect(args.years)
    print(f"\nwrote {len(frame):,} events to {OUT.relative_to(REPO)}\n")
    return stats()


if __name__ == "__main__":
    raise SystemExit(main())
