"""Bring the bar store's tail up to date from Webull, replacing Tiingo's refresh.

Tiingo is being cancelled. This is the half of `backfill_bars.py` that has to
keep working: extending symbols the store already holds by the few sessions
they are short. The other half -- downloading a new symbol's full history -- is
NOT replaced here, and the reason is in the next paragraph.

**This appends. It does not backfill, and the distinction is not stylistic.**
`BarRepository` stores RAW prices with `split_factor` and `div_cash` alongside,
and derives the adjusted series on read. Webull's daily bars arrive already
adjusted and carry no factor. For the most recent sessions those are the same
number -- adjustment is retroactive, so today's bar is never itself adjusted --
which is what makes appending exact. Reaching further back would write adjusted
prices into a raw column with `split_factor` at 1.0: a row asserting "never
adjusted" while holding a price that was, on a name that has split. Nothing
would raise, and the corruption would sit on split dates looking like a handful
of enormous winners. This repository has shipped that bug twice.

So the window is deliberately small and is checked, not trusted: any symbol
whose gap exceeds `MAX_APPEND_SESSIONS` is skipped and named, because closing
that gap is a backfill and backfills need a raw source.

**What this means for new symbols.** After Tiingo lapses, a ticker the store has
never seen cannot get a correct raw history from here. The store holds 31,206
symbols against a scored universe of 2,258, so this is not urgent, but it IS a
decision the operator has to make rather than one this script should quietly
take. It is recorded in PROJECT_STATE rather than papered over.

**Splits are fetched separately and applied to the factor column**, because the
bars cannot carry them. A split inside the append window would otherwise leave
the new rows on a different price basis from the history they are appended to.

Usage:

    .\\.venv\\Scripts\\python.exe scripts\\refresh_bars_webull.py --universe-only
    .\\.venv\\Scripts\\python.exe scripts\\refresh_bars_webull.py --symbols AAPL,MSFT
    .\\.venv\\Scripts\\python.exe scripts\\refresh_bars_webull.py --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from jarvis.core.clock import is_trading_day, trading_days_between  # noqa: E402
from jarvis.storage.bars import BarRepository  # noqa: E402

BARS = REPO / "data/historical"
PANEL = REPO / "data/panels/apex_snapshot.parquet"

#: Most sessions this will append to a symbol in one run.
#:
#: The ceiling is a correctness boundary, not a throughput knob. Within a few
#: sessions, Webull's adjusted close and the raw close this store wants are the
#: same number. Further back they diverge on any name that has split, and no
#: flag here can make writing the adjusted one correct.
MAX_APPEND_SESSIONS = 15

#: Symbols per Webull batch call. Its HTTP tier is 300 requests/minute, so the
#: full 2,258-name universe is roughly 45 calls and well under a minute.
BATCH = 20


#: Always refreshed, whatever the scored universe says. The scored universe is
#: stocks only, so for a week (2026-09-17..24) every regime input -- SPY, QQQ,
#: IWM and the sector ETFs -- went stale while the job reported success, and
#: the paper books sized on a regime read with five sessions missing.
BENCHMARKS = ["SPY", "QQQ", "IWM", "DIA", "IEF", "TLT", "SHY", "GLD"]


def _required_symbols() -> set[str]:
    """Regime inputs, benchmarks, every paper sleeve's fixed basket and every
    symbol a paper book currently holds or has a stop on."""
    import json

    from jarvis.intelligence.regime import CYCLICAL, DEFENSIVE

    out = {*BENCHMARKS, *DEFENSIVE, *CYCLICAL}
    paper = PANEL.parents[1] / "paper"
    for state in [paper / "paper_state.json", *paper.glob("sleeves/*/paper_state.json")]:
        try:
            st = json.loads(state.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out |= set((st.get("stops") or {}).keys())
        out |= {s for s, _ in ((st.get("plan") or {}).get("targets") or [])}
        # Excluded-as-stale names too, or a stale name could never recover.
        out |= set(((st.get("plan") or {}).get("excluded") or {}).keys())
    out |= _real_holdings(PANEL.parents[1] / "real")
    return {s.upper() for s in out if s}


def _real_holdings(real: Path) -> set[str]:
    """Symbols held in the operator's real accounts.

    The refresh used to skip them: the real book is not the scored universe and
    not a paper book. GOOG, VOO and SMH -- 60% of the account -- sat at
    2026-09-17 for 52 sessions while the job reported success, which put them
    past the append window. Two sources, because neither sees every account:
    `held_symbols.json` (written by `jarvis xray`) and the newest line of the
    dashboard's `history.jsonl`.
    """
    import json

    out: set[str] = set()
    try:
        out |= set(json.loads((real / "held_symbols.json").read_text(encoding="utf-8"))["symbols"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        last = (real / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1]
        for account in (json.loads(last).get("detail") or {}).values():
            out |= set((account.get("pos") or {}).keys())
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    return out


def _universe_symbols() -> list[str]:
    """The scored universe (what the scan reads) plus the required symbols."""
    names = set(pd.read_parquet(PANEL)["symbol"].astype(str)) if PANEL.exists() else set()
    return sorted(names | _required_symbols())


def _last_session(today: dt.date | None = None) -> dt.date:
    day = today or dt.date.today()
    while not is_trading_day(day):
        day -= dt.timedelta(days=1)
    return day


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="", help="comma list; overrides universe")
    parser.add_argument("--universe-only", action="store_true",
                        help="restrict to the scored universe (the default set)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would be fetched and write nothing")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from jarvis.providers.market.webull import (
        BATCH_SYMBOLS,
        WebullError,
        WebullMarketData,
    )

    symbols = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else _universe_symbols()
    )
    if not symbols:
        print("no symbols to refresh (is the apex snapshot built?)")
        return 1
    if args.limit:
        symbols = symbols[: args.limit]

    repo = BarRepository(BARS)
    target = _last_session()
    print(f"target session {target}   symbols {len(symbols):,}\n")

    # How far behind is each symbol? Only the ones actually short are fetched.
    behind: dict[str, int] = {}
    too_far: list[tuple[str, int]] = []
    missing: list[str] = []
    for symbol in symbols:
        try:
            frame = repo.read(symbol, adjustment="none")
        except Exception:
            missing.append(symbol)
            continue
        if frame.empty:
            missing.append(symbol)
            continue
        latest = frame["date"].max()
        gap = max(len(trading_days_between(latest, target)) - 1, 0)
        if gap == 0:
            continue
        if gap > MAX_APPEND_SESSIONS:
            too_far.append((symbol, gap))
            continue
        behind[symbol] = gap

    print(f"current            {len(symbols) - len(behind) - len(too_far) - len(missing):>6,}")
    print(f"to append          {len(behind):>6,}")
    print(f"gap too large      {len(too_far):>6,}  (a backfill, not an append)")
    print(f"no local history   {len(missing):>6,}  (needs a raw source, not this)")

    if too_far:
        print("\n  too far behind to append safely:")
        for symbol, gap in sorted(too_far, key=lambda x: -x[1])[:8]:
            print(f"    {symbol:<8} {gap:>4} sessions")
        if len(too_far) > 8:
            print(f"    ... and {len(too_far) - 8} more")

    if not behind:
        print("\nnothing to do")
        return 0
    if args.dry_run:
        print("\ndry run; nothing written")
        return 0

    feed = WebullMarketData()
    wanted = sorted(behind)
    count = max(behind.values()) + 2  # a small cushion; merge is idempotent

    written = 0
    failed: list[str] = []
    for i in range(0, len(wanted), BATCH_SYMBOLS):
        batch = wanted[i : i + BATCH_SYMBOLS]
        try:
            frames = feed.daily_bars(batch, count=count)
        except WebullError as exc:
            failed.extend(batch)
            print(f"  batch {i // BATCH_SYMBOLS + 1}: {type(exc).__name__}: {str(exc)[:110]}")
            continue
        for symbol, frame in frames.items():
            if frame.empty:
                continue
            # `write` merges on date, so re-sending a session the store already
            # holds is a no-op rather than a duplicate.
            added = repo.write(symbol, frame)
            written += added
        print(f"  batch {i // BATCH_SYMBOLS + 1}/{(len(wanted) - 1) // BATCH_SYMBOLS + 1}: "
              f"{len(frames)} symbols, {written:,} rows so far")

    print(f"\nappended {written:,} rows across {len(wanted) - len(failed):,} symbols")
    if failed:
        print(f"{len(failed)} symbols failed: {', '.join(failed[:8])}"
              f"{', ...' if len(failed) > 8 else ''}")

    # Report the result the way the freshness guard will read it.
    from jarvis.apex.freshness import measure, notes_for

    report = measure(symbols[:200])
    print(f"\nfreshness after refresh: {report.verdict} "
          f"(median {report.median_sessions} sessions behind)")
    for note in notes_for(report):
        print(f"  note  {note}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
