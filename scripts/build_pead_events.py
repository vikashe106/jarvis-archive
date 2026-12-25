"""Turn earnings announcements into a study-ready event panel.

Pre-registered as H-0d29d4369d. This measures; it does not decide. Every
column here is computable from information available at the moment it is dated,
and the script deliberately stops before computing whether the strategy works.

**Every price read passes `adjust_ohlc=True`, and that is not optional.** This
study spans two columns -- it enters at an OPEN and exits at a CLOSE -- and
`BarRepository` adjusts only the close by default. Mixing a raw open with an
adjusted close turns every split into a fictitious multi-hundred-percent move.
This repository has shipped that exact bug twice, once in the backtester and
once in a research script that reported +5.7 billion percent per trade. The
corruption concentrates on split dates, so it looks like a few enormous winners
rather than like a defect.

**`timing` decides which session carries the announcement.** An `am` report
moves the session on its report date; a `pm` report moves the NEXT session,
because the market was already closed. 55% of collected events are `pm`, so
collapsing the two would mis-date the announcement return on most of the
sample. An event whose timing is unknown is dropped rather than guessed --
guessing would be wrong about half the time and invisible either way.

**Entry is the open of the session AFTER the announcement session.** The gap
is not capturable: it happens overnight or in the first seconds, and by the
time a retail order can act it is gone. Claiming it would inflate every result
and is the single most common way PEAD studies flatter themselves. The drift
AFTER the gap is the whole hypothesis.

**Abnormal return is market-adjusted, not beta-adjusted.** Over a one-day
window the two barely differ, and this project has already measured that betas
here carry R-squared below 0.05 for a large minority of names -- those are
shrunk priors rather than measurements, and dividing by one would add noise
while looking more rigorous.

Writes `data/events/pead_panel.parquet`. Computes no strategy return, ranks
nothing, and takes no position on the hypothesis.
"""

from __future__ import annotations

import argparse
import datetime as dt
from bisect import bisect_left
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from jarvis.storage.bars import BarRepository  # noqa: E402

EVENTS = REPO / "data/events/earnings_history.parquet"
OUT = REPO / "data/events/pead_panel.parquet"
BENCHMARK = "SPY"

#: Sessions held after entry. Pre-registered; not a tuned parameter.
HOLD_SESSIONS = 10

#: Trailing window for the volume baseline. Long enough to span a quarter so
#: the previous earnings spike is inside it and cannot make this one look
#: ordinary, short enough to reflect the current regime.
VOLUME_LOOKBACK = 60

#: Minimum raw price at entry. The repo's existing tradability floor, applied
#: on the QUOTED price rather than the adjusted one -- a $3 floor is a claim
#: about the price actually paid.
MIN_PRICE = 3.0

#: Most calendar days allowed between a report date and the session treated as
#: its announcement. See the case analysis at the resolution site: without it, a
#: symbol whose bar history has gaps prices a multi-month gap as one day.
MAX_SESSION_GAP_DAYS = 4


#: Symbols whose bar file could not be read at all. Collected rather than
#: raised: the store holds 31,206 files and at least one is truncated, so a
#: single corrupt parquet would otherwise abort an eight-minute build near the
#: end. The names are printed at the finish, because a damaged price file is a
#: real defect worth fixing even though it is not this study's subject.
CORRUPT: list[str] = []


def _sessions(bars: BarRepository, symbol: str) -> pd.DataFrame:
    """Split-adjusted OHLC for one symbol, indexed by date.

    `adjust_ohlc=True` is the whole point -- see the module docstring. `close`
    here is the raw quoted close, kept alongside for the price floor.
    """
    try:
        frame = bars.read(symbol, adjustment="split", adjust_ohlc=True)
    except Exception as exc:  # truncated or otherwise unreadable parquet
        CORRUPT.append(f"{symbol}: {type(exc).__name__}: {str(exc)[:60]}")
        return pd.DataFrame()
    if frame.empty:
        return frame
    frame = frame.sort_values("date").reset_index(drop=True)
    return frame


def build(limit: int | None = None, min_date: dt.date | None = None) -> pd.DataFrame:
    events = pd.read_parquet(EVENTS)
    events["report_date"] = pd.to_datetime(events["report_date"]).dt.date
    if min_date:
        events = events[events["report_date"] >= min_date]

    # Unknown timing cannot be placed on a session. Dropped loudly, not guessed.
    unknown = events["timing"].isna() | ~events["timing"].isin(["am", "pm"])
    print(f"events                     {len(events):>8,}")
    print(f"dropped, unknown timing    {unknown.sum():>8,}")
    events = events[~unknown]

    bars = BarRepository(REPO / "data/historical")

    bench = _sessions(bars, BENCHMARK)
    if bench.empty:
        raise SystemExit(f"no bars for {BENCHMARK}; cannot market-adjust")
    bench_dates = list(bench["date"])
    bench_pos = {d: i for i, d in enumerate(bench_dates)}
    bench_close = bench["adj_close"].astype("float64").to_numpy()
    bench_open = bench["open"].astype("float64").to_numpy()

    symbols = sorted(set(events["symbol"]))
    if limit:
        symbols = symbols[:limit]
    print(f"symbols to read            {len(symbols):>8,}")

    rows: list[dict] = []
    skipped = {"no_bars": 0, "no_session": 0, "stale_session": 0,
               "short_history": 0, "penny": 0, "no_exit": 0}

    by_symbol = {s: g for s, g in events.groupby("symbol")}

    for n, symbol in enumerate(symbols, 1):
        if n % 500 == 0:
            print(f"  ...{n:,}/{len(symbols):,} symbols, {len(rows):,} events built")
        frame = _sessions(bars, symbol)
        if frame.empty:
            skipped["no_bars"] += len(by_symbol.get(symbol, []))
            continue

        dates = list(frame["date"])
        pos = {d: i for i, d in enumerate(dates)}
        adj = frame["adj_close"].astype("float64").to_numpy()
        opens = frame["open"].astype("float64").to_numpy()
        raw_close = frame["close"].astype("float64").to_numpy()
        volume = frame["volume"].astype("float64").to_numpy()

        for _, event in by_symbol.get(symbol, pd.DataFrame()).iterrows():
            report = event["report_date"]

            # Which session does the announcement actually move?
            #
            #   am, report date is a session  -> that session; news precedes the open
            #   pm, report date is a session  -> the NEXT session; market was shut
            #   either, report date is not a session (weekend, holiday)
            #                                 -> the first session after it, for
            #                                    both timings: an `am` release on a
            #                                    Saturday and a `pm` release on a
            #                                    Saturday are both first tradable
            #                                    on Monday.
            #
            # Written out case by case rather than as arithmetic on an index,
            # because the pm case is 55% of the sample and an off-by-one here
            # would not fail -- it would quietly measure the wrong day.
            if report in pos:
                idx = pos[report] + (1 if event["timing"] == "pm" else 0)
            else:
                after = bisect_left(dates, report)
                if after >= len(dates):
                    skipped["no_session"] += 1
                    continue
                idx = after
            if idx >= len(dates):
                skipped["no_session"] += 1
                continue

            # The session found must actually be adjacent to the report.
            #
            # Without this, a barely-traded symbol whose bar history has gaps
            # resolves its announcement to whatever session comes next, however
            # far away. PTNT -- 1 to 500 shares a day -- reported in February
            # 2026 and the search landed on 2026-05-06, pricing a three-month
            # gap as a single announcement day: a +15,042% "abnormal return".
            # Three separate reports collapsed onto that one session, which is
            # also where 603 duplicate events came from. One bug, both symptoms,
            # and it inflated the panel's standard deviation from 11% to 149%.
            #
            # A genuine announcement is tradable within days of its report. Four
            # calendar days covers a Friday report resolving to Monday, plus a
            # holiday, and nothing longer is the same event.
            if (dates[idx] - report).days > MAX_SESSION_GAP_DAYS:
                skipped["stale_session"] += 1
                continue

            entry_i = idx + 1           # the session AFTER the announcement
            exit_i = entry_i + HOLD_SESSIONS

            if idx < VOLUME_LOOKBACK + 1:
                skipped["short_history"] += 1
                continue
            if exit_i >= len(dates):
                skipped["no_exit"] += 1
                continue
            if raw_close[entry_i] < MIN_PRICE:
                skipped["penny"] += 1
                continue

            ann_date = dates[idx]
            if ann_date not in bench_pos:
                skipped["no_session"] += 1
                continue
            b = bench_pos[ann_date]
            if b < 1 or b + 1 + HOLD_SESSIONS >= len(bench_dates):
                skipped["no_exit"] += 1
                continue

            # --- the announcement move, market-adjusted -------------------
            ann_ret = adj[idx] / adj[idx - 1] - 1.0
            bench_ann = bench_close[b] / bench_close[b - 1] - 1.0
            abnormal = ann_ret - bench_ann

            # --- attention / absorption proxies ---------------------------
            base = np.median(volume[idx - VOLUME_LOOKBACK : idx])
            volume_ratio = float(volume[idx] / base) if base > 0 else np.nan
            dollar_volume = float(np.median(
                raw_close[idx - VOLUME_LOOKBACK : idx]
                * volume[idx - VOLUME_LOOKBACK : idx]
            ))

            # --- the trade: next open to the close HOLD sessions later -----
            entry = opens[entry_i]
            exit_price = adj[exit_i]
            if not (np.isfinite(entry) and entry > 0 and np.isfinite(exit_price)):
                skipped["no_exit"] += 1
                continue
            forward = exit_price / entry - 1.0

            bench_entry = bench_open[b + 1]
            bench_exit = bench_close[b + 1 + HOLD_SESSIONS]
            bench_forward = bench_exit / bench_entry - 1.0

            est, act = event["eps_estimate"], event["eps_actual"]
            sue = (
                float((act - est) / abs(est))
                if pd.notna(est) and pd.notna(act) and est not in (0, None)
                else np.nan
            )

            rows.append(
                {
                    "symbol": symbol,
                    "report_date": report,
                    "announcement_date": ann_date,
                    "entry_date": dates[entry_i],
                    "exit_date": dates[exit_i],
                    "timing": event["timing"],
                    "verified": bool(event["verified"]),
                    "announcement_return": float(ann_ret),
                    "abnormal_return": float(abnormal),
                    "volume_ratio": volume_ratio,
                    "median_dollar_volume": dollar_volume,
                    # BOTH prices, and the distinction matters. `entry_price`
                    # is split-adjusted and is the only one valid for return
                    # arithmetic. `entry_price_raw` is what a share actually
                    # cost that morning, and is the only one valid for judging
                    # tradability -- NXTT's adjusted open reads $80,400 because
                    # three reverse splits (1:185, 1:200, 1:100) compound to a
                    # ~20,000x factor. That is the adjustment working, not
                    # failing, but filtering a $3 floor against it would be
                    # nonsense.
                    "entry_price": float(entry),
                    "entry_price_raw": float(raw_close[entry_i]),
                    "forward_return": float(forward),
                    "benchmark_forward": float(bench_forward),
                    "eps_surprise_pct": sue,
                }
            )

    panel = pd.DataFrame(rows).sort_values(["announcement_date", "symbol"])
    # Belt and braces. The stale-session guard above removes the cause of the
    # 603 duplicates seen before it existed, so this should now be a no-op --
    # it prints when it is not, rather than silently tidying.
    before = len(panel)
    panel = panel.drop_duplicates(subset=["symbol", "announcement_date"])
    if len(panel) != before:
        print(f"\nNOTE: {before - len(panel)} duplicate (symbol, date) rows dropped")
    panel = panel.reset_index(drop=True)

    print()
    for reason, count in skipped.items():
        print(f"skipped, {reason:<16} {count:>8,}")
    print(f"\nevents built               {len(panel):>8,}")
    return panel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="cap symbols (dev)")
    parser.add_argument("--since", default="", help="YYYY-MM-DD floor on report date")
    args = parser.parse_args()

    since = dt.date.fromisoformat(args.since) if args.since else None
    panel = build(limit=args.limit or None, min_date=since)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT, index=False)
    print(f"wrote {OUT.relative_to(REPO)}")

    if not panel.empty:
        print("\nsanity, NOT a result:")
        print(f"  abnormal return   mean {panel['abnormal_return'].mean():+.3%}  "
              f"sd {panel['abnormal_return'].std():.3%}")
        print(f"  volume ratio      median {panel['volume_ratio'].median():.2f}x")
        print(f"  date range        {panel['announcement_date'].min()} -> "
              f"{panel['announcement_date'].max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
