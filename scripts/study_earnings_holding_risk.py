"""Does holding through an earnings report actually justify the blackout?

`block_earnings_inside_holding_period` was shipped on an argument: a report is a
binary event this system has no view on, it gaps overnight, and stops at this
broker are regular-hours only, so the position is unprotected across exactly the
moment that matters. The argument is sound in the abstract. It had never been
measured on this universe, and a risk control accepted on reasoning alone is the
same kind of unexamined assumption as a limit nothing reads.

Design is matched, so the comparison is not contaminated by which names report.
For every archived report, the same symbol supplies both legs:

- **spanning**: enter 5 sessions before day zero, exit 5 sessions after
- **clear**: enter 35 sessions before day zero, exit 25 before -- the same
  symbol, the same season, a 10-session hold containing no report

Both are 10-session open-to-open holds, so any difference is attributable to the
event rather than to the horizon, the name, or the market regime.

The blackout's justification is about the tail, not the average, so the tail is
what is reported: the 1st and 5th percentiles, the probability of a double-digit
adverse move, and the standard deviation. A limit that only improved the mean
would not be a risk control.

The cost of the blackout is reported beside its benefit. Refusing to hold
through reports forgoes whatever return those windows carry, and an honest
account of a limit states what it gives up.
"""

from __future__ import annotations

import contextlib
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.core.clock import is_trading_day, next_trading_day
from jarvis.storage.bars import total_return_adjust

ARCHIVE = Path("data/events/earnings")
BARS = Path("data/historical/daily")
HOLD = 10


def adjusted(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values("date")
    adj_close = total_return_adjust(frame)
    factor = frame["close"].astype("float64") / adj_close
    out = pd.DataFrame(
        {
            "open": frame["open"].astype("float64") / factor,
            "close": adj_close,
            "low": frame["low"].astype("float64") / factor,
            # Raw, unadjusted close, for the price floor. Screening on an
            # adjusted price is how AITX passes a $5 floor at $470,000 while
            # trading at $0.0047.
            "raw_close": frame["close"].astype("float64"),
        }
    )
    out.index = pd.to_datetime(frame["date"]).to_numpy()
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def hold(frame: pd.DataFrame, start: int, length: int) -> dict | None:
    """Open-to-open return over `length` sessions, plus the worst intra-hold low."""
    end = start + length
    if start < 0 or end >= len(frame.index):
        return None
    entry = float(frame["open"].iloc[start])
    if entry <= 0:
        return None
    exit_price = float(frame["open"].iloc[end])
    lows = frame["low"].iloc[start:end]
    worst = float(lows.min()) if len(lows) else np.nan
    return {
        "ret": exit_price / entry - 1.0,
        # Worst mark-to-market inside the hold. A stop that cannot run overnight
        # does not protect against a gap through this level.
        "drawdown": (worst / entry - 1.0) if worst == worst else np.nan,
    }


def describe(name: str, values: np.ndarray) -> None:
    if len(values) < 100:
        print(f"  {name:<12} too few ({len(values)})")
        return
    print(
        f"  {name:<12} n={len(values):>6,}  "
        f"mean={values.mean() * 100:>6.2f}%  "
        f"sd={values.std(ddof=1) * 100:>6.2f}%  "
        f"p5={np.percentile(values, 5) * 100:>7.2f}%  "
        f"p1={np.percentile(values, 1) * 100:>7.2f}%  "
        f"P(<-10%)={100 * (values < -0.10).mean():>5.1f}%  "
        f"P(<-20%)={100 * (values < -0.20).mean():>4.1f}%"
    )


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--min-price",
        type=float,
        default=5.0,
        help=(
            "raw, unadjusted close required at entry. Without it the unfiltered "
            "run is dominated by sub-penny names and reverse-split artefacts: "
            "the first attempt returned a mean of 116%% against a standard "
            "deviation of 21,700%%."
        ),
    )
    ap.add_argument(
        "--all-names",
        action="store_true",
        help=(
            "drop the liquid-universe filter. The snapshot is dated 2026-06-30 "
            "and applied to the whole period, so a company that gapped down on "
            "a report and delisted never enters the filtered sample. Running "
            "without the filter admits those names for as long as they have "
            "bars, which is the direct test of how much survivorship inflates "
            "the spanning leg."
        ),
    )
    args = ap.parse_args()

    seen: dict[tuple, dict] = {}
    for path in sorted(glob.glob(str(ARCHIVE / "*.json"))):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for row in (payload.get("data", payload) or {}).get("results", []):
            report = row.get("report") or {}
            symbol = str(row.get("symbol") or "").strip().upper()
            date = report.get("date")
            if not symbol or not date:
                continue
            key = (symbol, date)
            if key not in seen:
                seen[key] = {
                    "symbol": symbol,
                    "date": pd.Timestamp(str(date)[:10]),
                    "timing": str(report.get("timing") or "").lower(),
                }
    events = pd.DataFrame(list(seen.values()))

    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    uf = pd.read_parquet(snapshots[-1])
    universe = {str(s).strip().upper() for s in uf.loc[uf["passed"], "symbol"].dropna()}
    if not args.all_names:
        events = events[events["symbol"].isin(universe)]
        print(f"{len(events):,} reports in the liquid universe")
    else:
        print(f"{len(events):,} reports, no universe filter (survivorship test)")

    prices: dict[str, pd.DataFrame] = {}
    for symbol in sorted(events["symbol"].unique()):
        path = BARS / f"{symbol}.parquet"
        if path.exists():
            with contextlib.suppress(OSError, ValueError, KeyError):
                prices[symbol] = adjusted(pd.read_parquet(path))

    spanning, clear = [], []
    span_dd, clear_dd = [], []
    for row in events.itertuples(index=False):
        frame = prices.get(row.symbol)
        if frame is None:
            continue
        d = row.date.date()
        day0 = (
            (d if is_trading_day(d) else next_trading_day(d))
            if row.timing == "am"
            else next_trading_day(d)
        )
        pos = frame.index.searchsorted(pd.Timestamp(day0))
        if pos >= len(frame.index) or frame.index[pos] != pd.Timestamp(day0):
            continue

        # Price floor on the raw close at each entry, applied to both legs so
        # the pair stays matched.
        if pos - 35 < 0 or pos - 5 >= len(frame.index):
            continue
        if (
            float(frame["raw_close"].iloc[pos - 5]) < args.min_price
            or float(frame["raw_close"].iloc[pos - 35]) < args.min_price
        ):
            continue

        a = hold(frame, pos - 5, HOLD)  # spans day zero
        b = hold(frame, pos - 35, HOLD)  # same name, no report inside
        if a is None or b is None:
            continue
        spanning.append(a["ret"])
        clear.append(b["ret"])
        if a["drawdown"] == a["drawdown"]:
            span_dd.append(a["drawdown"])
        if b["drawdown"] == b["drawdown"]:
            clear_dd.append(b["drawdown"])

    spanning_a = np.array(spanning)
    clear_a = np.array(clear)
    print(f"matched pairs: {len(spanning_a):,}\n")

    print(f"{HOLD}-SESSION HOLD RETURNS")
    describe("spanning", spanning_a)
    describe("clear", clear_a)

    print(f"\nWORST MARK INSIDE THE {HOLD}-SESSION HOLD (what a stop must survive)")
    describe("spanning", np.array(span_dd))
    describe("clear", np.array(clear_dd))

    # Paired, because each pair shares a symbol and a season.
    from jarvis.statistics.significance import mean_significance

    paired = spanning_a - clear_a
    result = mean_significance(paired, holding_periods=HOLD)
    print(
        f"\nPAIRED DIFFERENCE (spanning minus clear, same symbol)"
        f"\n  mean {result.effect_size * 100:>6.2f}%  t={result.t_statistic:>5.2f}  "
        f"p={result.p_value:.4f}"
    )

    ratio = spanning_a.std(ddof=1) / clear_a.std(ddof=1)
    tail_ratio = (spanning_a < -0.10).mean() / max((clear_a < -0.10).mean(), 1e-12)
    print(f"  volatility ratio      {ratio:>5.2f}x")
    print(f"  P(<-10%) ratio        {tail_ratio:>5.2f}x")

    print("\nWHAT THE BLACKOUT COSTS AND BUYS")
    print(
        f"  gives up: {spanning_a.mean() * 100:>6.2f}% mean return per spanning hold"
        f"  (clear holds return {clear_a.mean() * 100:.2f}%)"
    )
    print(
        f"  avoids:   a {ratio:.2f}x wider return distribution and "
        f"{tail_ratio:.2f}x the frequency of a 10% adverse move"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
