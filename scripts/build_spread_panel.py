"""Per-name, per-month effective spread estimated from daily bars.

`docs/RESEARCH_FINDINGS.md` lists per-name transaction cost as one of two
remaining leads and says it "needs historical bid/ask, which this plan does not
carry". That is true of quoted spread and not of *effective* spread: the
Corwin-Schultz (2012) estimator recovers it from the high-low range, and this
project has ten years of OHLC for 31,207 names.

Why it matters. Every rejection in the ledger is measured against a single
21.6bps round trip, taken from this account's own fills and applied to the whole
universe. If the edge is roughly flat across names -- which the earlier
liquidity-tier work found -- but *cost* is not, then net edge is not flat
either, and the question of whether any subset clears the hurdle has never
actually been asked. A constant cost cannot answer it.

Monthly, because a spread is a persistent property of a name and a daily
estimate is mostly noise. Each month uses that month's bars, requiring at least
15 of them, so the estimate is contemporaneous and never uses the future.

The estimator's two known weaknesses are handled in
`jarvis/storage/liquid_universe.py` and inherited here: overnight gaps are
removed before the two-day range is taken, and the sign is averaged across
estimates before clipping rather than after, which otherwise plants a 74.5bps
floor at a true spread of zero.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.storage.liquid_universe import corwin_schultz_spread

BARS = Path("data/historical/daily")
OUT = Path("data/panels/spread_panel.parquet")
MIN_DAYS = 15


def monthly_spreads(symbol: str) -> pd.DataFrame | None:
    path = BARS / f"{symbol}.parquet"
    if not path.exists():
        return None
    try:
        frame = pd.read_parquet(
            path, columns=["date", "high", "low", "close", "volume"]
        )
    except (OSError, ValueError, KeyError):
        return None
    if frame.empty:
        return None

    frame = frame.sort_values("date")
    frame["date"] = pd.to_datetime(frame["date"])
    # Raw close: the price floor and the dollar-volume figure both describe what
    # actually traded, and an adjusted price is not that.
    frame["month"] = frame["date"].values.astype("datetime64[M]")

    rows = []
    for month, group in frame.groupby("month", sort=True):
        if len(group) < MIN_DAYS:
            continue
        spread = corwin_schultz_spread(
            group["high"].to_numpy(dtype="float64"),
            group["low"].to_numpy(dtype="float64"),
            group["close"].to_numpy(dtype="float64"),
        )
        if not np.isfinite(spread):
            continue
        close = group["close"].to_numpy(dtype="float64")
        rows.append(
            {
                "symbol": symbol,
                "month": month,
                "spread_bps": float(spread) * 10000.0,
                "close": float(close[-1]),
                "dollar_volume": float(
                    np.nanmedian(close * group["volume"].to_numpy(dtype="float64"))
                ),
                "days": len(group),
            }
        )
    return pd.DataFrame(rows) if rows else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--all-names", action="store_true")
    args = ap.parse_args()

    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    frame = pd.read_parquet(snapshots[-1])
    if args.all_names:
        symbols = sorted({str(s).strip().upper() for s in frame["symbol"].dropna()})
    else:
        symbols = sorted(
            {
                str(s).strip().upper()
                for s in frame.loc[frame["passed"], "symbol"].dropna()
            }
        )
    if args.limit:
        symbols = symbols[: args.limit]
    print(f"{len(symbols):,} symbols from {Path(snapshots[-1]).name}")

    parts = []
    for i, symbol in enumerate(symbols, 1):
        if i % 500 == 0:
            print(f"  {i:,}/{len(symbols):,}")
        got = monthly_spreads(symbol)
        if got is not None:
            parts.append(got)

    panel = pd.concat(parts, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT, index=False)

    print(f"\n{len(panel):,} symbol-months, {panel['symbol'].nunique():,} symbols")
    print(f"months: {panel['month'].min().date()} to {panel['month'].max().date()}")
    q = panel["spread_bps"].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    print("\nestimated spread (bps), all symbol-months")
    for level, value in q.items():
        print(f"  p{int(level * 100):>2}  {value:>8.1f}")
    print(f"  mean {panel['spread_bps'].mean():>7.1f}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
