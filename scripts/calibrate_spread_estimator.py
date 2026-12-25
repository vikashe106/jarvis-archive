"""Does Corwin-Schultz predict the spread this account actually faces?

The estimator is inferred from high-low ranges, never from a quote. Before a
per-name cost model is allowed to decide which names are tradeable, it has to be
checked against a real bid and ask -- otherwise a study built on it is measuring
its own assumptions.

**This must run during regular hours.** Outside them the book is not the book:
sampled at 20:00 ET, AAPL quoted 300.00 bid against 320.10 ask, a 6.5% spread on
the most liquid stock in the market. Calibrating against that would conclude the
estimator understates by two orders of magnitude. The script refuses to run when
the market is closed rather than producing a confident wrong answer.

What it reports:

- **Rank correlation** between estimated and quoted spread. This is the number
  that matters for a cost *screen*, which only needs to order names correctly.
- **Level ratio**, estimated over quoted. Corwin-Schultz targets the effective
  spread and a quote gives the quoted spread; effective is usually the smaller
  of the two because some fills occur inside the quote, so a ratio below one is
  expected rather than alarming.
- **The tails**, because a screen fails at the boundary, not at the median.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.core.clock import current_session, utc_now
from jarvis.core.enums import MarketSession
from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
from jarvis.providers.broker.oauth import RobinhoodOAuthClient

BATCH = 25


def quoted_spreads(symbols: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as client:
        for i in range(0, len(symbols), BATCH):
            chunk = symbols[i : i + BATCH]
            try:
                payload = client.get_equity_quotes(chunk)
            except Exception as exc:
                print(f"  batch {i // BATCH + 1}: {type(exc).__name__}: {exc}")
                continue
            for row in (payload.get("data", payload) or {}).get("results", []):
                quote = row.get("quote") or {}
                symbol = str(quote.get("symbol") or "").strip().upper()
                try:
                    bid = float(quote.get("bid_price"))
                    ask = float(quote.get("ask_price"))
                except (TypeError, ValueError):
                    continue
                if symbol and bid > 0 and ask > bid:
                    mid = (bid + ask) / 2.0
                    out[symbol] = {
                        "quoted_bps": (ask - bid) / mid * 10000.0,
                        "mid": mid,
                    }
            print(f"  {min(i + BATCH, len(symbols))}/{len(symbols)} quoted")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument(
        "--force",
        action="store_true",
        help="run outside regular hours anyway; the result will be wrong",
    )
    args = ap.parse_args()

    session = current_session(utc_now())
    if session is not MarketSession.REGULAR and not args.force:
        raise SystemExit(
            f"market session is {session}. A closed book quotes spreads that are "
            "not the spreads this account would face -- AAPL showed 6.5% at "
            "20:00 ET. Run this during regular hours, or pass --force to get a "
            "number that should not be believed."
        )

    panel = pd.read_parquet("data/panels/spread_panel.parquet")
    latest = panel["month"].max()
    recent = panel[panel["month"] == latest].set_index("symbol")
    print(f"estimates from {pd.Timestamp(latest).date()}: {len(recent):,} symbols")

    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    frame = pd.read_parquet(snapshots[-1])
    universe = [
        s
        for s in (
            str(x).strip().upper()
            for x in frame.loc[frame["passed"], "symbol"].dropna()
        )
        if s in recent.index
    ]

    # Sample across the estimated-spread range rather than at random, so the
    # comparison covers the cheap names a screen would admit and the expensive
    # ones it would refuse.
    ordered = recent.loc[universe].sort_values("spread_bps")
    step = max(1, len(ordered) // args.sample)
    symbols = list(ordered.index[::step])[: args.sample]
    print(f"sampling {len(symbols)} symbols across the estimated range\n")

    quoted = quoted_spreads(symbols)
    print(f"\nquotes for {len(quoted)} symbols")
    if len(quoted) < 30:
        raise SystemExit("too few quotes to calibrate")

    merged = pd.DataFrame(
        [
            {
                "symbol": s,
                "estimated_bps": float(recent.loc[s, "spread_bps"]),
                "quoted_bps": q["quoted_bps"],
            }
            for s, q in quoted.items()
            if s in recent.index
        ]
    ).replace([np.inf, -np.inf], np.nan).dropna()

    rank = merged["estimated_bps"].corr(merged["quoted_bps"], method="spearman")
    pearson = merged["estimated_bps"].corr(merged["quoted_bps"])
    print(f"\nn = {len(merged)}")
    print(f"  Spearman rank correlation  {rank:>6.3f}   <- what a screen needs")
    print(f"  Pearson correlation        {pearson:>6.3f}")
    print(
        f"  median estimated {merged['estimated_bps'].median():>7.1f} bps"
        f"   median quoted {merged['quoted_bps'].median():>7.1f} bps"
    )
    ratio = merged["estimated_bps"].median() / max(merged["quoted_bps"].median(), 1e-9)
    print(f"  level ratio (est/quoted)   {ratio:>6.2f}")

    print("\nBY QUOTED-SPREAD DECILE (a screen fails at the boundary)")
    merged["decile"] = pd.qcut(merged["quoted_bps"], 10, labels=False, duplicates="drop")
    grouped = merged.groupby("decile")[["quoted_bps", "estimated_bps"]].median()
    for decile, row in grouped.iterrows():
        print(
            f"  D{int(decile) + 1:>2}  quoted {row['quoted_bps']:>8.1f}"
            f"   estimated {row['estimated_bps']:>8.1f}"
        )

    out = Path("data/panels/spread_calibration.parquet")
    merged.to_parquet(out, index=False)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
