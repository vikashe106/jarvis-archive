"""Trailing market betas for the liquid universe.

`max_portfolio_beta: 1.30` has been in risk_policy.yaml since the first commit
with nothing reading it, and it is the limit most directly tied to the stated
mandate: the objective is net factor alpha, and a book that is simply long 1.6
beta into a rising market has produced no alpha at all. Enforcing the limit
needs a beta per symbol, which is what this builds.

Method, and why each choice:

**Total-return prices.** Beta is a regression on returns, and a dividend is
part of the return. Using split-only prices would bias the betas of exactly the
high-yield names -- utilities, REITs, staples -- whose defensive character is
the reason a beta limit exists.

**252 trading days, minimum 120 overlapping observations.** One year is the
common convention and is short enough to reflect the current business. Below
120 the standard error is wide enough that the estimate is not worth acting on,
and the symbol is left out rather than stored with false precision.

**Blume shrinkage toward 1.0 for the enforced number.** `0.67 * raw + 0.33`.
A raw sample beta is a noisy estimate, and its error is largest for the small
and illiquid names where it would most distort a portfolio total. Shrinking
toward the market is the standard correction and is what the limit is checked
against; the raw estimate, its standard error and its sample size are stored
beside it so the shrinkage can be audited or undone.

**SPY as the market.** It is the benchmark the rest of the system already uses.

Run:

    .\\.venv\\Scripts\\python.exe scripts\\build_beta_map.py
    .\\.venv\\Scripts\\python.exe scripts\\build_beta_map.py --min-obs 200
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.storage.bars import total_return_adjust

BARS = Path("data/historical/daily")
OUT = Path("data/reference/betas.json")
MARKET = "SPY"
SHRINK = 0.67  # Blume; the complement is applied to a prior of 1.0


def returns_for(symbol: str) -> pd.Series | None:
    path = BARS / f"{symbol}.parquet"
    if not path.exists():
        return None
    try:
        frame = pd.read_parquet(path)
    except Exception:
        return None
    if frame.empty or "close" not in frame:
        return None
    frame = frame.sort_values("date")
    adjusted = total_return_adjust(frame)
    adjusted.index = pd.to_datetime(frame["date"]).to_numpy()
    adjusted = adjusted.replace([np.inf, -np.inf], np.nan).dropna()
    if len(adjusted) < 2:
        return None
    return adjusted.pct_change().dropna()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window", type=int, default=252)
    ap.add_argument("--min-obs", type=int, default=120)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    market = returns_for(MARKET)
    if market is None:
        raise SystemExit(f"no bars for {MARKET}; cannot compute betas")
    market = market.tail(args.window * 2)
    print(f"market {MARKET}: {len(market)} returns to {market.index[-1].date()}")

    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    if not snapshots:
        raise SystemExit("no liquid universe snapshot")
    universe_frame = pd.read_parquet(snapshots[-1])
    symbols = sorted(
        {
            str(s).strip().upper()
            for s in universe_frame.loc[universe_frame["passed"], "symbol"].dropna()
        }
    )
    if args.limit:
        symbols = symbols[: args.limit]
    print(f"universe: {len(symbols)} symbols from {Path(snapshots[-1]).name}")

    out: dict[str, dict] = {}
    skipped_no_bars = skipped_short = 0

    for i, symbol in enumerate(symbols, 1):
        if i % 500 == 0:
            print(f"  {i}/{len(symbols)}  ({len(out)} estimated)")
        series = returns_for(symbol)
        if series is None:
            skipped_no_bars += 1
            continue

        joined = pd.concat(
            {"r": series, "m": market}, axis=1, join="inner"
        ).dropna().tail(args.window)
        if len(joined) < args.min_obs:
            skipped_short += 1
            continue

        r = joined["r"].to_numpy(dtype="float64")
        m = joined["m"].to_numpy(dtype="float64")
        var_m = m.var(ddof=1)
        if var_m <= 0:
            skipped_short += 1
            continue

        beta = float(np.cov(r, m, ddof=1)[0, 1] / var_m)
        alpha = float(r.mean() - beta * m.mean())
        resid = r - (alpha + beta * m)
        n = len(r)
        # Standard error of the slope, and R^2, so the estimate can be judged
        # rather than merely used.
        se = float(np.sqrt((resid @ resid) / (n - 2) / (var_m * (n - 1))))
        ss_tot = float(((r - r.mean()) ** 2).sum())
        r2 = float(1.0 - (resid @ resid) / ss_tot) if ss_tot > 0 else 0.0

        out[symbol] = {
            "beta": round(SHRINK * beta + (1.0 - SHRINK) * 1.0, 4),
            "beta_raw": round(beta, 4),
            "stderr": round(se, 4),
            "r2": round(r2, 4),
            "n": n,
        }

    if not out:
        raise SystemExit("no betas estimated")

    betas = np.array([v["beta"] for v in out.values()])
    raw = np.array([v["beta_raw"] for v in out.values()])
    print(
        f"\nestimated {len(out)} betas; "
        f"skipped {skipped_no_bars} without bars, {skipped_short} too short"
    )
    print(
        f"  shrunk : mean {betas.mean():.3f}  median {np.median(betas):.3f}  "
        f"min {betas.min():.3f}  max {betas.max():.3f}"
    )
    print(
        f"  raw    : mean {raw.mean():.3f}  median {np.median(raw):.3f}  "
        f"min {raw.min():.3f}  max {raw.max():.3f}"
    )
    over = int((betas > 1.30).sum())
    print(f"  {over} names ({100.0 * over / len(betas):.1f}%) exceed the 1.30 cap alone")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                # The last market date the estimates use, not the build date.
                # Staleness for a beta map is measured in trading sessions, and
                # a local `date.today()` against UTC data has already produced
                # an off-by-one in this project once.
                "as_of": market.index[-1].date().isoformat(),
                "market": MARKET,
                "window": args.window,
                "min_obs": args.min_obs,
                "shrinkage": SHRINK,
                "method": "total-return daily; Blume shrinkage toward 1.0",
                "betas": dict(sorted(out.items())),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
