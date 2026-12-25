"""Canonical cross-sectional momentum, replicated on our universe.

Runs the standard specification grid and reports each stream separately:

  ACADEMIC_LONG_SHORT           reproduces the published construction
  ROBINHOOD_EXECUTABLE_LONG_ONLY   the winner leg, which is all we can trade

Every result is reported as FACTOR ALPHA against Fama-French five factors plus
momentum, not as excess over SPY. Excess over a benchmark conflates skill with
every non-market exposure the portfolio happens to carry, and a momentum
portfolio's largest exposure is, unsurprisingly, momentum. A long-only winner
portfolio that loads +0.8 on the Mom factor and shows no intercept has
reproduced a known risk premium, not found an edge.

Seven specifications is seven trials. They are counted against the
multiple-testing correction rather than presented as a robustness check.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from jarvis.research.factor_model import FactorSet, attribute
from jarvis.research.momentum import CANONICAL_SPECS, build_panel, run_specification
from jarvis.statistics.multiple_testing import holm
from jarvis.storage.bars import BarRepository

FACTORS_PATH = Path("data/reference/fama_french_daily.parquet")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2014-01-02")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--symbols", type=int, default=2500)
    parser.add_argument("--min-price", type=float, default=5.0)
    parser.add_argument("--min-dollar-volume", type=float, default=1_000_000.0)
    args = parser.parse_args()

    if not FACTORS_PATH.exists():
        print(f"factor file missing at {FACTORS_PATH}")
        return 1
    factor_set = FactorSet(pd.read_parquet(FACTORS_PATH).set_index("date"))

    bars = BarRepository(Path("data/historical"))
    print("building price panel...", flush=True)
    panel = build_panel(
        bars,
        dt.date.fromisoformat(args.start),
        dt.date.fromisoformat(args.end),
        min_price=args.min_price,
        min_dollar_volume=args.min_dollar_volume,
        max_symbols=args.symbols,
    )
    print(f"panel: {len(panel.symbols):,} symbols x {len(panel.dates):,} sessions")
    print(f"dates: {panel.dates[0]} .. {panel.dates[-1]}")
    print()

    rows = []
    for spec in CANONICAL_SPECS:
        result = run_specification(
            panel,
            spec,
            min_price=args.min_price,
            min_dollar_volume=args.min_dollar_volume,
        )
        if not result.has_data:
            print(f"  {spec.name}: {'; '.join(result.notes) or 'no data'}")
            continue
        print(result.summary())

        long_only = attribute(result.winners, result.dates, factor_set)
        long_short = attribute(
            result.long_short, result.dates, factor_set, returns_are_excess=True
        )
        rows.append((spec, result, long_only, long_short))
        print(
            f"    long-only alpha  {long_only.alpha * 252:+7.2%}/yr  "
            f"t={long_only.alpha_t:+5.2f}   Mom beta {long_only.betas.get('Mom', 0):+.2f}"
        )
        print(
            f"    long-short alpha {long_short.alpha * 252:+7.2%}/yr  "
            f"t={long_short.alpha_t:+5.2f}   Mom beta {long_short.betas.get('Mom', 0):+.2f}"
        )
        print()

    if not rows:
        print("no specification produced usable data")
        return 1

    print("=" * 78)
    print("ROBINHOOD_EXECUTABLE_LONG_ONLY -- factor alpha, Holm-corrected")
    print("=" * 78)
    p_values = [r[2].alpha_p for r in rows]
    corrected = holm(p_values).adjusted
    print(f"  {'spec':<18}{'alpha/yr':>10}{'t':>8}{'p':>10}{'Holm p':>10}  verdict")
    for (spec, _, long_only, _), adjusted in zip(rows, corrected, strict=True):
        survives = adjusted < 0.05 and long_only.alpha > 0
        verdict = "ALPHA" if survives else "no alpha"
        print(
            f"  {spec.name:<18}{long_only.alpha * 252:>9.2%}"
            f"{long_only.alpha_t:>8.2f}{long_only.alpha_p:>10.4f}"
            f"{adjusted:>10.4f}  {verdict}"
        )

    print()
    print("=" * 78)
    print("ACADEMIC_LONG_SHORT -- reproduces the published construction only")
    print("=" * 78)
    ls_p = [r[3].alpha_p for r in rows]
    ls_corrected = holm(ls_p).adjusted
    print(f"  {'spec':<18}{'alpha/yr':>10}{'t':>8}{'Holm p':>10}  Mom beta")
    for (spec, _, _, long_short), adjusted in zip(rows, ls_corrected, strict=True):
        print(
            f"  {spec.name:<18}{long_short.alpha * 252:>9.2%}"
            f"{long_short.alpha_t:>8.2f}{adjusted:>10.4f}"
            f"{long_short.betas.get('Mom', 0):>10.2f}"
        )
    print()
    print("  NOT TRADEABLE HERE. This account cannot short, and the loser leg")
    print("  carries much of the published premium. Reported to show whether the")
    print("  replication reproduces the known effect at all.")

    print()
    print("=" * 78)
    print("FULL ATTRIBUTION OF THE BEST LONG-ONLY SPECIFICATION")
    print("=" * 78)
    best = max(rows, key=lambda r: r[2].alpha_t)
    print(f"  {best[0].name}")
    print()
    print(best[2].render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
