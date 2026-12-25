"""Run H-0d29d4369d against its own falsifier, and report what happens.

The falsifier was registered before any PEAD return was computed:

    Top-quintile announcement-day abnormal return, entered at the NEXT
    session's open and held 10 sessions, produces mean net excess return over
    SPY that is POSITIVE with a stationary-bootstrap 95% CI excluding zero,
    over at least 50 out-of-sample events.

    REJECTED IF: the CI includes zero, OR the net mean is below +5bps, OR a
    placebo drawing the same number of names from the same universe on the same
    dates does as well, OR the effect does not survive Benjamini-Hochberg
    across the quintiles tested.

Nothing in this script may be tuned in response to what it prints. The
quintile count, the holding period, the cost, the significance level and the
two pre-specified filter directions were all fixed in the registration.

**Costs are charged on both sides and are not optional.** 21.6bps round trip is
the repo's measured figure. A PEAD study that reports gross returns is
reporting the part that was never available.

**The split is by TIME, not at random.** Earnings cluster in four weeks a
quarter, so a random split puts the same week on both sides and leaks. The
first 70% of the calendar trains, the last 30% is held out and read once.

**Overlapping windows are handled.** Two names bought the same week share most
of their market exposure, so their returns are not independent draws. The
stationary bootstrap resamples in blocks and `mean_significance` corrects the
standard error for the holding period.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from jarvis.statistics.bootstrap import bootstrap_statistic, mean_statistic  # noqa: E402
from jarvis.statistics.multiple_testing import benjamini_hochberg  # noqa: E402
from jarvis.statistics.permutation import shuffle_selection_test  # noqa: E402
from jarvis.statistics.significance import mean_significance  # noqa: E402

PANEL = REPO / "data/events/pead_panel.parquet"

# --- pre-registered constants. Changing one invalidates the registration. ---
ROUND_TRIP_BPS = 21.6
QUINTILES = 5
HOLD_SESSIONS = 10
MIN_EVENTS_OOS = 50
MIN_NET_BPS = 5.0
TRAIN_FRACTION = 0.70

# Universe restriction, fixed before results: a $1M median daily dollar volume
# floor and the repo's existing $3 raw price floor. Both are tradability
# statements, not tuning knobs -- an edge that only exists in names you cannot
# buy is not an edge.
MIN_DOLLAR_VOLUME = 1_000_000.0


def _rule(text: str) -> None:
    print(f"\n{text}\n{'=' * len(text)}")


def load() -> pd.DataFrame:
    panel = pd.read_parquet(PANEL)
    before = len(panel)
    panel = panel[panel["median_dollar_volume"] >= MIN_DOLLAR_VOLUME]
    panel = panel[panel["entry_price_raw"] >= 3.0]
    panel = panel.dropna(subset=["abnormal_return", "forward_return", "benchmark_forward"])
    panel = panel.sort_values("announcement_date").reset_index(drop=True)

    # The traded quantity: excess over the benchmark, net of a round trip.
    panel["net_excess"] = (
        panel["forward_return"]
        - panel["benchmark_forward"]
        - ROUND_TRIP_BPS / 10_000.0
    )
    print(f"panel {before:,} -> {len(panel):,} after tradability filters")
    print(f"symbols {panel['symbol'].nunique():,}   "
          f"{panel['announcement_date'].min()} -> {panel['announcement_date'].max()}")
    return panel


def split(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split. A random one would leak across earnings weeks."""
    dates = sorted(panel["announcement_date"].unique())
    cut = dates[int(len(dates) * TRAIN_FRACTION)]
    train = panel[panel["announcement_date"] < cut]
    test = panel[panel["announcement_date"] >= cut]
    print(f"\ntrain  {len(train):>7,} events  < {cut}")
    print(f"test   {len(test):>7,} events  >= {cut}   (read once)")
    return train, test


def quintile(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Rank into quintiles WITHIN each announcement date.

    Cross-sectional, not pooled: pooling would rank a quiet January day against
    a peak-February one and the quintile would partly encode the calendar.
    """
    out = frame.copy()
    out["bucket"] = (
        out.groupby("announcement_date")[column]
        .transform(lambda s: pd.qcut(s.rank(method="first"), QUINTILES, labels=False)
                   if len(s) >= QUINTILES else np.nan)
    )
    return out.dropna(subset=["bucket"])


def describe(frame: pd.DataFrame, label: str) -> dict:
    x = frame["net_excess"].to_numpy(dtype="float64")
    if len(x) < 2:
        return {"label": label, "n": len(x)}
    sig = mean_significance(x, holding_periods=HOLD_SESSIONS)
    return {
        "label": label,
        "n": len(x),
        "mean_bps": float(x.mean() * 10_000),
        "median_bps": float(np.median(x) * 10_000),
        "win_rate": float((x > 0).mean()),
        "p_value": float(sig.p_value),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()

    _rule("H-0d29d4369d: post-earnings announcement drift")
    panel = load()
    train, test = split(panel)

    # ---------------------------------------------------------------- train
    _rule("IN-SAMPLE (train) -- quintiles of announcement-day abnormal return")
    t = quintile(train, "abnormal_return")
    rows = [describe(t[t["bucket"] == b], f"Q{int(b)+1}") for b in sorted(t["bucket"].unique())]
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    # --------------------------------------------------------------- oos
    _rule("OUT-OF-SAMPLE (test) -- the pre-registered read")
    o = quintile(test, "abnormal_return")
    oos_rows = [describe(o[o["bucket"] == b], f"Q{int(b)+1}") for b in sorted(o["bucket"].unique())]
    oos = pd.DataFrame(oos_rows)
    print(oos.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    top = o[o["bucket"] == o["bucket"].max()]
    x = top["net_excess"].to_numpy(dtype="float64")

    _rule("THE FALSIFIER")
    checks: list[tuple[str, bool, str]] = []

    checks.append((
        f"at least {MIN_EVENTS_OOS} out-of-sample events",
        len(x) >= MIN_EVENTS_OOS,
        f"{len(x):,} events",
    ))

    boot = bootstrap_statistic(x, mean_statistic, n_resamples=args.resamples)
    lo, hi = boot.lower, boot.upper
    excludes_zero = lo > 0 or hi < 0
    checks.append((
        "bootstrap 95% CI excludes zero",
        bool(excludes_zero),
        f"[{lo*10_000:+.1f}, {hi*10_000:+.1f}] bps",
    ))

    mean_bps = float(x.mean() * 10_000)
    checks.append((
        f"net mean at least +{MIN_NET_BPS:.0f} bps",
        mean_bps >= MIN_NET_BPS,
        f"{mean_bps:+.1f} bps",
    ))

    # Placebo: on each announcement date, draw the same NUMBER of names the
    # strategy took, at random, from the names actually reporting that date.
    #
    # Written out rather than routed through `shuffle_selection_test`, which
    # wants a rectangular periods-by-candidates matrix. An earnings panel
    # pivoted that way is mostly holes -- a given name reports on one date out
    # of ~150 -- and feeding it that grid produced a null mean of -8,865 bps,
    # a number with no meaning that nonetheless returned p=0.000 and would have
    # been recorded as a PASS. A placebo that cannot be wrong is not a control.
    rng = np.random.default_rng(42)
    by_date = {d: g for d, g in o.groupby("announcement_date")}
    taken = top.groupby("announcement_date").size().to_dict()
    null = np.empty(args.resamples, dtype="float64")
    for i in range(args.resamples):
        picks: list[float] = []
        for date, count in taken.items():
            pool = by_date[date]["net_excess"].to_numpy(dtype="float64")
            if len(pool) == 0:
                continue
            picks.extend(rng.choice(pool, size=min(count, len(pool)), replace=False))
        null[i] = float(np.mean(picks)) if picks else np.nan
    null = null[np.isfinite(null)]
    observed = float(x.mean())
    placebo_p = float((null >= observed).mean()) if len(null) else 1.0
    checks.append((
        "beats a same-universe same-date placebo",
        placebo_p < 0.05,
        f"p={placebo_p:.3f}, null mean {null.mean()*10_000:+.1f} bps "
        f"vs observed {observed*10_000:+.1f} bps",
    ))

    bh = benjamini_hochberg(
        [r["p_value"] for r in oos_rows],
        labels=[r["label"] for r in oos_rows],
    )
    top_label = oos_rows[-1]["label"]
    survives = dict(zip(bh.labels, bh.rejected)).get(top_label, False)
    checks.append((
        "top quintile survives Benjamini-Hochberg",
        bool(survives),
        f"across {len(oos_rows)} quintiles",
    ))

    for name, passed, detail in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}]  {name:<46} {detail}")

    verdict = all(passed for _, passed, _ in checks)
    _rule("VERDICT")
    if verdict:
        print("  SUPPORTED. Every pre-registered condition held out of sample.")
        print("  This earns SHADOW trading, not capital.")
    else:
        failed = [n for n, p, _ in checks if not p]
        print("  REJECTED. The hypothesis failed its own falsifier on:")
        for name in failed:
            print(f"    - {name}")
        print("\n  Recorded as written. The falsifier was fixed in advance")
        print("  precisely so this outcome could not be renegotiated.")

    # ------------------------------------------------- pre-specified filters
    _rule("PRE-SPECIFIED FILTER DIRECTIONS (recorded before results)")
    print("  Predicted: drift LARGER for LOW attention; volume ratio POSITIVE.\n")
    top_all = quintile(panel, "abnormal_return")
    top_all = top_all[top_all["bucket"] == top_all["bucket"].max()]
    for name, column, ascending in [
        ("attention (median dollar volume)", "median_dollar_volume", True),
        ("volume ratio on the day", "volume_ratio", False),
    ]:
        sub = top_all.dropna(subset=[column])
        half = sub[column].median()
        low = sub[sub[column] <= half]["net_excess"].mean() * 10_000
        high = sub[sub[column] > half]["net_excess"].mean() * 10_000
        print(f"  {name}")
        print(f"     low half  {low:+8.1f} bps     high half {high:+8.1f} bps")
        predicted = "low > high" if ascending else "high > low"
        held = (low > high) if ascending else (high > low)
        print(f"     predicted {predicted:<12} -> {'HELD' if held else 'DID NOT HOLD'}\n")

    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
