"""Post-earnings-announcement drift: is there anything here after costs?

The first genuinely new research surface this project has had. Daily price
features are closed -- the gross edge is real and smaller than the spread -- and
the standing conclusion is that cost, not signal, is the binding constraint. An
event-conditioned study is a different question, and PEAD (Bernard & Thomas,
1989) is the one anomaly whose documented horizon, one to sixty days, sits
squarely inside this system's 2-20 day hold.

Method, and the choices that decide whether the answer means anything:

**Day zero is the first session that fully reflects the news.** A report timed
`am` crosses before the open, so the market absorbs it during that session and
day zero is the report date. A `pm` report crosses after the close, so day zero
is the next session. Getting this wrong by one session does not blur the result,
it inverts it: the announcement jump is many times the size of the drift, and a
study that accidentally includes it will find an enormous edge that is simply
the jump.

**Two entries are measured, and the difference is the finding.** The academic
measure runs from day zero's close. This system cannot trade there -- its own
session blackout refuses entries in the last ten minutes -- so the executable
entry is day one's open. If the edge lives in the gap between them it is real
and untradeable, and that distinction is the whole point of measuring both.

**Surprise is scaled by price, not by the estimate.** `(actual - estimate) /
|estimate|` explodes when a company is forecast to break even, and those blow-ups
would dominate any sort. Scaling by the pre-announcement price is the standard
alternative and is bounded.

**Ranked within announcement date.** A cross-sectional rank removes the
market-wide component free, so a quarter when everything beat does not read as
alpha.

Everything is reported net of the measured 21.6bps round trip.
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

from jarvis.core.clock import is_trading_day, next_trading_day
from jarvis.statistics.significance import (
    mean_significance,
    overlapping_effective_size,
)
from jarvis.storage.bars import total_return_adjust

ARCHIVE = Path("data/events/earnings")
BARS = Path("data/historical/daily")
ROUND_TRIP_BPS = 21.6  # measured on this account; see RESEARCH_FINDINGS.md
HORIZONS = (1, 3, 5, 10, 20)


def load_events() -> pd.DataFrame:
    """Every archived report with both an estimate and an actual."""
    seen: dict[tuple, dict] = {}
    for path in sorted(glob.glob(str(ARCHIVE / "*.json"))):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for row in (payload.get("data", payload) or {}).get("results", []):
            eps = row.get("eps") or {}
            report = row.get("report") or {}
            symbol = str(row.get("symbol") or "").strip().upper()
            date = report.get("date")
            if not symbol or not date:
                continue
            if eps.get("actual") is None or eps.get("estimate") is None:
                continue
            key = (symbol, date, row.get("year"), row.get("quarter"))
            if key in seen:
                continue
            try:
                seen[key] = {
                    "symbol": symbol,
                    "date": pd.Timestamp(str(date)[:10]),
                    "timing": str(report.get("timing") or "").lower(),
                    "estimate": float(eps["estimate"]),
                    "actual": float(eps["actual"]),
                }
            except (TypeError, ValueError):
                continue
    return pd.DataFrame(list(seen.values()))


def adjusted(frame: pd.DataFrame) -> pd.DataFrame:
    """Split- and dividend-adjusted open and close on a date index.

    The adjustment factor is derived from the close series and applied to the
    open, so both sides of an open-to-open return sit on the same basis.
    """
    frame = frame.sort_values("date")
    adj_close = total_return_adjust(frame)
    factor = frame["close"].astype("float64") / adj_close
    out = pd.DataFrame(
        {
            "open": frame["open"].astype("float64") / factor,
            "close": adj_close,
        }
    )
    out.index = pd.to_datetime(frame["date"]).to_numpy()
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quintiles", type=int, default=5)
    ap.add_argument("--min-per-day", type=int, default=20)
    ap.add_argument("--liquid-only", action="store_true", default=True)
    args = ap.parse_args()

    events = load_events()
    print(f"archive: {len(events):,} reports with estimate and actual")
    if events.empty:
        raise SystemExit("no events; run scripts/fetch_earnings_history.py")

    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    universe_frame = pd.read_parquet(snapshots[-1])
    universe = {
        str(s).strip().upper()
        for s in universe_frame.loc[universe_frame["passed"], "symbol"].dropna()
    }
    if args.liquid_only:
        events = events[events["symbol"].isin(universe)]
    print(f"in the liquid universe: {len(events):,} reports")

    # The benchmark. A long-only account cannot short the reporting cohort, so
    # "Q5 minus the average reporter" is a statistical control and not a
    # tradeable alternative. The alternative it actually has is SPY.
    spy = adjusted(pd.read_parquet(BARS / "SPY.parquet"))

    prices: dict[str, pd.DataFrame] = {}
    for symbol in sorted(events["symbol"].unique()):
        path = BARS / f"{symbol}.parquet"
        if not path.exists():
            continue
        try:
            prices[symbol] = adjusted(pd.read_parquet(path))
        except (OSError, ValueError, KeyError):
            continue
    print(f"price history for {len(prices):,} symbols")

    records = []
    skipped_no_price = skipped_no_day0 = 0

    for row in events.itertuples(index=False):
        frame = prices.get(row.symbol)
        if frame is None:
            skipped_no_price += 1
            continue

        # Day zero: the first session that fully reflects the report.
        report_date = row.date.date()
        if row.timing == "am":
            day0 = report_date if is_trading_day(report_date) else next_trading_day(report_date)
        else:
            # `pm` and unknown both resolve after the close, which is the
            # conservative reading: an unknown-timing report treated as `am`
            # would put day zero a session early and capture the jump.
            day0 = next_trading_day(report_date)

        index = frame.index
        position = index.searchsorted(pd.Timestamp(day0))
        if position >= len(index) or index[position] != pd.Timestamp(day0):
            skipped_no_day0 += 1
            continue
        # Need the pre-announcement close to scale the surprise.
        if position < 1:
            skipped_no_day0 += 1
            continue

        prior_close = float(frame["close"].iloc[position - 1])
        if prior_close <= 0:
            skipped_no_day0 += 1
            continue

        record = {
            "symbol": row.symbol,
            "day0": index[position],
            "surprise": (row.actual - row.estimate) / prior_close,
            "jump": float(frame["close"].iloc[position]) / prior_close - 1.0,
        }

        close0 = float(frame["close"].iloc[position])
        open1 = (
            float(frame["open"].iloc[position + 1])
            if position + 1 < len(index)
            else np.nan
        )
        record["overnight"] = open1 / close0 - 1.0 if close0 > 0 else np.nan

        # The benchmark over exactly the same windows, so the comparison is
        # not contaminated by the market's own drift over the holding period.
        spy_pos = spy.index.searchsorted(index[position])
        spy_ok = spy_pos < len(spy.index) and spy.index[spy_pos] == index[position]

        for h in HORIZONS:
            if spy_ok:
                spy_end = spy_pos + h
                spy_c0 = float(spy["close"].iloc[spy_pos])
                record[f"spy_acad_{h}"] = (
                    float(spy["close"].iloc[spy_end]) / spy_c0 - 1.0
                    if spy_end < len(spy.index) and spy_c0 > 0
                    else np.nan
                )
                spy_s = spy_pos + 1
                spy_e = spy_s + h
                if spy_e < len(spy.index) and spy_s < len(spy.index):
                    spy_o0 = float(spy["open"].iloc[spy_s])
                    record[f"spy_exec_{h}"] = (
                        float(spy["open"].iloc[spy_e]) / spy_o0 - 1.0
                        if spy_o0 > 0
                        else np.nan
                    )
                else:
                    record[f"spy_exec_{h}"] = np.nan
            else:
                record[f"spy_acad_{h}"] = np.nan
                record[f"spy_exec_{h}"] = np.nan

            # Academic: close of day zero to close of day zero + h.
            end = position + h
            record[f"acad_{h}"] = (
                float(frame["close"].iloc[end]) / close0 - 1.0
                if end < len(index) and close0 > 0
                else np.nan
            )
            # Executable: open of day one to open of day one + h.
            start_x = position + 1
            end_x = start_x + h
            if end_x < len(index) and start_x < len(index):
                o0 = float(frame["open"].iloc[start_x])
                record[f"exec_{h}"] = (
                    float(frame["open"].iloc[end_x]) / o0 - 1.0 if o0 > 0 else np.nan
                )
            else:
                record[f"exec_{h}"] = np.nan

        records.append(record)

    panel = pd.DataFrame(records)
    print(
        f"usable events: {len(panel):,} "
        f"(skipped {skipped_no_price:,} without prices, "
        f"{skipped_no_day0:,} without a day-zero bar)"
    )
    if panel.empty:
        raise SystemExit("nothing to study")

    # Rank surprise within announcement date. A cross-sectional rank removes
    # the market-wide component free.
    counts = panel.groupby("day0")["symbol"].transform("size")
    panel = panel[counts >= args.min_per_day].copy()
    panel["rank"] = panel.groupby("day0")["surprise"].rank(pct=True)
    panel["bucket"] = np.ceil(panel["rank"] * args.quintiles).clip(1, args.quintiles)
    print(f"after requiring {args.min_per_day}+ reports a day: {len(panel):,} events")
    print(f"dates: {panel['day0'].min().date()} to {panel['day0'].max().date()}")

    # -- sanity: the jump must be monotonic in surprise ----------------------
    print("\nANNOUNCEMENT-DAY JUMP by surprise bucket (the control)")
    print("  If this is not monotonic and large, the surprise measure is broken")
    print("  and nothing below can be believed.")
    jump = panel.groupby("bucket")["jump"].agg(["mean", "count"])
    for bucket, r in jump.iterrows():
        print(f"    Q{int(bucket)}  {r['mean'] * 10000:>8.1f} bps   n={int(r['count']):,}")

    print("\n  overnight day0-close to day1-open, by bucket (what a close")
    print("  entry captures and an executable one does not):")
    for bucket, r in panel.groupby("bucket")["overnight"].agg(["mean"]).iterrows():
        print(f"    Q{int(bucket)}  {r['mean'] * 10000:>8.1f} bps")

    # -- the drift ------------------------------------------------------------
    results: list = []
    spy_results: list = []
    for label, prefix in (("ACADEMIC (day0 close entry)", "acad"),
                          ("EXECUTABLE (day1 open entry)", "exec")):
        print(f"\n{label}")
        print(
            f"  {'h':>3} {'Q5-Q1':>8} {'t':>6} {'Q5-coh':>8} {'t':>6} "
            f"{'Q5-SPY':>8} {'t':>6} {'net vs SPY':>11}"
        )
        for h in HORIZONS:
            col = f"{prefix}_{h}"
            sub = panel.dropna(subset=[col])
            if sub.empty:
                continue
            # Daily spread series, so overlapping observations are handled by
            # the HAC estimator rather than ignored.
            # `c=col` binds the loop variable rather than closing over it.
            by_day = sub.groupby("day0").apply(
                lambda g, c=col, q=args.quintiles: (
                    g.loc[g["bucket"] == q, c].mean()
                    - g.loc[g["bucket"] == 1, c].mean()
                ),
                include_groups=False,
            ).dropna()
            if len(by_day) < 30:
                continue

            result = mean_significance(by_day.to_numpy(), holding_periods=h)
            spread_bps = by_day.mean() * 10000

            # What a long-only account actually earns: the top bucket against
            # the average name reporting that day. The raw top-bucket return is
            # not the alpha -- over twenty sessions the market itself returns
            # more than a percent, and Q1 collects nearly all of it too, so
            # quoting Q5 gross would credit market drift as edge.
            relative = sub.groupby("day0").apply(
                lambda g, c=col, q=args.quintiles: (
                    g.loc[g["bucket"] == q, c].mean() - g[c].mean()
                ),
                include_groups=False,
            ).dropna()
            rel_result = mean_significance(relative.to_numpy(), holding_periods=h)
            rel_bps = relative.mean() * 10000
            results.append((label, h, spread_bps, result, rel_bps, rel_result))

            # Against the benchmark, which is what a long-only account can
            # actually hold instead.
            spy_col = f"spy_{prefix}_{h}"
            versus = sub.dropna(subset=[spy_col])
            top_v = versus[versus["bucket"] == args.quintiles]
            by_day_spy = (
                top_v.groupby("day0")
                .apply(
                    lambda g, c=col, sc=spy_col: g[c].mean() - g[sc].mean(),
                    include_groups=False,
                )
                .dropna()
            )
            spy_result = mean_significance(by_day_spy.to_numpy(), holding_periods=h)
            spy_bps = by_day_spy.mean() * 10000
            results.append((label, h, spread_bps, result, rel_bps, rel_result))
            spy_results.append((label, h, spy_bps, spy_result))

            bottom = sub[sub["bucket"] == 1]
            top = sub[sub["bucket"] == args.quintiles]
            _ = (bottom, top)  # kept for readers comparing against the raw means
            print(
                f"  {h:>3} {spread_bps:>8.1f} {result.t_statistic:>6.2f} "
                f"{rel_bps:>8.1f} {rel_result.t_statistic:>6.2f} "
                f"{spy_bps:>8.1f} {spy_result.t_statistic:>6.2f} "
                f"{spy_bps - ROUND_TRIP_BPS:>11.1f}"
            )

    # -- what the numbers have to clear --------------------------------------
    h = 5
    col = f"exec_{h}"
    sub = panel.dropna(subset=[col])
    by_day = sub.groupby("day0")[col].mean().dropna()
    eff = overlapping_effective_size(len(by_day), h)
    print(
        f"\nEffective sample size at h={h}: {eff:.0f} independent observations "
        f"from {len(by_day)} overlapping days"
    )
    print(f"Round-trip cost assumed: {ROUND_TRIP_BPS} bps")
    # -- multiple testing ------------------------------------------------------
    #
    # Ten tests were run: two entry conventions by five horizons. Reporting the
    # best of them without correction is how a study finds an edge in noise.
    from jarvis.statistics.multiple_testing import benjamini_hochberg

    p_values = [r[3].p_value for r in spy_results]
    if p_values:
        decisions = benjamini_hochberg(p_values, alpha=0.05)
        survivors = [
            (spy_results[i][0], spy_results[i][1], p_values[i])
            for i, keep in enumerate(decisions.rejected)
            if keep
        ]
        print(
            f"\nMULTIPLE TESTING on the benchmark-relative result: "
            f"{len(p_values)} tests "
            "(2 entry conventions x 5 horizons), Benjamini-Hochberg at 5%"
        )
        print(f"  raw p-values: {', '.join(f'{p:.3f}' for p in sorted(p_values))}")
        if survivors:
            for label, h, p in survivors:
                print(f"  SURVIVES: {label} h={h}, p={p:.4f}")
        else:
            print("  nothing survives correction")

    print(
        "\nQ5-coh is Q5 against the average name reporting the same day: a clean"
        "\nstatistical control, but not something a long-only account can hold."
        "\nQ5-SPY is the comparison that decides it, because buying the benchmark"
        "\nis the alternative this account actually has."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
