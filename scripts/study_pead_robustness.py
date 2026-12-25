"""Stress the one PEAD result that came close, and say why it is not enough.

The headline study rejects: against SPY, which is the only alternative a
long-only account actually has, the best case is the executable 10-day hold at
+50.7bps gross, t=1.66, p=0.096 -- the best raw p-value across all ten
tests is 0.054, on the academic entry -- and nothing survives Benjamini-Hochberg across
the ten tests run.

That case is worth pulling apart anyway, for two reasons. It is the closest any
family has come -- closer than the price features, which were significant and
too small rather than large and uncertain -- and the gap between its two
t-statistics is a finding in itself. Against the same-day reporting cohort the
effect is t=2.75; against the benchmark, for a nearly identical effect size, it
is t=1.66. The neutralisation that makes the statistics clean is exactly the
position this account cannot take.

Three checks, any of which can kill it:

**Split-half.** An edge that exists in one half and not the other is a story
about one period.
**Contribution concentration.** An edge carried by a handful of days is a story
about those days.
**Random-timing placebo.** If holding the same names on unrelated dates does as
well, the earnings event contributed nothing.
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
from jarvis.statistics.significance import mean_significance
from jarvis.storage.bars import total_return_adjust

ARCHIVE = Path("data/events/earnings")
BARS = Path("data/historical/daily")
HORIZON = 10
ROUND_TRIP_BPS = 21.6
RNG = np.random.default_rng(20260905)


def adjusted(frame: pd.DataFrame) -> pd.DataFrame:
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


def load_events() -> pd.DataFrame:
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


def excess(frame, spy, position, h, offset=1):
    """Open-to-open excess return over SPY, entered `offset` sessions after day0."""
    start, end = position + offset, position + offset + h
    if end >= len(frame.index) or start >= len(frame.index):
        return np.nan
    o0 = float(frame["open"].iloc[start])
    if o0 <= 0:
        return np.nan
    stock = float(frame["open"].iloc[end]) / o0 - 1.0

    s = spy.index.searchsorted(frame.index[position])
    if s >= len(spy.index) or spy.index[s] != frame.index[position]:
        return np.nan
    ss, se = s + offset, s + offset + h
    if se >= len(spy.index) or ss >= len(spy.index):
        return np.nan
    so = float(spy["open"].iloc[ss])
    if so <= 0:
        return np.nan
    return stock - (float(spy["open"].iloc[se]) / so - 1.0)


def report(name: str, values: np.ndarray, h: int = HORIZON) -> None:
    if len(values) < 30:
        print(f"  {name:<34} too few observations ({len(values)})")
        return
    r = mean_significance(values, holding_periods=h)
    print(
        f"  {name:<34} {r.effect_size * 10000:>8.1f} bps  t={r.t_statistic:>5.2f}  "
        f"p={r.p_value:>6.3f}  n={len(values):>4}  eff={r.effective_observations:>5.0f}"
    )


def main() -> int:
    events = load_events()
    snapshots = sorted(glob.glob("data/reference/liquid_universe/*.parquet"))
    uf = pd.read_parquet(snapshots[-1])
    universe = {str(s).strip().upper() for s in uf.loc[uf["passed"], "symbol"].dropna()}
    events = events[events["symbol"].isin(universe)]

    spy = adjusted(pd.read_parquet(BARS / "SPY.parquet"))
    prices: dict[str, pd.DataFrame] = {}
    for symbol in sorted(events["symbol"].unique()):
        path = BARS / f"{symbol}.parquet"
        if path.exists():
            with contextlib.suppress(OSError, ValueError, KeyError):
                prices[symbol] = adjusted(pd.read_parquet(path))

    rows = []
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
        if pos < 1 or pos >= len(frame.index) or frame.index[pos] != pd.Timestamp(day0):
            continue
        prior = float(frame["close"].iloc[pos - 1])
        if prior <= 0:
            continue
        rows.append(
            {
                "symbol": row.symbol,
                "day0": frame.index[pos],
                "surprise": (row.actual - row.estimate) / prior,
                "excess": excess(frame, spy, pos, HORIZON),
                # A placebo entry 60 sessions later: same name, same holding
                # rule, a date with no relationship to the report.
                "placebo": excess(frame, spy, pos, HORIZON, offset=61),
            }
        )

    panel = pd.DataFrame(rows).dropna(subset=["excess"])
    counts = panel.groupby("day0")["symbol"].transform("size")
    panel = panel[counts >= 20].copy()
    panel["bucket"] = np.ceil(
        panel.groupby("day0")["surprise"].rank(pct=True) * 5
    ).clip(1, 5)
    top = panel[panel["bucket"] == 5]

    daily = top.groupby("day0")["excess"].mean().dropna()
    print(
        f"Executable {HORIZON}-day hold, top surprise quintile, excess over SPY"
    )
    print(f"{len(top):,} events on {len(daily)} announcement dates\n")

    print("FULL SAMPLE")
    report("all dates", daily.to_numpy())
    print(
        f"  {'net of ' + str(ROUND_TRIP_BPS) + 'bps round trip':<34} "
        f"{daily.mean() * 10000 - ROUND_TRIP_BPS:>8.1f} bps"
    )

    print("\nSPLIT-HALF  (an edge in one half only is a story about one period)")
    midpoint = daily.index[len(daily) // 2]
    report(f"first half  (to {midpoint.date()})", daily[daily.index <= midpoint].to_numpy())
    report(f"second half (from {midpoint.date()})", daily[daily.index > midpoint].to_numpy())

    print("\nCONCENTRATION  (an edge carried by a few days is about those days)")
    ordered = daily.sort_values(ascending=False)
    total = daily.sum()
    for k in (5, 10, 20):
        share = ordered.head(k).sum() / total if total != 0 else float("nan")
        print(f"  top {k:>2} dates contribute {share:>6.1%} of the total")
    trimmed = daily.drop(ordered.head(10).index)
    report("excluding the best 10 dates", trimmed.to_numpy())

    print("\nPLACEBO  (same names, same rule, unrelated dates)")
    placebo = panel.dropna(subset=["placebo"])
    placebo_top = placebo[placebo["bucket"] == 5]
    report(
        "entry 61 sessions after day zero",
        placebo_top.groupby("day0")["placebo"].mean().dropna().to_numpy(),
    )

    print("\nBUCKET MONOTONICITY  (a real sort should not zigzag)")
    for bucket in (1, 2, 3, 4, 5):
        sub = panel[panel["bucket"] == bucket]
        series = sub.groupby("day0")["excess"].mean().dropna()
        print(f"  Q{bucket}  {series.mean() * 10000:>8.1f} bps  n={len(sub):,}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
