"""
Insider buying: OUT-OF-SAMPLE test of the one cell that looked alive in-sample.

PRE-REGISTRATION. Written and committed on 2026-12-09, before any 2023+ return
was computed. The rule below is not edited after the run; the result is
appended underneath it, in its own section, whatever it turns out to be.

Hypothesis
  From insider_verdict_eodhd (2016-2022, EODHD prices, 2,000 sampled buys):
  open-market insider buys of at least $100k, in tradable names, held 10
  sessions, beat SPY net of liquidity costs. In-sample: +1.17% net SPY-excess,
  one-sided cluster-bootstrap p = 0.009, 95% CI above 0, n = 680. That cell was
  picked as the best of 24 after looking, and it fails Bonferroni across them
  (alpha 0.0021). So it is a hypothesis, and this is its one fair trial.

Data
  SEC insider-transaction bulk data sets (Forms 3/4/5), quarters 2023Q1
  through 2026Q3: the first quarter after the in-sample window through the
  last complete quarter SEC has published on 2026-12-09 (2026Q4 is still
  open). Every quarter must load: a missing quarter stops the run instead of
  quietly shrinking the sample.

Census, not a sample
  Every qualifying buy is priced. discover_buys_bulk is called with a cap it
  cannot reach, and the run checks that it did not sample. No seed is needed.

Event
  One Form 4 accession whose summed code-P, acquired, open-market value is at
  least $100,000 (insider_verdict.LARGE_USD). Same parser as in-sample.

Pricing (insider_verdict_eodhd.price_events, the code the in-sample run used)
  - choose_listing: the one EODHD listing with a bar before and on/after the
    filing date; two such listings = ambiguous, dropped.
  - Entry = that listing's first bar on/after the filing date.
  - Exit = 10 sessions later on SPY's trading calendar; EODHD adjusted_close.
  - A listing that dies inside the 10 sessions exits at its last close with
    the Shumway delisting return (-30% NYSE family / -55% other if distressed,
    0% otherwise), then holds cash.
  - Bars fetched 2022-06-01 to 2026-12-08, cached in ~/.eodhd_cache/eod_oos2023.

Screens (same as in-sample, in this order)
  1. data_defect: drop entries with the adjusted-close sentinel or no volume on
     the entry bar.
  2. Tradable: cost_model.quote(ADV, raw entry close) is not a reject, i.e.
     20-session median dollar volume >= $1M and raw close >= $1.

Statistic
  Mean over events of  r_stock(10) - r_SPY(10) - round_trip_cost,  the cost
  being the cost_model ladder midpoint for the name's ADV bucket. Computed by
  insider_verdict._cell(events, 10, "liquidity"), the function that produced
  the in-sample +1.17%.

Test
  One-sided cluster bootstrap with filing month as the cluster
  (edge_stats.cluster_bootstrap: 2,000 resamples of months, seed 0).
  p = share of resampled means <= 0.

Pass rule
  PASS if p < 0.05 AND the mean is > 0. Anything else is FAIL. One cell, one
  test, so no multiplicity correction.

Descriptive only (none of these can change the verdict)
  gross excess, the flat and pessimistic cost bands, excess vs QQQ/IWM/IWN,
  the cell by calendar year, the cell at 5 and 20 sessions, coverage counts.
  Only buys >= $100k are priced, so there is no all-sizes comparison.

Network: SEC bulk files and EODHD (key EODHD_API_KEY in env or
~/.jarvis.env; never printed). Read-only research; places nothing.

RESULT (run 2026-12-09; everything above this line is as registered in 534e537)
  Census 26,405 buys >= $25k, 15,708 >= $100k; 15,276 priced. Cell n = 10,262
  over 45 filing months. Net SPY-excess +0.91%, one-sided p = 0.003, 95% CI
  [+0.28%, +1.54%].  VERDICT: PASS.
  Post-hoc, and it decides tradability: the registered entry (close of the
  filing date) can buy before an after-hours Form 4 is public. Entered at the
  NEXT session's close the same cell is -0.94% (p = 0.999) out of sample, and
  -0.33% (p = 0.74) in sample. The day-after jump (~+1.8% SPY-excess) holds
  the whole edge, so the PASS measures the announcement reaction, not a return
  a trader using daily bars can collect. Other post-hoc checks hold (1/99
  winsorized +0.73% p=0.011; top 20 dropped +0.66% p=0.021; one per
  ticker-day +0.79% p=0.006). Median event is negative (-0.36%).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import insider_edge_study2 as s2
import insider_verdict as iv
import insider_verdict_eodhd as ve

QUARTERS = s2.parse_quarters("2023Q1:2026Q3")
START, END = "2022-06-01", "2026-12-08"
SUBDIR = "eod_oos2023"
HORIZON = 10
ALPHA = 0.05
CENSUS_CAP = 10 ** 9                      # never reached: no sampling
IN_SAMPLE = {"n": 680, "net_spy": 0.0117, "p": 0.009}
OUT_TXT = Path.home() / ".insider_oos_2023.txt"
OUT_CSV = Path.home() / ".insider_oos_2023.csv"


# -- pure logic (unit-tested) -------------------------------------------------

def quarter_of(date_str: str) -> tuple[int, int]:
    d = pd.Timestamp(date_str)
    return d.year, (d.month - 1) // 3 + 1


def missing_quarters(raw, quarters) -> list[tuple[int, int]]:
    """Quarters with no discovered buy at all: a failed download, not a quiet
    quarter (every quarter since 2016 has had thousands)."""
    seen = {quarter_of(e["filing_date"]) for e in raw}
    return [q for q in quarters if q not in seen]


def is_large(e) -> bool:
    return e["value"] >= iv.LARGE_USD


def tradable(ev) -> bool:
    return not ev.defect and not ev.cost.reject


def in_cell(ev) -> bool:
    """The pre-registered cell: clean, tradable, >= $100k."""
    return tradable(ev) and ev.value >= iv.LARGE_USD


def verdict(cell) -> str:
    """The pre-registered pass rule."""
    if not cell:
        return "FAIL"
    return "PASS" if cell["p"] < ALPHA and cell["net_spy"] > 0 else "FAIL"


def by_year(evs, h: int = HORIZON) -> dict[int, tuple[int, float]]:
    """year -> (n, mean net SPY-excess at liquidity cost). Descriptive."""
    out: dict[int, list[float]] = {}
    for e in evs:
        if h in e.fwd and "SPY" in e.bench_fwd.get(h, {}):
            out.setdefault(e.fdate.year, []).append(
                e.fwd[h] - e.bench_fwd[h]["SPY"] - e.cost.round_trip)
    return {y: (len(v), float(np.mean(v))) for y, v in sorted(out.items())}


# -- run ----------------------------------------------------------------------

def build():
    census = s2.discover_buys_bulk(QUARTERS, max_events=CENSUS_CAP)
    gone = missing_quarters(census, QUARTERS)
    if gone:
        raise SystemExit(f"quarters failed to load, refusing to run: {gone}")
    large = [e for e in census if is_large(e)]
    events, status = ve.price_events(large, start=START, end=END, subdir=SUBDIR)
    return census, large, events, status


def _fmt(c) -> str:
    if not c:
        return "n=0"
    return (f"n={c['n']:>5}  net SPY-excess {c['net_spy']:>+7.2%}  p={c['p']:.3f}  "
            f"CI low {c['ci_low']:>+6.2%}  months={c['clusters']}  hit {c['hit']:.0%}")


def report(census, large, events, status) -> str:
    cell_evs = [e for e in events if in_cell(e)]
    c = iv._cell(cell_evs, HORIZON, "liquidity")
    v = verdict(c)
    L = ["=" * 96,
         f"INSIDER OUT-OF-SAMPLE TEST  {QUARTERS[0][0]}Q{QUARTERS[0][1]}-"
         f"{QUARTERS[-1][0]}Q{QUARTERS[-1][1]}  (pre-registered in insider_oos_2023.py)",
         "=" * 96,
         f"Census: {len(census)} open-market buys >= $25k; {len(large)} are >= $100k.",
         "Pricing status of the >= $100k buys:"]
    for k, n in status["status"].value_counts().items():
        L.append(f"  {k:<18} {n:>6}")
    defects = pd.Series([e.defect for e in events if e.defect]).value_counts()
    L.append(f"  data defects dropped: {dict(defects)}")
    rej = sum(1 for e in events if not e.defect and e.cost.reject)
    L.append(f"  untradable (ADV < $1M or raw close < $1): {rej}")
    trunc = sum(1 for e in cell_evs if HORIZON in e.truncated)
    L.append(f"  in the cell: {len(cell_evs)} events, {trunc} exit early through a delisting")

    L += ["", "PRE-REGISTERED TEST  (>= $100k, tradable, 10 sessions, net of liquidity cost, vs SPY)",
          f"  {_fmt(c)}",
          f"  in-sample was   n={IN_SAMPLE['n']}  net SPY-excess {IN_SAMPLE['net_spy']:+.2%}  "
          f"p={IN_SAMPLE['p']:.3f}",
          f"  rule: PASS if p < {ALPHA} and mean > 0",
          f"  VERDICT: {v}"]

    L += ["", "DESCRIPTIVE ONLY (cannot change the verdict)"]
    if c:
        b = c["bench"]
        L.append(f"  gross excess: vs SPY {b['SPY']:+.2%}  QQQ {b['QQQ']:+.2%}  "
                 f"IWM {b['IWM']:+.2%}  IWN {b['IWN']:+.2%}")
        L.append(f"  same cell, flat 20bp:        {_fmt(iv._cell(cell_evs, HORIZON, 'flat'))}")
        L.append(f"  same cell, pessimistic cost: {_fmt(iv._cell(cell_evs, HORIZON, 'pessimistic'))}")
        L.append("  by filing year (n, mean net SPY-excess):")
        for y, (n, m) in by_year(cell_evs).items():
            L.append(f"    {y}  n={n:>5}  {m:+.2%}")
        L.append(f"  same cell @5d:  {_fmt(iv._cell(cell_evs, 5, 'liquidity'))}")
        L.append(f"  same cell @20d: {_fmt(iv._cell(cell_evs, 20, 'liquidity'))}")
    return "\n".join(L)


def posthoc_entry_lag(large) -> str:
    """POST-HOC, added after the registered run (see RESULT in the doc): the
    same cell entered at the next session's close, out of sample and in sample."""
    L = ["", "POST-HOC (added after the run; cannot change the verdict): entry one session later",
         "  The registered entry is the close of the filing date. Forms 4 filed after the",
         "  close still carry that date, so the registered rule can buy before the news is public."]
    oos_lag1, _ = ve.price_events(large, start=START, end=END, subdir=SUBDIR,
                                  entry_lag=1, quiet=True)
    L.append(f"  2023+ cell, next-session entry:   "
             f"{_fmt(iv._cell([e for e in oos_lag1 if in_cell(e)], HORIZON, 'liquidity'))}")
    ins_raw = s2.discover_buys_bulk(iv.QUARTERS, max_events=2000, seed=7)
    for lag, label in ((0, "registered entry "), (1, "next-session entry")):
        evs, _ = ve.price_events(ins_raw, entry_lag=lag, quiet=True)
        L.append(f"  2016-22 cell, {label}: "
                 f"{_fmt(iv._cell([e for e in evs if in_cell(e)], HORIZON, 'liquidity'))}")
    return "\n".join(L)


def main() -> int:
    census, large, events, status = build()
    text = report(census, large, events, status) + "\n" + posthoc_entry_lag(large)
    print(text)
    OUT_TXT.write_text(text + "\n")
    status.to_csv(OUT_CSV, index=False)
    print(f"\nreport -> {OUT_TXT}\nper-event status -> {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
