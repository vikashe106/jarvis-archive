"""Walk the value/quality screen forward through time, with a placebo.

Closes the Universe-scanner open item in jarvis_map.yaml: "Value screen
(CURRENT_TASK.md) has not been walked forward or placebo-tested."

    python scripts/walkforward_value_screen.py --register   # once, before looking
    python scripts/walkforward_value_screen.py              # run and record

What is replayed. At every quarter-end with a liquid-universe snapshot, the
screen in `rank_by_value_quality.py` is rebuilt *as it would have been built
that day*: the universe is that snapshot's passed names (not today's candidate
list, which would be survivorship by construction), fundamentals are the facts
filed on or before the date (`compute_features` is point-in-time), and the
valuation uses that day's raw close. The same filters, the same winsorised
z-scores, the same equal-weighted value and quality legs. Nothing is tuned:
the screen is imported, not re-implemented, wherever it exposes a function.

What is measured. The screen's product is a ten-name list to hold, so the
primary statistic is the top-10 equal-weighted total return over the next 63
sessions minus the equal-weighted return of every name the screen *scored*
that quarter (the eligible set -- profitable, USD, complete). Comparing with the
eligible set rather than SPY isolates the ranking from the filters: a
profitable-companies tilt is not evidence the ordering adds anything.

The placebo draws ten names at random from the same eligible set, 2,000 times
per quarter, and asks where the real list's mean excess sits in that
distribution. A sector-neutral placebo draws within the real list's sector
mix, so a sector bet cannot pass as selection.

Known biases, stated rather than hidden:
  - fundamentals are cached for ~2,700 companies fetched in current-liquidity
    order, so a company that was liquid in 2017 and gone by 2024 is more
    likely to be missing. Coverage is reported per quarter.
  - a name whose bars end inside the holding window is held to its last bar and
    then in cash. A delisting return is not modelled, which flatters any list
    that holds failing companies -- this screen's profitability filter makes
    that less likely, not impossible.
  - filed share counts are not put on the price's split basis (that is the
    open fix/split-share-counts branch), so a split between the filing and the
    rebalance date mis-states market cap for that one name and quarter.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from jarvis.paths import data_root
from jarvis.research.fundamental_features import compute_features
from jarvis.research.fundamental_universe import FilerClass, UniverseScreen, classify
from jarvis.research.fundamentals import (
    FundamentalsRepository,
    TickerMap,
    reporting_currency,
)
from jarvis.research.hypothesis_registry import (
    Hypothesis,
    HypothesisRegistry,
    HypothesisStatus,
)
from jarvis.storage.bars import total_return_adjust
from scripts.rank_by_value_quality import GROWTH, INVERTED, QUALITY, VALUE, winsorized_z

REPO = Path(__file__).resolve().parents[1]

HORIZON = 63
TOP_N = 10
MIN_DOLLAR_VOLUME = 50e6  # the screen's own default
COST_BPS_PER_SIDE = 20.0  # ADV ladder, >= $50M names
PLACEBO_DRAWS = 2000
SEED = 20261213
MAX_PRICE_STALENESS_DAYS = 7

HYPOTHESIS = Hypothesis(
    statement=(
        "The value/quality screen's top 10 names, rebuilt point-in-time each "
        "quarter, outperform the equal-weighted set of every name the screen "
        "scored that quarter over the following 63 sessions, net of costs."
    ),
    prediction=(
        "No detectable outperformance. Point-in-time fundamentals were rejected "
        "here at -0.04%/month (p=0.90). Predicted: mean quarterly net excess "
        "within +/-1.0%, one-sided p above the family-wise alpha, and the real "
        "list inside the central 90% of the random-ten placebo."
    ),
    feature_family="value_quality_screen:value_z+quality_z equal weight",
    universe=(
        "passed names of each quarterly liquid-universe snapshot 2016-03-31 to "
        "2026-06-30 with dollar volume >= $50M, OPERATING filer, USD reporting, "
        "positive E/P, OCF yield and operating margin, all value components and "
        ">= 4 of 5 quality components, a bar within 7 days of the date"
    ),
    horizon="63 sessions, quarterly rebalance",
    success_criteria={
        "metric": "mean over quarters of top-10 EW total return minus eligible-set EW, "
        "net of 20bps per side on top-10 turnover",
        "test": "one-sided t on quarterly net excess, Newey-West lag 1",
        "alpha": "HypothesisRegistry.required_evidence at evaluation time",
        "placebo": "real mean excess above 95th percentile of 2,000 random-ten draws "
        "per quarter from the eligible set (mean across quarters)",
        "sector_placebo": "also above 95th percentile when draws match the real "
        "list's sector counts",
        "split_half": "net excess positive in both 2016-2020 and 2021-2026",
        "min_quarters": 30,
        "script": "scripts/walkforward_value_screen.py",
    },
)


# -- data -------------------------------------------------------------------


class Bars:
    """Raw close and total-return series per symbol, each loaded once."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._cache: dict[str, tuple[pd.Series, pd.Series] | None] = {}

    def get(self, sym: str) -> tuple[pd.Series, pd.Series] | None:
        if sym in self._cache:
            return self._cache[sym]
        path = self.root / f"{sym}.parquet"
        out = None
        if path.exists():
            df = pd.read_parquet(path).sort_values("date").reset_index(drop=True)
            if len(df) > 0:
                idx = pd.to_datetime(df["date"]).to_numpy()
                raw = pd.Series(df["close"].to_numpy(dtype=float), index=idx)
                adj = total_return_adjust(df)
                adj = pd.Series(np.asarray(adj, dtype=float), index=idx)
                out = (raw, adj)
        self._cache[sym] = out
        return out

    def close_on(self, sym: str, day: pd.Timestamp) -> float | None:
        got = self.get(sym)
        if got is None:
            return None
        raw = got[0].loc[:day]
        if raw.empty or (day - raw.index[-1]).days > MAX_PRICE_STALENESS_DAYS:
            return None
        return float(raw.iloc[-1])

    def forward_return(self, sym: str, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
        """Total return from the last bar on/before start to the last bar on/before end."""
        got = self.get(sym)
        if got is None:
            return None
        adj = got[1]
        a = adj.loc[:start]
        if a.empty or (start - a.index[-1]).days > MAX_PRICE_STALENESS_DAYS:
            return None
        b = adj.loc[:end]
        p0, p1 = float(a.iloc[-1]), float(b.iloc[-1])
        if not (p0 > 0 and np.isfinite(p1)):
            return None
        return p1 / p0 - 1.0


def quarter_dates(snap_dir: Path) -> list[dt.date]:
    return sorted(dt.date.fromisoformat(p.stem) for p in snap_dir.glob("*.parquet"))


# -- the screen at one date -------------------------------------------------


def score_quarter(
    as_of: dt.date,
    snap: pd.DataFrame,
    mapping: TickerMap,
    companies: dict,
    repo: FundamentalsRepository,
    bars: Bars,
    screen: UniverseScreen,
) -> tuple[pd.DataFrame, dict[str, int]]:
    day = pd.Timestamp(as_of)
    rejected: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    rows = []
    elig = snap[(snap["passed"]) & (snap["dollar_volume"] >= MIN_DOLLAR_VOLUME)]
    for sym in elig["symbol"].astype(str).str.upper():
        cik = mapping.cik(sym)
        if cik is None:
            reject("no CIK")
            continue
        # Not cached across quarters: parsed company facts run to tens of MB
        # each, and a per-worker cache of ~1,000 of them exhausted 8 GB of RAM.
        company = repo.read(cik) if repo.has(cik) else None
        if company is None:
            reject("no filings cached")
            continue
        verdict, _ = classify(company, as_of, screen)
        if verdict is not FilerClass.OPERATING:
            reject(verdict.name)
            continue
        if reporting_currency(company) != "USD":
            reject("not USD")
            continue
        close = bars.close_on(sym, day)
        if close is None:
            reject("stale or missing bars")
            continue
        feats = compute_features(company, as_of, price=close)
        d = {f: getattr(feats, f, None) for f in (*VALUE, *QUALITY, *GROWTH)}
        if d["earnings_yield"] is None or d["operating_cash_flow_yield"] is None:
            reject("no valuation")
            continue
        if d["earnings_yield"] <= 0 or d["operating_cash_flow_yield"] <= 0:
            reject("unprofitable")
            continue
        if d["operating_margin"] is None or d["operating_margin"] <= 0:
            reject("operating loss")
            continue
        if any(d[c] is None for c in VALUE):
            reject("incomplete value")
            continue
        if sum(d[c] is None for c in QUALITY) > 1:
            reject("incomplete quality")
            continue
        rows.append({"symbol": sym, **{k: (np.nan if v is None else float(v)) for k, v in d.items()}})

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, rejected
    for col in (*VALUE, *QUALITY):
        z = winsorized_z(frame[col].astype(float))
        frame[f"z_{col}"] = -z if col in INVERTED else z
    frame["value_z"] = frame[[f"z_{c}" for c in VALUE]].mean(axis=1)
    frame["quality_z"] = frame[[f"z_{c}" for c in QUALITY]].mean(axis=1)
    frame["score"] = frame[["value_z", "quality_z"]].mean(axis=1)
    frame = frame.sort_values("score", ascending=False).reset_index(drop=True)
    return frame, rejected


# -- statistics -------------------------------------------------------------


def newey_west_t(x: np.ndarray, lag: int = 1) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    var = (e @ e) / n
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1)
        var += 2 * w * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(var, 1e-18) / n)
    return float(x.mean() / se)


def one_sided_p(t: float, df: int) -> float:
    try:
        from scipy import stats

        return float(stats.t.sf(t, df))
    except Exception:  # pragma: no cover - scipy is a research dependency
        return float(0.5 * math.erfc(t / math.sqrt(2)))


def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


# -- one quarter, self-contained so quarters can run in parallel -------------

_STATE: dict = {}


def _state() -> dict:
    """Per-process data handles, built once per worker."""
    if not _STATE:
        data = data_root()
        bars = Bars(data / "historical/daily")
        _STATE.update(
            data=data,
            snap_dir=data / "reference/liquid_universe",
            bars=bars,
            mapping=TickerMap.from_payload(
                json.loads((data / "reference/sec_tickers.json").read_text(encoding="utf-8"))
            ),
            repo=FundamentalsRepository(data / "fundamentals"),
            sectors=json.loads((data / "reference/sectors.json").read_text(encoding="utf-8")),
            screen=UniverseScreen(),
            companies={},
            spy=bars.get("SPY"),
        )
    return _STATE


def run_quarter(as_of_iso: str) -> dict | None:
    st = _state()
    as_of = dt.date.fromisoformat(as_of_iso)
    bars, spy = st["bars"], st["spy"]
    sessions = spy[1].index
    start = pd.Timestamp(as_of)
    pos = sessions.searchsorted(start, side="right") - 1
    if pos < 0 or pos + HORIZON >= len(sessions):
        return None
    end = sessions[pos + HORIZON]
    snap = pd.read_parquet(st["snap_dir"] / f"{as_of_iso}.parquet")
    n_liquid = int(((snap["passed"]) & (snap["dollar_volume"] >= MIN_DOLLAR_VOLUME)).sum())
    frame, rejected = score_quarter(
        as_of, snap, st["mapping"], st["companies"], st["repo"], bars, st["screen"]
    )
    if len(frame) < 50:
        print(f"{as_of}: only {len(frame)} scored, skipped", flush=True)
        return None
    frame["fwd"] = [bars.forward_return(s, start, end) for s in frame["symbol"]]
    frame = frame.dropna(subset=["fwd"]).reset_index(drop=True)
    frame["sector"] = [st["sectors"].get(s, {}).get("sector", "UNKNOWN") for s in frame["symbol"]]

    # Seeded per quarter, so the result does not depend on worker scheduling.
    rng = np.random.default_rng(SEED + as_of.toordinal())
    top = frame.head(TOP_N)
    decile = frame.head(max(TOP_N, len(frame) // 10))
    r_top = float(top["fwd"].mean())
    r_dec = float(decile["fwd"].mean())
    r_all = float(frame["fwd"].mean())
    r_spy = float(spy[1].loc[:end].iloc[-1] / spy[1].loc[:start].iloc[-1] - 1)

    fwd = frame["fwd"].to_numpy()
    draws = np.array(
        [fwd[rng.choice(len(fwd), TOP_N, replace=False)].mean() for _ in range(PLACEBO_DRAWS)]
    )
    by_sector = {s: g["fwd"].to_numpy() for s, g in frame.groupby("sector")}
    need = top["sector"].value_counts().to_dict()
    sdraws = np.empty(PLACEBO_DRAWS)
    for i in range(PLACEBO_DRAWS):
        picks = [
            by_sector[s][rng.choice(len(by_sector[s]), k, replace=len(by_sector[s]) < k)]
            for s, k in need.items()
        ]
        sdraws[i] = np.concatenate(picks).mean()

    return {
        "as_of": as_of_iso,
        "end": end.date().isoformat(),
        "liquid": n_liquid,
        "scored": len(frame),
        "coverage": len(frame) / max(n_liquid, 1),
        "no_filings": rejected.get("no filings cached", 0),
        "top": " ".join(top["symbol"]),
        "r_top": r_top,
        "r_decile": r_dec,
        "r_eligible": r_all,
        "r_spy": r_spy,
        "excess_gross": r_top - r_all,
        "excess_decile": r_dec - r_all,
        "ic": spearman(frame["score"], frame["fwd"]),
        "placebo_draws": draws - r_all,
        "sector_draws": sdraws - r_all,
    }


def _print_quarter(q: dict) -> None:
    print(
        f"{q['as_of']}  scored {q['scored']:>4}/{q['liquid']:<4}  top {q['r_top']*100:+6.1f}%  "
        f"elig {q['r_eligible']*100:+6.1f}%  gross xs {q['excess_gross']*100:+6.2f}%  "
        f"IC {q['ic']:+.3f}",
        flush=True,
    )


# -- main -------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--register", action="store_true", help="pre-register and stop")
    ap.add_argument("--no-record", action="store_true", help="run without recording a result")
    ap.add_argument("--registry", default=str(REPO / "hypothesis_registry.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    registry = HypothesisRegistry(Path(args.registry))
    if args.register:
        h = registry.register(HYPOTHESIS)
        print(f"registered {h.hypothesis_id} at {h.registered_at.isoformat()}")
        print(registry.required_evidence(extra_trials=1).render())
        return 0
    found = registry.get(HYPOTHESIS.hypothesis_id)
    if found is None and not args.no_record:
        print("not pre-registered; run with --register first (or --no-record)")
        return 2
    if found is not None and found.status.is_tested and not args.no_record:
        print(f"{found.hypothesis_id} already has a result ({found.status}); --no-record to re-run")
        return 2

    data = data_root()
    snap_dir = data / "reference/liquid_universe"
    dates = [d for d in quarter_dates(snap_dir) if d <= dt.date(2026, 6, 30)]

    results: list[dict] = []
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_quarter, d.isoformat()) for d in dates]
            for f in as_completed(futs):
                q = f.result()
                if q is not None:
                    results.append(q)
                    _print_quarter(q)
    else:
        for d in dates:
            q = run_quarter(d.isoformat())
            if q is not None:
                results.append(q)
                _print_quarter(q)

    # Turnover depends on the previous quarter's list, so cost is charged here,
    # after every quarter is in, in date order.
    per_q = sorted(results, key=lambda q: q["as_of"])
    prev_top: set[str] = set()
    for q in per_q:
        top_set = set(q["top"].split())
        q["turnover"] = 1.0 if not prev_top else len(top_set - prev_top) / TOP_N
        q["excess_net"] = q["excess_gross"] - 2 * q["turnover"] * COST_BPS_PER_SIDE / 1e4
        prev_top = top_set

    if len(per_q) < 1:
        print("no quarters")
        return 1

    df = pd.DataFrame([{k: v for k, v in q.items() if not k.endswith("_draws")} for q in per_q])
    xs = df["excess_net"].to_numpy()
    t = newey_west_t(xs)
    p = one_sided_p(t, len(xs) - 1)
    # placebo: average of the per-quarter random draws, aligned by draw index
    pl = np.mean([q["placebo_draws"] for q in per_q], axis=0)
    spl = np.mean([q["sector_draws"] for q in per_q], axis=0)
    real = float(df["excess_gross"].mean())
    pct = float((pl < real).mean())
    spct = float((spl < real).mean())
    first = df[df["as_of"] < "2021-01-01"]["excess_net"].mean()
    second = df[df["as_of"] >= "2021-01-01"]["excess_net"].mean()
    bar = registry.required_evidence(extra_trials=1)

    gates = {
        "enough_quarters": len(df) >= 30,
        "significant": bool(p < bar.bonferroni_alpha),
        "placebo": pct >= 0.95,
        "sector_placebo": spct >= 0.95,
        "split_half": bool(first > 0 and second > 0),
    }
    passed = all(gates.values())

    print("\n" + "=" * 78)
    print(f"quarters {len(df)}   {df['as_of'].iloc[0]} .. {df['as_of'].iloc[-1]}")
    print(f"mean coverage of liquid names        {df['coverage'].mean():.1%}")
    print(f"mean quarterly top-10 return         {df['r_top'].mean()*100:+.2f}%")
    print(f"mean quarterly eligible-set return   {df['r_eligible'].mean()*100:+.2f}%")
    print(f"mean quarterly SPY return            {df['r_spy'].mean()*100:+.2f}%")
    print(f"mean excess, gross                   {real*100:+.2f}%")
    print(f"mean excess, net of costs            {xs.mean()*100:+.2f}%  t(NW)={t:.2f}  p={p:.3f}")
    print(f"top-decile excess                    {df['excess_decile'].mean()*100:+.2f}%")
    print(f"mean rank IC                         {df['ic'].mean():+.4f}  "
          f"(positive in {(df['ic'] > 0).mean():.0%} of quarters)")
    print(f"placebo percentile (random ten)      {pct:.3f}")
    print(f"placebo percentile (sector-matched)  {spct:.3f}")
    print(f"halves: 2016-2020 {first*100:+.2f}%   2021-2026 {second*100:+.2f}%")
    print(f"family-wise alpha                    {bar.bonferroni_alpha:.5f}")
    print("gates: " + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in gates.items()))
    print("VERDICT: " + ("SUPPORTED" if passed else "REJECTED"))

    out = Path(args.out) if args.out else data / "research/value_screen_walkforward.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"per-quarter detail: {out}")

    if not args.no_record and found is not None:
        result = {
            "quarters": int(len(df)),
            "mean_excess_gross": real,
            "mean_excess_net": float(xs.mean()),
            "t_newey_west": t,
            "p_one_sided": p,
            "family_wise_alpha": bar.bonferroni_alpha,
            "mean_ic": float(df["ic"].mean()),
            "placebo_percentile": pct,
            "sector_placebo_percentile": spct,
            "half_2016_2020": float(first),
            "half_2021_2026": float(second),
            "mean_coverage": float(df["coverage"].mean()),
            "gates": gates,
        }
        status = HypothesisStatus.TESTED_SUPPORTED if passed else HypothesisStatus.TESTED_REJECTED
        registry.record_result(
            found.hypothesis_id,
            status,
            result,
            conclusion=("supported" if passed else "reject; " + ", ".join(k for k, v in gates.items() if not v) + " failed"),
        )
        print(f"recorded {found.hypothesis_id} as {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
