"""Replay the pipeline's selection, point-in-time, at a list of past dates.

Writes the event file for the signal-lab spec
`hypotheses/drafts/SL-pipeline-pit-quarterly.yaml`: one row per stock the
pipeline would have CHOSEN on each date, dated by that date. It reads nothing
after a date while computing that date's picks, and it computes no forward
return at all. The forward test belongs to the signal lab, which reads this
file like any other event file, so the replay cannot grade itself.

Stages, with the same functions and the same `PipelineOptions` defaults as
`jarvis pipeline`:

    snapshot   scripts/build_apex_snapshot.build over PitBars (prices cut at T)
    1 screen   factor_screen
    2 cands    tech by dollar volume, top-N per non-tech sector above the 200d
    3 deep     deep_score with a PitLayer (filings filed by T, split-basis fixed)
    5 select   select_uncorrelated, quotas n_tech / n_nontech, corr 0.70

Left out, because their data is not point-in-time, and none of it changes which
names are chosen except where noted:

* stage 4's SEC-vs-vendor cross-check: the vendor serves today's figures. In
  the live pipeline it DROPS a name with 0 confirmed figures, so the replay can
  choose a name the live run would have dropped.
* Benford (stage 4): annotation only, no effect on selection.
* stage 6 optimizer weights and the core/diversifier ETFs: the lab tests the
  stock selection, equal-weighted.
* stages 7-8 (risk report, macro, catalysts).

Known look-ahead that remains, stated rather than hidden:

* The universe is the CURRENT SEC ticker map, so companies that delisted
  before today are missing at every past date (survivorship).
* `sectors.json`, Damodaran's ERP and industry betas are today's files.

Usage:
    python scripts/replay_pipeline_pit.py --dates 2025-06-30            # dry run, one date
    python scripts/replay_pipeline_pit.py --quarter-ends 2017-03-31 2025-03-31
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from jarvis.paths import data_root  # noqa: E402
from jarvis.portfolio.pipeline import PipelineOptions  # noqa: E402
from jarvis.research.fundamentals import FundamentalsRepository, TickerMap  # noqa: E402
from jarvis.research.pit_view import PitBars, PitLayer  # noqa: E402
from jarvis.storage.bars import BarRepository  # noqa: E402

OUT_REL = Path("research/pipeline_replay")


def quarter_ends(start: dt.date, end: dt.date) -> list[dt.date]:
    out = []
    for d in pd.date_range(start, end, freq="QE"):
        out.append(d.date())
    return out


def last_session_on_or_before(spy: pd.DataFrame, day: dt.date) -> dt.date:
    dates = pd.to_datetime(spy["date"]).dt.date
    eligible = dates[dates <= day]
    if eligible.empty:
        raise ValueError(f"no SPY session on or before {day}")
    return eligible.iloc[-1]


def rate_on(dgs10: list[tuple[str, float]], day: dt.date) -> tuple[float, str]:
    """DGS10 on the last observation on or before `day`. Treasury yields are not revised."""
    obs = [(d, v) for d, v in dgs10 if dt.date.fromisoformat(d) <= day]
    if not obs:
        raise ValueError(f"no DGS10 observation on or before {day}")
    d, v = obs[-1]
    return v / 100.0, f"FRED DGS10 {d}"


def replay_one(data: Path, T: dt.date, rf: float, rf_source: str, out: Path) -> dict:
    import build_apex_snapshot as snapshot_builder

    from jarvis.providers import damodaran
    from jarvis.research.screen import deep_score, factor_screen, select_uncorrelated

    opts = PipelineOptions()
    layer = PitLayer(data, T)
    sectors = json.loads((data / "reference/sectors.json").read_text(encoding="utf-8"))
    damo = damodaran.load(data / "reference")

    snap_path = out / f"snapshot_{T}.parquet"
    if snap_path.exists():
        snap = pd.read_parquet(snap_path)
    else:
        snap = snapshot_builder.build(
            FundamentalsRepository(data / "fundamentals"),
            PitBars(BarRepository(data / "historical"), T),
            TickerMap.load(data / "reference/sec_tickers.json"),
            T,
            verbose=False,
            checkpoint_path=out / f"snapshot_{T}.checkpoint.parquet",
        )
        snap.to_parquet(snap_path, index=False)
    log: dict = {"as_of": str(T), "rf": rf, "rf_source": rf_source, "snapshot_rows": len(snap)}

    def frames(sym):
        f = layer.bars.read(sym, adjustment="total_return")
        return None if f is None or f.empty else f

    scr = factor_screen(snap, frames, sectors, today=T)
    log["universe_after_rules"] = len(scr)

    liquid = scr[(scr.dollar_vol_m >= 100) & scr.above_sma200]
    tech = list(scr[scr.ai_tech & (scr.dollar_vol_m >= 100)].index[: opts.tech_candidates])
    nontech: list[str] = []
    for sec, g in liquid[~liquid.ai_tech].groupby("sector"):
        if sec != "UNKNOWN":
            nontech += list(g.index[: opts.per_sector])
    cands = list(dict.fromkeys(tech + nontech))
    log["candidates"] = len(cands)

    deep = deep_score(cands, scr, layer, sectors=sectors, damo=damo, rf=rf)
    log["deep_scored"] = len(deep)

    priced = layer.closes_many(list(deep.index))
    R = pd.DataFrame({n: priced[n].series for n in deep.index if priced[n].known}
                     ).pct_change(fill_method=None).tail(252)
    chosen, skipped = select_uncorrelated(deep, R, quotas={True: opts.n_tech, False: opts.n_nontech},
                                          threshold=opts.corr_threshold)
    log.update(chosen=chosen, skipped=skipped)

    rows = []
    for rank, sym in enumerate(chosen, 1):
        r = deep.loc[sym]
        rows.append({"date": T, "symbol": sym, "rank": rank, "score": float(r["score"]),
                     "ai_tech": bool(r["ai_tech"]), "sector": str(r.get("sector", "")),
                     "price": float(r["price"]) if "price" in r and pd.notna(r["price"]) else None})
    (out / f"log_{T}.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    return {"log": log, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dates", nargs="+", type=dt.date.fromisoformat)
    g.add_argument("--quarter-ends", nargs=2, type=dt.date.fromisoformat, metavar=("START", "END"))
    p.add_argument("--skip", nargs="*", type=dt.date.fromisoformat, default=[],
                   help="calendar dates to leave out (e.g. one already looked at)")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out-name", default="picks.parquet")
    args = p.parse_args(argv)

    data = Path(args.data) if args.data else data_root()
    out = data / OUT_REL
    out.mkdir(parents=True, exist_ok=True)

    days = args.dates or quarter_ends(*args.quarter_ends)
    days = [d for d in days if d not in set(args.skip)]
    spy = BarRepository(data / "historical").read("SPY", adjustment="none")
    sessions = [last_session_on_or_before(spy, d) for d in days]

    # The rates used are kept beside the picks, so a rerun reads the same ones.
    rates_path = out / "dgs10.json"
    if rates_path.exists():
        dgs10 = [tuple(x) for x in json.loads(rates_path.read_text(encoding="utf-8"))]
    else:
        from jarvis.config import get_settings
        from jarvis.providers.free_stack import from_settings

        stack = from_settings(get_settings(), data / "cache/free_stack")
        dgs10 = stack.fred("DGS10", dt.date(2010, 1, 1))
        rates_path.write_text(json.dumps(dgs10), encoding="utf-8")
    if not dgs10 or dt.date.fromisoformat(dgs10[0][0]) > min(sessions):
        raise SystemExit(f"{rates_path} does not reach back to {min(sessions)}")

    all_rows, summary = [], []
    for T in sessions:
        rf, src = rate_on(dgs10, T)
        print(f"{T}: rf {rf:.4f} ({src}) ...", flush=True)
        res = replay_one(data, T, rf, src, out)
        all_rows += res["rows"]
        lg = res["log"]
        summary.append({k: lg[k] for k in ("as_of", "snapshot_rows", "universe_after_rules", "candidates",
                                           "deep_scored")} | {"chosen": len(lg["chosen"])})
        print(f"    {summary[-1]}", flush=True)

    picks = pd.DataFrame(all_rows)
    picks.to_parquet(out / args.out_name, index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"wrote {len(picks)} picks over {len(sessions)} dates to {out / args.out_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
