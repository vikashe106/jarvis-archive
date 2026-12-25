"""Audit: how much did the split look-ahead in the liquid universe matter?

    python scripts/audit_universe_bias.py

Compares the biased snapshots (data/reference/liquid_universe_biased_v1, built
before b7f580b, screened on a close adjusted for LATER splits) with the rebuilt
ones (raw close). For every quarterly snapshot: names only in one of them, and
the equal-weight mean total return over the next 20 sessions minus SPY's, for
each universe -- the "universe drag" the research programme kept finding.
Descriptive (an audit), not a hypothesis test. Writes
data/research/audit/universe_bias.json.
"""

from __future__ import annotations

import datetime as dt
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from jarvis.storage.bars import BarRepository  # noqa: E402

DATA = Path(r"C:\Users\you\jarvis\data")
OLD = DATA / "reference/liquid_universe_biased_v1"
NEW = DATA / "reference/liquid_universe"
H = 20


def passed(folder: Path, date: str) -> set[str]:
    f = pd.read_parquet(folder / f"{date}.parquet")
    return set(f.loc[f["passed"], "symbol"].astype(str))


def main() -> int:
    repo = BarRepository(DATA / "historical")
    cache: dict[str, pd.Series] = {}

    def tr(sym: str) -> pd.Series | None:
        if sym not in cache:
            try:
                f = repo.read(sym, adjustment="total_return")
                cache[sym] = pd.Series(f["adj_close"].to_numpy(), index=pd.to_datetime(f["date"]))
            except Exception:
                cache[sym] = None
        return cache[sym]

    def fwd(sym: str, d0: pd.Timestamp) -> float | None:
        s = tr(sym)
        if s is None:
            return None
        after = s[s.index > d0]
        if len(after) < H + 1:
            return None
        return float(after.iloc[H] / after.iloc[0] - 1)

    rows = []
    dates = sorted(Path(p).stem for p in glob.glob(str(NEW / "*.parquet")))
    for d in dates:
        if not (OLD / f"{d}.parquet").exists():
            continue
        old, new = passed(OLD, d), passed(NEW, d)
        d0 = pd.Timestamp(d)
        spy = fwd("SPY", d0)
        if spy is None:
            continue
        def drag(names, d0=d0, spy=spy):
            r = [x for x in (fwd(s, d0) for s in names) if x is not None and abs(x) < 5]
            return (float(np.mean(r)) - spy, len(r)) if r else (None, 0)
        (od, _), (nd, _) = drag(old), drag(new)
        only_new, only_old = sorted(new - old), sorted(old - new)
        on_d, _ = drag(only_new)
        oo_d, _ = drag(only_old)
        rows.append({"date": d, "old": len(old), "new": len(new), "added": len(only_new), "removed": len(only_old),
                     "drag_old": od, "drag_new": nd, "drag_added_names": on_d, "drag_removed_names": oo_d,
                     "added_examples": only_new[:8], "removed_examples": only_old[:8]})
        print(f"{d}: old {len(old):4d} new {len(new):4d} +{len(only_new):3d} -{len(only_old):3d}  "
              f"drag old {od:+.3%} new {nd:+.3%}", flush=True)
    def avg(k):
        v = [r[k] for r in rows if r[k] is not None]
        return float(np.mean(v)) if v else None
    summary = {"snapshots": len(rows), "mean_size_old": avg("old"), "mean_size_new": avg("new"),
               "mean_added": avg("added"), "mean_removed": avg("removed"),
               "mean_20d_drag_vs_spy_old": avg("drag_old"), "mean_20d_drag_vs_spy_new": avg("drag_new"),
               "mean_20d_excess_added_names": avg("drag_added_names"),
               "mean_20d_excess_removed_names": avg("drag_removed_names"),
               "horizon_sessions": H, "generated": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    out = DATA / "research/audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "universe_bias.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
