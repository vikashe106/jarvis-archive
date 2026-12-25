"""Measure what a panel rebuild changed. A measurement, not a trial.

Reads only key and label columns, one panel at a time, and reports the facts
earlier studies leaned on (ledger 40 and 43): how labels were formed, the share
of names beating SPY over the horizon, and the equal-weight universe excess per
date. No selection, no signal, nothing tuned.

    python scripts/compare_panels.py swing_panel_10y.parquet swing_panel_10y_v2.parquet --horizon 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.paths import data_root


def facts(path: Path, horizon: int, until: pd.Timestamp | None) -> tuple[dict, pd.Series, pd.Index]:
    cols = ["date", "symbol", f"fwd_ret_{horizon}d", f"excess_ret_{horizon}d", f"exit_kind_{horizon}d"]
    p = pd.read_parquet(path, columns=cols)
    p["date"] = pd.to_datetime(p["date"])
    if until is not None:
        p = p[p["date"] <= until]
    kinds = p[f"exit_kind_{horizon}d"].value_counts().to_dict()
    lab = p[p[f"excess_ret_{horizon}d"].notna()]
    excess = lab[f"excess_ret_{horizon}d"]
    by_date = lab.groupby("date")[f"excess_ret_{horizon}d"].mean()
    # Non-overlapping dates only for the headline mean, so its spread is not
    # h-fold overstated by overlapping windows.
    sparse = by_date.iloc[::horizon]
    out = {
        "rows": len(p), "symbols": int(p["symbol"].nunique()), "dates": int(p["date"].nunique()),
        "span": [str(p["date"].min().date()), str(p["date"].max().date())],
        "label_kinds": {str(k): int(v) for k, v in kinds.items()},
        "share_beating_spy": round(float((excess > 0).mean()), 4),
        "median_excess_bps": round(float(excess.median()) * 1e4, 1),
        "ew_universe_excess_bps_per_date": round(float(by_date.mean()) * 1e4, 1),
        "ew_universe_excess_bps_nonoverlapping": round(float(sparse.mean()) * 1e4, 1),
        "nonoverlapping_dates": len(sparse),
        "nonoverlapping_se_bps": round(float(sparse.std(ddof=1) / np.sqrt(len(sparse))) * 1e4, 1),
    }
    keys = pd.Index(p["symbol"].astype(str) + "|" + p["date"].dt.strftime("%Y-%m-%d"))
    return out, by_date, keys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--common-end", action="store_true",
                        help="truncate both panels at the earlier last date")
    args = parser.parse_args()
    root = data_root() / "panels"
    old_path, new_path = root / args.old, root / args.new

    until = None
    if args.common_end:
        ends = [pd.read_parquet(p, columns=["date"])["date"].max() for p in (old_path, new_path)]
        until = pd.Timestamp(min(ends))
    old, old_dates, old_keys = facts(old_path, args.horizon, until)
    new, new_dates, new_keys = facts(new_path, args.horizon, until)
    shift = (new_dates - old_dates).dropna()
    report = {
        "horizon": args.horizon, "common_end": None if until is None else str(until.date()),
        "old": old, "new": new,
        "rows_only_in_old": int((~old_keys.isin(new_keys)).sum()),
        "rows_only_in_new": int((~new_keys.isin(old_keys)).sum()),
        "per_date_universe_excess_shift_bps": {
            "mean": round(float(shift.mean()) * 1e4, 1), "median": round(float(shift.median()) * 1e4, 1),
            "p05": round(float(shift.quantile(0.05)) * 1e4, 1), "p95": round(float(shift.quantile(0.95)) * 1e4, 1),
        },
        "note": "Measurement of the comparator, not a test of any signal.",
    }
    print(json.dumps(report, indent=1))
    out = data_root() / "research/bar_integrity" / f"compare_{Path(args.old).stem}_vs_{Path(args.new).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
