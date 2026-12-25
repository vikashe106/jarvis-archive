"""Audit stored daily bars for gaps, placeholder rows, splices and missing splits.

Reads local files only (no provider calls) and one symbol at a time, so it
fits on an 8 GB machine. Writes a per-finding CSV and a JSON summary, and
counts the panel label rows whose positional exit crosses a gap.

    python scripts/audit_bar_integrity.py --panel data/panels/swing_panel_10y.parquet

Exit 0 always: this is a measurement, not a gate. The swing backtest has its
own guard (`jarvis.research.swing_book`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.paths import data_root
from jarvis.research.bar_integrity import (
    affected_label_rows,
    flat_zero_volume_runs,
    session_gaps,
    suspected_identity_change,
    unexplained_jumps,
)

COLUMNS = ["date", "open", "high", "low", "close", "volume", "split_factor"]


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    return frame.sort_values("date").reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=data_root() / "panels/swing_panel.parquet")
    parser.add_argument("--horizons", default="5,10,20")
    parser.add_argument("--out", type=Path, default=data_root() / "research/bar_integrity")
    args = parser.parse_args()
    horizons = [int(h) for h in args.horizons.split(",")]

    daily = data_root() / "historical/daily"
    sessions = _read(daily / "SPY.parquet")["date"].tolist()
    keys = pq.read_table(args.panel, columns=["symbol", "date"]).to_pandas()
    keys["date"] = pd.to_datetime(keys["date"]).dt.date
    first, last = keys["date"].min(), keys["date"].max()
    by_symbol = keys.groupby("symbol")["date"].apply(set).to_dict()
    del keys

    findings: list[dict] = []
    affected: Counter = Counter()
    affected_symbols: dict[int, set] = {h: set() for h in horizons}
    affected_keys: list[tuple[str, object, int]] = []
    in_panel: Counter = Counter()
    ended = 0
    for symbol, panel_dates in sorted(by_symbol.items()):
        path = daily / f"{symbol}.parquet"
        if not path.exists():
            findings.append({"symbol": symbol, "kind": "no_bar_file"})
            continue
        frame = _read(path)
        if frame["date"].duplicated().any():
            findings.append({"symbol": symbol, "kind": "duplicate_dates",
                             "n": int(frame["date"].duplicated().sum())})
        bad = frame.index[~(frame["close"] > 0)]
        if len(bad):
            findings.append({"symbol": symbol, "kind": "nonpositive_close", "n": len(bad),
                             "date": str(frame["date"].iloc[bad[0]])})
        if frame["date"].iloc[-1] < last:
            ended += 1
        gaps = session_gaps(frame["date"].tolist(), sessions)
        for gap in gaps:
            if gap.resume < first or gap.after > last:
                continue
            findings.append({
                "symbol": symbol, "kind": "gap", "date": str(gap.after), "resume": str(gap.resume),
                "n": gap.missing_sessions,
                "identity_change_suspected": suspected_identity_change(frame, gap),
            })
        for h in horizons:
            rows = set(affected_label_rows(frame["date"].tolist(), gaps, h)) & panel_dates
            affected[h] += len(rows)
            affected_keys.extend((symbol, d, h) for d in rows)
            if rows:
                affected_symbols[h].add(symbol)
        for start, end, n in flat_zero_volume_runs(frame):
            if end >= first and start <= last:
                inside = sum(1 for d in frame["date"] if start <= d <= end and d in panel_dates)
                in_panel["placeholder_rows_in_panel"] += inside
                findings.append({"symbol": symbol, "kind": "flat_zero_volume", "date": str(start),
                                 "resume": str(end), "n": n, "panel_rows": inside})
        for date, move in unexplained_jumps(frame):
            if first <= date <= last:
                # a jump on day d corrupts features from d and the label of the rows before it
                inside = date in panel_dates
                in_panel["jumps_on_panel_rows"] += inside
                findings.append({"symbol": symbol, "kind": "jump", "date": str(date), "move": round(move, 4),
                                 "panel_row": inside})

    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(findings)
    stem = args.panel.stem
    table.to_csv(args.out / f"{stem}_findings.csv", index=False)
    gaps = table[table["kind"] == "gap"] if not table.empty else table
    summary = {
        "panel": str(args.panel), "panel_span": [str(first), str(last)],
        "symbols": len(by_symbol), "panel_rows_hint": "label rows counted against panel keys",
        "symbols_ending_before_panel_end": ended,
        "findings_by_kind": table["kind"].value_counts().to_dict() if not table.empty else {},
        "gap_symbols": int(gaps["symbol"].nunique()) if not gaps.empty else 0,
        "gaps_ge_5_sessions": int((gaps["n"] >= 5).sum()) if not gaps.empty else 0,
        "identity_change_suspected": sorted(gaps.loc[gaps["identity_change_suspected"].astype(bool), "symbol"].unique().tolist())
        if not gaps.empty else [],
        "label_rows_crossing_a_gap": {str(h): affected[h] for h in horizons},
        "label_symbols_crossing_a_gap": {str(h): len(affected_symbols[h]) for h in horizons},
    }
    summary.update(in_panel)
    pd.DataFrame(affected_keys, columns=["symbol", "date", "horizon"]).to_parquet(
        args.out / f"{stem}_gap_label_rows.parquet", index=False)
    (args.out / f"{stem}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "identity_change_suspected"}, indent=1))
    print(f"identity_change_suspected: {len(summary['identity_change_suspected'])} symbols "
          f"(first 40: {summary['identity_change_suspected'][:40]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
