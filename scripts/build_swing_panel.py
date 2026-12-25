"""Assemble the labelled swing panel over the liquid universe.

Joins `swing_features` to `swing_panel` labels for every name that was in the
liquid universe at the time, and writes one parquet the research scripts read.

Point-in-time throughout. A row dated D exists only if the symbol was in the
liquid-universe snapshot in force on D, its features use only bars up to D, and
its labels describe a position entered at the open of D+1. Names that later
delisted are present for the dates on which they were tradeable, which is the
entire reason the universe module refuses to filter history by exchange.

    python scripts/build_swing_panel.py --since 2024-04-01
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.providers.sic import sector_for
from jarvis.research.anomaly_features import (
    idiosyncratic_volatility,
    pct_of_52_week_high,
)
from jarvis.research.swing_features import compute_features
from jarvis.research.swing_panel import PanelConfig, build_labels
from jarvis.storage.bars import BarRepository
from jarvis.storage.liquid_universe import LiquidUniverseRepository

REPO = Path(__file__).resolve().parent.parent
BARS = REPO / "data/historical"
SNAPSHOTS = REPO / "data/reference/liquid_universe"
OUT = REPO / "data/panels"
BENCHMARK = "SPY"


def load_sectors() -> dict[str, str]:
    import json

    path = REPO / "data/reference/sectors.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    # The file already carries a resolved `sector`; `sector_for` is the
    # fallback so a re-fetch that only stored the SIC still works.
    return {
        symbol: entry.get("sector") or sector_for(entry.get("sic"))
        for symbol, entry in raw.items()
        if isinstance(entry, dict)
    }


def membership(store: LiquidUniverseRepository) -> pd.DataFrame:
    """Every (snapshot date, symbol) pair, with the window each snapshot rules.

    A snapshot governs from its own date until the day before the next one, so
    a row on 2024-08-15 uses the universe screened on 2024-06-30 -- the one that
    was knowable then.
    """
    dates = store.dates()
    rows = []
    for i, date in enumerate(dates):
        until = dates[i + 1] - dt.timedelta(days=1) if i + 1 < len(dates) else None
        for symbol in store.as_of(date):
            rows.append({"symbol": symbol, "from": date, "until": until})
    return pd.DataFrame(rows)


def _downcast(frame: pd.DataFrame) -> pd.DataFrame:
    """Features to float32; labels stay float64.

    Halves the panel. Features are ratios and distances where float32's
    seven significant digits are far more than a moving average carries,
    but forward returns feed the statistics directly and are left alone --
    saving a gigabyte is not worth wondering later whether a borderline
    p-value came from the precision.
    """
    out = frame.copy()
    for column in out.columns:
        if out[column].dtype != "float64":
            continue
        if column.startswith(("fwd_ret_", "excess_ret_", "entry_price")):
            continue
        out[column] = out[column].astype("float32")
    return out


def build(
    since: dt.date,
    limit: int | None,
    out_path: Path,
    horizons: tuple[int, ...] | None = None,
) -> Path:
    bars = BarRepository(BARS)
    store = LiquidUniverseRepository(SNAPSHOTS)
    sectors = load_sectors()

    members = membership(store)
    symbols = sorted(members["symbol"].unique())
    if limit:
        symbols = symbols[:limit]
    print(f"{len(symbols):,} symbols appear in at least one snapshot")

    data_end = max(
        (bars.coverage(s).end for s in symbols[:200] if bars.coverage(s).end),
        default=dt.date.today(),
    )
    print(f"data end taken as {data_end}")

    config = PanelConfig(horizons=horizons) if horizons else PanelConfig()
    bench_frame = bars.read(BENCHMARK, adjustment="split", adjust_ohlc=True)
    # The market series for idiosyncratic volatility. Read once: it is the same
    # regression input for every name.
    market = bench_frame[["date", "adj_close"]]
    bench = build_labels(bench_frame, data_end, config).set_index("date")

    windows = {
        symbol: group[["from", "until"]].to_records(index=False)
        for symbol, group in members.groupby("symbol")
    }

    # Streamed to disk one symbol at a time rather than accumulated and
    # concatenated. The 2.4-year panel was 1.7GB in memory; ten years is about
    # 7.7GB, and `pd.concat` transiently needs roughly double that because it
    # copies. Holding a list of frames was fine at the old size and fails at the
    # new one -- and it would fail after an hour of work, having done all of it.
    writer: pq.ParquetWriter | None = None
    schema: pa.Schema | None = None
    total_rows = 0
    kept_symbols = 0

    for i, symbol in enumerate(symbols, 1):
        if i % 100 == 0:
            print(f"  {i:,}/{len(symbols):,}", flush=True)
        frame = bars.read(symbol, adjustment="split", adjust_ohlc=True)
        if frame.empty or len(frame) < 320:
            continue

        features = compute_features(frame)
        # Literature features, batch-only. See anomaly_features for why they are
        # not part of the incremental family.
        features["pct_of_52w_high"] = pct_of_52_week_high(frame).to_numpy()
        features["idio_vol_60d"] = idiosyncratic_volatility(frame, market).to_numpy()
        labels = build_labels(frame, data_end, config)
        merged = features.merge(labels, on="date", how="inner")
        merged = merged[merged["date"] >= since]
        if merged.empty:
            continue

        # Keep only the dates on which this name was actually in the universe.
        keep = pd.Series(False, index=merged.index)
        for start, until in windows[symbol]:
            in_window = merged["date"] >= start
            if until is not None:
                in_window &= merged["date"] <= until
            keep |= in_window
        merged = merged[keep]
        if merged.empty:
            continue

        merged.insert(0, "symbol", symbol)
        merged["sector"] = sectors.get(symbol, "UNKNOWN")

        # Excess over the benchmark, computed per symbol so nothing has to wait
        # for the whole panel to exist. Not factor-neutral, and the panel module
        # says so; it removes the most obvious component only.
        for horizon in config.horizons:
            mapped = merged["date"].map(bench[f"fwd_ret_{horizon}d"])
            merged[f"excess_ret_{horizon}d"] = merged[f"fwd_ret_{horizon}d"] - mapped

        merged = _downcast(merged)
        table = pa.Table.from_pandas(merged, preserve_index=False)
        if writer is None:
            schema = table.schema
            writer = pq.ParquetWriter(out_path, schema, compression="zstd")
        else:
            table = table.cast(schema)
        writer.write_table(table)
        total_rows += len(merged)
        kept_symbols += 1

    if writer is None:
        raise SystemExit("no rows produced")
    writer.close()
    print()
    print(f"{total_rows:,} rows from {kept_symbols:,} symbols -> {out_path}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", default="2024-04-01")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="swing_panel.parquet")
    parser.add_argument(
        "--horizons",
        nargs="*",
        type=int,
        default=None,
        help="forward-return horizons in sessions. Default is the 2-20 day "
        "swing set. Pass something like 63 126 252 to label a panel at "
        "quarterly, half-yearly and annual holds -- the cost drag falls "
        "roughly with the holding period, so a 6-month hold pays about a "
        "sixth of what a 20-day hold pays for the same edge.",
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    path = build(
        dt.date.fromisoformat(args.since),
        args.limit or None,
        OUT / args.out,
        tuple(args.horizons) if args.horizons else None,
    )

    # Summaries read back only the columns each one needs. Loading the whole
    # panel to count sectors would undo the point of streaming it out.
    dates = pd.read_parquet(path, columns=["date"])["date"]
    print(f"{dates.min()} -> {dates.max()}   {dates.nunique():,} dates")
    del dates

    print()
    first = (tuple(args.horizons) if args.horizons else PanelConfig().horizons)[0]
    print(f"label availability ({first}d):")
    print(pd.read_parquet(path, columns=[f"exit_kind_{first}d"])[f"exit_kind_{first}d"]
          .value_counts().to_string())

    print()
    print("rows per sector:")
    print(pd.read_parquet(path, columns=["sector"])["sector"]
          .value_counts().head(12).to_string())

    size_mb = path.stat().st_size / 1e6
    print()
    print(f"on disk: {size_mb:,.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
