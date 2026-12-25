"""Compare predictive models on real market data.

Builds a cross-sectional panel from the cached bars and asks every candidate the
same question: will this security beat SPY over the next 20 sessions?

Excess over the benchmark rather than raw direction, deliberately. A model
rewarded for predicting that a stock rose in a rising market learns beta and
gets adopted for it.

Observations are sampled every fifth session. With a 20-day horizon, adjacent
daily rows share 95% of their label window; keeping all of them would inflate
the apparent sample size roughly twentyfold without adding information.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.research.models import build_labels, compare_models
from jarvis.statistics.significance import effective_sample_size
from jarvis.storage.bars import BarRepository

HORIZON = 20
SAMPLE_EVERY = 5
LOOKBACKS = (5, 20, 60, 120)
MIN_ROWS = 400
MIN_PRICE = 5.0
MIN_DOLLAR_VOLUME = 5_000_000.0
BENCHMARK = "SPY"


def features_for(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-symbol features, every one computed from bars at or before its row."""
    close = frame["adj_close"].astype("float64")
    high = frame["high"].astype("float64")
    low = frame["low"].astype("float64")
    volume = frame["volume"].astype("float64")
    daily = close.pct_change()

    out = pd.DataFrame({"date": frame["date"].to_numpy()})
    for lookback in LOOKBACKS:
        out[f"ret_{lookback}d"] = (close / close.shift(lookback) - 1.0).to_numpy()

    out["vol_20d"] = daily.rolling(20).std().to_numpy()
    out["vol_ratio"] = (
        daily.rolling(20).std() / daily.rolling(120).std().replace(0, np.nan)
    ).to_numpy()
    out["range_20d"] = (
        ((high - low) / close.replace(0, np.nan)).rolling(20).median().to_numpy()
    )
    out["above_200dma"] = (close > close.rolling(200).mean()).astype("float64").to_numpy()
    out["dist_52w_high"] = (close / close.rolling(252).max() - 1.0).to_numpy()
    out["log_dollar_volume"] = (
        np.log10((close * volume).rolling(20).median().clip(lower=1.0))
    ).to_numpy()

    # The label. shift(-HORIZON) reaches into the future on purpose; those rows
    # are dropped where the future has not happened yet.
    out["forward"] = (close.shift(-HORIZON) / close - 1.0).to_numpy()
    out["_price"] = close.to_numpy()
    out["_dollar_volume"] = (close * volume).rolling(20).median().to_numpy()
    return out


def build_panel(
    bars: BarRepository, start: dt.date, end: dt.date, max_symbols: int
) -> pd.DataFrame:
    benchmark = bars.read(BENCHMARK, adjustment="split")
    benchmark = benchmark[
        (benchmark["date"] >= start) & (benchmark["date"] <= end)
    ]
    bench_close = benchmark["adj_close"].astype("float64")
    bench = pd.DataFrame(
        {
            "date": benchmark["date"].to_numpy(),
            "bench_forward": (bench_close.shift(-HORIZON) / bench_close - 1.0).to_numpy(),
        }
    )

    frames: list[pd.DataFrame] = []
    kept = 0
    for symbol in bars.symbols():
        if symbol == BENCHMARK or kept >= max_symbols:
            continue
        frame = bars.read(symbol, adjustment="split")
        frame = frame[(frame["date"] >= start) & (frame["date"] <= end)]
        if len(frame) < MIN_ROWS:
            continue

        rows = features_for(frame.reset_index(drop=True))
        # Liquidity and price filters applied per row, not per symbol: a stock
        # that became liquid in 2022 was not tradable at this size in 2017.
        rows = rows[
            (rows["_price"] >= MIN_PRICE)
            & (rows["_dollar_volume"] >= MIN_DOLLAR_VOLUME)
        ]
        rows = rows.dropna()
        if rows.empty:
            continue
        rows["symbol"] = symbol
        frames.append(rows)
        kept += 1

    if not frames:
        return pd.DataFrame()

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.merge(bench, on="date", how="inner").dropna()

    # Thin on a grid of dates shared by every symbol, not per symbol. Sampling
    # each symbol on its own every-fifth-row grid scatters them across
    # different dates and destroys the cross-section -- the panel then has a
    # handful of names per date and no decile to rank.
    grid = np.sort(panel["date"].unique())[::SAMPLE_EVERY]
    panel = panel[panel["date"].isin(grid)]

    # Chronological order is load-bearing: walk-forward splits assume it.
    return panel.sort_values(["date", "symbol"]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", type=int, default=300)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--min-train",
        type=int,
        default=250,
        help="training periods before the first test fold, in sampled dates",
    )
    parser.add_argument("--start", default="2016-01-04")
    args = parser.parse_args()

    bars = BarRepository(Path("data/historical"))
    print("building panel...", flush=True)
    panel = build_panel(
        bars,
        dt.date.fromisoformat(args.start),
        dt.date(2026, 8, 31),
        max_symbols=args.symbols,
    )
    if panel.empty:
        print("no usable observations")
        return 1

    y = build_labels(
        panel["forward"].to_numpy(), panel["bench_forward"].to_numpy()
    )
    X = panel.drop(
        columns=["date", "symbol", "forward", "bench_forward", "_price", "_dollar_volume"]
    )

    print(f"panel        {len(X):,} rows x {X.shape[1]} features")
    print(f"symbols      {panel['symbol'].nunique():,}")
    print(f"dates        {panel['date'].min()} .. {panel['date'].max()}")
    print(f"base rate    {y.mean():.1%} beat {BENCHMARK} over {HORIZON} sessions")
    ess = effective_sample_size(panel["forward"].to_numpy())
    print(f"effective n  {ess:,.0f} of {len(X):,} raw")
    print()

    comparison = compare_models(
        X,
        y,
        times=panel["date"].to_numpy(),
        n_folds=args.folds,
        label_span=HORIZON,
        embargo=10,
        min_train=args.min_train,
    )
    print(comparison.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
