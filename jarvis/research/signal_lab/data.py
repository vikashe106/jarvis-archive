"""A dates x symbols panel built from the bar store, point in time.

Two price families live side by side, and keeping them apart is the point.

- **Raw** close and raw volume decide eligibility: the price floor and the
  dollar-volume floor are about what could really have been traded on the day,
  so they read what the tape printed. (EODHD's volume is de-split-adjusted at
  ingest, so stored volume is raw too; see `providers/market/eodhd.py`.)
- **Adjusted** open and close measure returns. Every column moves by the same
  close-derived factor (`apply_close_factor`, which is what
  `BarRepository.read(adjust_ohlc=True)` applies), because an entry at the open
  and an exit at the close is exactly the calculation that read a 10-for-1 split
  as a 900% one-day gain, twice, in this project's history.

The calendar is the benchmark's sessions. A symbol missing a session has NaN
there; nothing is forward-filled, since a filled price is a trade that could
not have happened.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.storage.bars import BarRepository, apply_close_factor

__all__ = ["Panel", "PanelError", "load_panel"]


class PanelError(RuntimeError):
    """The data cannot support the experiment as specified."""


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    symbols: list[str]
    adj_open: np.ndarray  # T x N, total-return adjusted, same factor as close
    adj_close: np.ndarray  # T x N
    raw_close: np.ndarray  # T x N
    raw_volume: np.ndarray  # T x N
    bench_open: np.ndarray  # T, adjusted
    bench_close: np.ndarray  # T, adjusted
    benchmark: str
    skipped: dict[str, int] = field(default_factory=dict)
    # Loaded only when asked for (`load_panel(..., high_low=True)`): ADX needs
    # them, nothing else does, and they cost two more T x N arrays.
    adj_high: np.ndarray | None = None
    adj_low: np.ndarray | None = None

    @property
    def column(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.symbols)}

    def index_on_or_before(self, day: pd.Timestamp) -> int:
        """Last session on or before `day`, or -1 if none."""
        return int(self.dates.searchsorted(day, side="right")) - 1

    def eligibility(self, min_price: float, min_dollar_volume: float,
                    lookback: int) -> np.ndarray:
        """T x N booleans: passed both RAW floors as of that session's close.

        The median is over the `lookback` sessions ending on (and including)
        the signal date, which is all known by the time the entry at the next
        open is decided. At least 80% of the window must have printed; a name
        that barely traded is not liquid because its few prints were large.
        """
        median = self.median_dollar_volume(lookback)
        price_ok = np.nan_to_num(self.raw_close, nan=0.0) >= min_price
        volume_ok = np.nan_to_num(median, nan=0.0) >= min_dollar_volume
        return price_ok & volume_ok

    def median_dollar_volume(self, lookback: int) -> np.ndarray:
        """T x N trailing median of RAW dollar volume, ending on each session."""
        dollar = pd.DataFrame(self.raw_close * self.raw_volume)
        median = dollar.rolling(lookback, min_periods=max(2, int(0.8 * lookback))).median()
        return median.to_numpy()


def _frames(repo: BarRepository, symbol: str, start: dt.date,
            end: dt.date) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(raw, adjusted) frames for one symbol, sliced AFTER adjusting.

    One read of the parquet: `adjustment="total_return"` keeps the raw columns
    beside `adj_close`, and `apply_close_factor` then produces exactly what
    `read(adjust_ohlc=True)` would (a unit test pins the equivalence). Reading
    twice would double the cost of a nightly pass over tens of thousands of
    files for no difference in the numbers.
    """
    try:
        full = repo.read(symbol, adjustment="total_return")
    except Exception:  # a damaged file is one skipped name, not a failed night
        return None
    if full.empty:
        return None
    adjusted = apply_close_factor(full)
    mask = (full["date"] >= start) & (full["date"] <= end)
    if not mask.any():
        return None
    return full.loc[mask], adjusted.loc[mask]


def load_panel(
    repo: BarRepository,
    *,
    symbols: list[str],
    benchmark: str,
    start: dt.date,
    end: dt.date,
    min_price: float | None = None,
    high_low: bool = False,
) -> Panel:
    """Load `symbols` and the benchmark over [start, end] onto one calendar.

    Names that never print a raw close at or above `min_price` in the window
    are dropped up front: they can never be eligible, and on a survivorship-
    complete store most of the files are delisted shells.
    """
    bench = _frames(repo, benchmark, start, end)
    if bench is None:
        raise PanelError(f"benchmark {benchmark} has no bars between {start} and {end}")
    bench_raw, bench_adj = bench
    calendar = pd.DatetimeIndex(pd.to_datetime(bench_raw["date"])).sort_values()
    if calendar.size < 30:
        raise PanelError(f"benchmark {benchmark} has only {calendar.size} sessions")

    def on_calendar(frame: pd.DataFrame, column: str) -> np.ndarray:
        series = pd.Series(frame[column].to_numpy(dtype="float64"),
                           index=pd.to_datetime(frame["date"]))
        series = series[~series.index.duplicated(keep="last")]
        return series.reindex(calendar).to_numpy()

    columns: dict[str, list[np.ndarray]] = {
        "adj_open": [], "adj_close": [], "raw_close": [], "raw_volume": [],
        "adj_high": [], "adj_low": [],
    }
    kept: list[str] = []
    skipped = {"no_bars_in_window": 0, "below_price_floor_throughout": 0}
    for symbol in symbols:
        if symbol == benchmark:
            continue
        frames = _frames(repo, symbol, start, end)
        if frames is None:
            skipped["no_bars_in_window"] += 1
            continue
        raw, adjusted = frames
        raw_close = on_calendar(raw, "close")
        if min_price is not None and not np.any(np.nan_to_num(raw_close) >= min_price):
            skipped["below_price_floor_throughout"] += 1
            continue
        kept.append(symbol)
        columns["raw_close"].append(raw_close)
        columns["raw_volume"].append(on_calendar(raw, "volume"))
        columns["adj_open"].append(on_calendar(adjusted, "open"))
        columns["adj_close"].append(on_calendar(adjusted, "close"))
        if high_low:
            columns["adj_high"].append(on_calendar(adjusted, "high"))
            columns["adj_low"].append(on_calendar(adjusted, "low"))

    def stack(name: str) -> np.ndarray:
        if not kept:
            return np.empty((calendar.size, 0))
        return np.column_stack(columns[name])

    return Panel(
        dates=calendar,
        symbols=kept,
        adj_open=stack("adj_open"),
        adj_close=stack("adj_close"),
        raw_close=stack("raw_close"),
        raw_volume=stack("raw_volume"),
        bench_open=on_calendar(bench_adj, "open"),
        bench_close=on_calendar(bench_adj, "close"),
        benchmark=benchmark,
        skipped=skipped,
        adj_high=stack("adj_high") if high_low else None,
        adj_low=stack("adj_low") if high_low else None,
    )


def universe_symbols(repo: BarRepository, source: str,
                     listed: tuple[str, ...]) -> list[str]:
    if source == "symbols":
        return list(listed)
    return repo.symbols()


def data_path(data_root: Path, relative: str) -> Path:
    """Resolve a spec's relative data path, refusing anything outside the root."""
    root = data_root.resolve()
    path = (root / relative).resolve()
    if root not in path.parents and path != root:
        raise PanelError(f"{relative} resolves outside the data root")
    return path
