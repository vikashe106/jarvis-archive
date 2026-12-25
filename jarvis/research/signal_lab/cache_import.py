"""Turn cached EODHD end-of-day JSON into bar-store rows, offline.

The Mac kept the raw EODHD responses from the insider studies
(`~/.eodhd_cache/<dir>/<SYMBOL>.json`: date, open, high, low, close,
adjusted_close, volume) but never loaded them into a `BarRepository`. The lab
reads only the store, so this converts one cached file into the store's raw
schema without a network call.

The cache has no split or dividend tables, so both are recovered from
`adjusted_close`. With f_t = close_t / adjusted_close_t, the store's
`total_return_adjust` divides every price before day t+1 by
combined_{t+1} = f_t / f_{t+1}. That ratio is:

- about 1 / (1 - dividend / previous close) on an ex-dividend day, a little
  above 1, which is stored as `div_cash`;
- the split ratio on a split day (2.0 for 2-for-1, 0.1 for 1-for-10), which is
  stored as `split_factor`.

Anything between 0.8 and 1.25 is read as a dividend and anything outside as a
split; no listed split ratio falls inside that band (the smallest common one is
5-for-4). A ratio in [0.99, 1) is rounding in a 4-decimal adjusted close on a
sub-dollar name and is ignored; one in (0.8, 0.99) fits nothing and the file is
refused. A cached `adjusted_close` at EODHD's 999999.9999 sentinel, which it
emits on some large reverse splits, makes the file unusable and is refused
rather than guessed at.

EODHD volume is split-adjusted; the store keeps raw shares traded, so volume
is divided by the product of the split factors after each day, the same
un-adjustment `providers/market/eodhd.py` applies on ingest.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from jarvis.storage.bars import SCHEMA_COLUMNS

__all__ = ["CacheImportError", "cache_rows_to_frame"]

_SENTINEL = 999_999.0
_DIVIDEND_BAND = (0.8, 1.25)


class CacheImportError(ValueError):
    """A cached file cannot be converted faithfully."""


def _num(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def cache_rows_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Cached EODHD rows -> a frame in the store's raw schema (SCHEMA_COLUMNS)."""
    if not rows:
        return pd.DataFrame(columns=SCHEMA_COLUMNS)
    frame = pd.DataFrame({
        "date": pd.to_datetime([r.get("date") for r in rows], errors="coerce"),
        "open": [_num(r.get("open")) for r in rows],
        "high": [_num(r.get("high")) for r in rows],
        "low": [_num(r.get("low")) for r in rows],
        "close": [_num(r.get("close")) for r in rows],
        "adj": [_num(r.get("adjusted_close")) for r in rows],
        "volume": [_num(r.get("volume")) for r in rows],
    })
    if (frame["adj"] >= _SENTINEL).any():
        raise CacheImportError("adjusted_close carries EODHD's 999999.9999 sentinel")
    frame = frame.dropna(subset=["date"])
    frame = frame[(frame["close"] > 0) & (frame["adj"] > 0)]
    frame = frame.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    frame = frame.reset_index(drop=True)
    if frame.empty:
        return pd.DataFrame(columns=SCHEMA_COLUMNS)

    f = (frame["close"] / frame["adj"]).to_numpy()
    combined = np.ones(len(frame))
    combined[1:] = f[:-1] / f[1:]
    # Float noise in a rounded adjusted_close is not a corporate action. Below 1
    # the band is wider: a 4-decimal adjusted close on a sub-dollar name moves
    # the ratio by up to ~1% either way, and nothing real lands in [0.99, 1).
    combined[np.abs(combined - 1.0) < 1e-4] = 1.0
    combined[(combined >= 0.99) & (combined < 1.0)] = 1.0

    is_dividend = (combined > 1.0) & (combined < _DIVIDEND_BAND[1])
    is_split = (combined != 1.0) & ~is_dividend & (
        (combined <= _DIVIDEND_BAND[0]) | (combined >= _DIVIDEND_BAND[1])
    )
    # A ratio in (0.8, 1.0) is neither a dividend nor a listed split ratio; it
    # is a data fault. Refuse rather than store a price history that is wrong.
    if np.any((combined < 0.99) & (combined > _DIVIDEND_BAND[0])):
        raise CacheImportError("an adjustment ratio between 0.8 and 0.99 fits no corporate action")

    split_factor = np.where(is_split, combined, 1.0)
    prev_close = frame["close"].shift(1).to_numpy()
    div_cash = np.where(is_dividend, prev_close * (1.0 - 1.0 / combined), 0.0)

    # Product of split factors strictly after each row, as `split_adjust` uses.
    future = pd.Series(split_factor[::-1]).shift(1).fillna(1.0).cumprod().to_numpy()[::-1]
    volume = frame["volume"].to_numpy() / future

    out = pd.DataFrame({
        "date": frame["date"].dt.date,
        "open": frame["open"],
        "high": frame["high"],
        "low": frame["low"],
        "close": frame["close"],
        "volume": volume,
        "div_cash": np.nan_to_num(div_cash, nan=0.0),
        "split_factor": split_factor,
    })
    return out[SCHEMA_COLUMNS]
