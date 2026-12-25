"""Integrity checks for stored daily bars against the exchange calendar.

Positional code (`shift(-h)`, rolling windows) silently assumes a symbol's rows
are consecutive sessions. A gap breaks that assumption without raising: a
"20-session" label can span seven months, and a ticker reused by a different
security after a gap is spliced onto the old one. BNKU is the measured case:
Bank of Montreal called the ETN (settlement 2024-07-25, delisted before that
open) and the ticker was reissued on 2025-02-20. The local file holds both.

Every function here is pure and works from dates and prices only, so the same
checks run in tests, in the audit script, and in the backtest guard.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "Gap",
    "affected_label_rows",
    "clean_bars",
    "flat_zero_volume_runs",
    "session_gaps",
    "suspected_identity_change",
    "unexplained_jumps",
    "volume_in_adjusted_shares",
]


@dataclass(frozen=True)
class Gap:
    """Sessions missing between two consecutive stored bars."""

    position: int          # index of the last bar before the gap
    after: dt.date         # last stored bar before the gap
    resume: dt.date        # first stored bar after the gap
    missing_sessions: int  # exchange sessions strictly between the two


def _as_dates(values: Sequence) -> list[dt.date]:
    return [v.date() if isinstance(v, (pd.Timestamp, dt.datetime)) else v for v in values]


def session_gaps(dates: Sequence, sessions: Sequence) -> list[Gap]:
    """Gaps between consecutive stored bars, counted in exchange sessions.

    `sessions` is the reference calendar (the SPY file, in practice). Bars on
    dates that are not sessions are ignored here; they are a different fault.
    """
    own = _as_dates(dates)
    calendar = np.array(sorted(set(_as_dates(sessions))), dtype="datetime64[D]")
    if len(own) < 2 or calendar.size == 0:
        return []
    stamps = np.array(own, dtype="datetime64[D]")
    # Sessions strictly between consecutive bars a < b.
    between = (np.searchsorted(calendar, stamps[1:], side="left")
               - np.searchsorted(calendar, stamps[:-1], side="right"))
    out = []
    for i in np.flatnonzero(between > 0):
        out.append(Gap(int(i), own[i], own[i + 1], int(between[i])))
    return out


def flat_zero_volume_runs(frame: pd.DataFrame, min_length: int = 3) -> list[tuple[dt.date, dt.date, int]]:
    """Runs of placeholder bars: zero volume and an unchanged, flat price.

    Vendors forward-fill a dead listing this way (EODHD's BNKU_old after its
    call). Such rows are not trades and must never be used as a mark or exit.
    """
    if frame.empty:
        return []
    flat = (
        (frame["volume"].fillna(0) <= 0)
        & (frame["open"] == frame["close"])
        & (frame["high"] == frame["low"])
        & (frame["close"] == frame["close"].shift(1))
    ).to_numpy()
    dates = _as_dates(frame["date"].tolist())
    runs, start = [], None
    for i, value in enumerate([*flat, False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start >= min_length:
                runs.append((dates[start], dates[i - 1], i - start))
            start = None
    return runs


def unexplained_jumps(frame: pd.DataFrame, threshold: float = 0.5) -> list[tuple[dt.date, float]]:
    """Close-to-close moves beyond `threshold` (log scale, either way) after
    removing recorded splits. A missing split looks exactly like this."""
    if len(frame) < 2:
        return []
    close = frame["close"].astype(float).to_numpy()
    split = frame["split_factor"].fillna(1.0).astype(float).to_numpy() if "split_factor" in frame else np.ones(len(frame))
    split = np.where(split > 0, split, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = close[1:] * split[1:] / close[:-1]
        move = np.log(ratio)
    limit = math.log1p(threshold)
    dates = _as_dates(frame["date"].tolist())
    return [(dates[i + 1], float(ratio[i] - 1)) for i in np.flatnonzero(np.isfinite(move) & (np.abs(move) > limit))]


def suspected_identity_change(frame: pd.DataFrame, gap: Gap, *, min_sessions: int = 20,
                              price_break: float = 0.25, volume_break: float = 10.0) -> bool:
    """A long gap followed by a different price level or a different volume
    regime is treated as a possible new security under the old ticker.

    This is a screen, not a verdict: it names files to resolve from dated
    evidence (issuer notices, the vendor's delisted listing).
    """
    if gap.missing_sessions < min_sessions:
        return False
    before = frame.iloc[max(0, gap.position - 19): gap.position + 1]
    after = frame.iloc[gap.position + 1: gap.position + 21]
    if before.empty or after.empty:
        return False
    last, first = float(before["close"].iloc[-1]), float(after["open"].iloc[0])
    level = last > 0 and first > 0 and abs(math.log(first / last)) > math.log1p(price_break)
    v0, v1 = float(before["volume"].median()), float(after["volume"].median())
    regime = v0 > 0 and v1 > 0 and max(v0 / v1, v1 / v0) > volume_break
    return bool(level or regime)


def affected_label_rows(dates: Sequence, gaps: Sequence[Gap], horizon: int) -> list[dt.date]:
    """Signal dates whose positional next-open entry or h-session exit crosses a gap.

    Row t enters at position t+1 and exits at t+1+h. It is corrupt when a gap
    lies between positions t and t+1+h, i.e. t in [g-h, g] for a gap after
    position g. (t == g means the entry itself is on the far side of the gap.)
    """
    own = _as_dates(dates)
    rows: set[int] = set()
    for gap in gaps:
        rows.update(range(max(0, gap.position - horizon), gap.position + 1))
    return [own[i] for i in sorted(rows) if i < len(own)]


def clean_bars(frame: pd.DataFrame, last_trade: dt.date | None = None,
               min_placeholder_run: int = 3) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove rows that are not trades of this security, before features or labels.

    * Rows after a registered terminal event's last trade belong to a different
      instrument (ticker reuse) or are vendor fills.
    * Runs of `min_placeholder_run`+ zero-volume flat bars repeating the prior
      close are vendor forward-fills. A trailing run is what makes a delisted
      name look listed to the data end; an interior one becomes a visible gap.

    Returns the cleaned frame and counts of what was removed. Never alters a
    price; only drops rows.
    """
    if frame.empty:
        return frame, {"after_terminal": 0, "placeholders": 0}
    data = frame.sort_values("date").reset_index(drop=True)
    dates = pd.Series(_as_dates(data["date"].tolist()))
    drop = np.zeros(len(data), dtype=bool)
    after = 0
    if last_trade is not None:
        late = (dates > last_trade).to_numpy()
        after = int(late.sum())
        drop |= late
    placeholders = 0
    if {"volume", "open", "high", "low", "close"} <= set(data.columns):
        for start, end, _ in flat_zero_volume_runs(data[~drop].reset_index(drop=True), min_placeholder_run):
            run = ((dates >= start) & (dates <= end)).to_numpy() & ~drop
            placeholders += int(run.sum())
            drop |= run
    return data[~drop].reset_index(drop=True), {"after_terminal": after, "placeholders": placeholders}


def volume_in_adjusted_shares(frame: pd.DataFrame) -> pd.DataFrame:
    """Express stored (raw, shares-actually-traded) volume in split-adjusted shares.

    The store keeps raw close and raw volume. Back-adjusting the price without
    the volume makes `adjusted close x volume` overstate pre-split turnover by
    the cumulative reverse-split factor -- BINI's 2016 dollar volume came out at
    about 10^17. Dividing volume by the same factor keeps the product equal to
    the dollars that actually traded. Needs `close` (raw) and `adj_close`.
    """
    out = frame.copy()
    close = out["close"].astype("float64")
    adj = out["adj_close"].astype("float64")
    factor = (close / adj).where((close > 0) & (adj > 0), 1.0)
    out["volume"] = out["volume"].astype("float64") * factor
    return out
