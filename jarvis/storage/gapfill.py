"""Bounded, idempotent EODHD gap-fill for the daily bar store, into STAGING.

The operational store (`data/historical/daily`) lost its refresh when Webull
was retired: the scheduler job still exits "successfully" while Webull refuses
every request, so names stop at their last good session and nothing reports it.

This module never writes the operational store. It reads each symbol's newest
stored bar, asks EODHD for the sessions since then plus a few sessions of
overlap, validates the answer the same way `jarvis.research.capture.closing_bars`
does, and writes only the NEW rows into a separate staging store. Promoting
staged rows into the operational store is a separate, operator-approved step.

Validation, per symbol (any failure rejects the symbol and stages nothing):

- every session from the first returned bar through `end` is present
  (contiguous trading days, ending exactly on the last completed session);
- the returned window reaches back to the store's last bar, so no gap is left;
- every open/high/low/close and EODHD `adjusted_close` is finite, positive and
  below the 999999.9999 overflow sentinel;
- `verify_adjustment` agrees with EODHD's own adjusted series;
- on overlapping sessions the raw close and split factor match the store, so a
  vendor or convention change (adjusted vs raw close) cannot be spliced in.

Close is raw; volume is un-adjusted to shares traded by `to_store_rows`.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from jarvis.core.clock import (
    is_trading_day,
    previous_trading_day,
    regular_session_window,
    to_et,
    trading_days_between,
)
from jarvis.providers.market.eodhd import (
    OVERFLOW_SENTINEL,
    eod_code,
    is_overflow,
    to_store_rows,
)
from jarvis.storage.bars import BarRepository, normalize_tiingo_rows, verify_adjustment

OVERLAP_SESSIONS = 5
CLOSE_TOLERANCE = 0.005
CALLS_PER_SYMBOL = 3  # eod, splits, div


def last_completed_session(now: dt.datetime) -> dt.date:
    """The most recent session whose regular close is at or before `now`."""
    day = to_et(now).date()
    while True:
        window = regular_session_window(day) if is_trading_day(day) else None
        if window is not None and window.end <= now:
            return day
        day = previous_trading_day(day)


def overlap_start(last_stored: dt.date, sessions: int = OVERLAP_SESSIONS) -> dt.date:
    day = last_stored
    for _ in range(sessions):
        day = previous_trading_day(day)
    return day


class BulkNotPublished(RuntimeError):
    """EODHD's bulk answer is not yet for the target session; retry later."""


@dataclass
class SymbolResult:
    symbol: str
    # APPENDED: one bar from the bulk day. STAGED: a validated per-symbol window.
    # Both are written to the write root (staging, or the store for the job).
    status: str  # APPENDED, STAGED, CURRENT, ALREADY_STAGED, REJECTED, SKIPPED
    reason: str = ""
    last_stored: str | None = None
    rows_added: int = 0
    calls: int = 0
    bulk_reason: str = ""


@dataclass
class GapFillReport:
    end: str
    results: list[SymbolResult] = field(default_factory=list)
    bulk_calls: int = 0

    @property
    def calls(self) -> int:
        return sum(r.calls for r in self.results)

    def count(self, status: str) -> int:
        return sum(1 for r in self.results if r.status == status)

    def summary(self) -> dict[str, Any]:
        reasons: dict[str, int] = {}
        for r in self.results:
            if r.status in ("REJECTED", "SKIPPED"):
                key = f"{r.status}: {r.reason}"
                reasons[key] = reasons.get(key, 0) + 1
        return {
            "end": self.end,
            "symbols": len(self.results),
            "appended_from_bulk": self.count("APPENDED"),
            "staged": self.count("STAGED"),
            "rows_added": sum(r.rows_added for r in self.results),
            "current": self.count("CURRENT"),
            "already_staged": self.count("ALREADY_STAGED"),
            "rejected": self.count("REJECTED"),
            "skipped": self.count("SKIPPED"),
            "eodhd_calls": self.calls,
            "eodhd_bulk_calls": self.bulk_calls,
            "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        }


def _finite_positive(value: Any) -> bool:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and 0 < x < OVERFLOW_SENTINEL


def validate_window(
    rows: Sequence[Mapping[str, Any]],
    raw_bars: Sequence[Mapping[str, Any]],
    existing: pd.DataFrame,
    last_stored: dt.date,
    end: dt.date,
) -> tuple[pd.DataFrame | None, str]:
    """Return (new rows to stage, "") or (None, reason)."""
    if any(is_overflow(b) for b in raw_bars):
        return None, "overflow sentinel in window"
    if not rows:
        return None, "no bars returned"
    frame = normalize_tiingo_rows(list(rows))
    if frame.empty or len(frame) != len(rows):
        return None, "unparseable or duplicate rows"
    dates = list(frame["date"])
    if dates[0] > last_stored:
        return None, "window does not reach the stored history (gap)"
    if dates != trading_days_between(dates[0], end):
        return None, "missing sessions (not contiguous through end)"
    for col in ("open", "high", "low", "close"):
        if not all(_finite_positive(x) for x in frame[col]):
            return None, f"non-finite or non-positive {col}"
    if not all(_finite_positive(r.get("adjClose")) for r in rows):
        return None, "non-finite or non-positive adjusted close"
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
               for v in frame["volume"]):
        return None, "invalid volume"
    ok, _detail = verify_adjustment(frame, list(rows))
    if not ok:
        return None, "adjustment cross-check failed"

    stored = existing.set_index("date")
    overlap = [d for d in dates if d <= last_stored]
    compared = 0
    for d in overlap:
        if d not in stored.index:
            continue
        compared += 1
        theirs = float(frame.loc[frame["date"] == d, "close"].iloc[0])
        ours = float(stored.at[d, "close"])
        if ours <= 0 or abs(theirs - ours) / ours > CLOSE_TOLERANCE:
            return None, "overlap close disagrees with store"
        sf_new = float(frame.loc[frame["date"] == d, "split_factor"].iloc[0])
        sf_old = float(stored.at[d, "split_factor"]) if "split_factor" in stored else 1.0
        if abs(sf_new - (sf_old if math.isfinite(sf_old) else 1.0)) > 1e-9:
            return None, "overlap split factor disagrees with store"
    if compared == 0:
        return None, "no overlapping session to verify continuity"
    new = frame[frame["date"] > last_stored].reset_index(drop=True)
    return new, ""


def bulk_code(symbol: str) -> str:
    """Store symbol -> the `code` EODHD's bulk endpoint uses (no exchange)."""
    return eod_code(symbol).rsplit(".", 1)[0]


def index_bulk(rows: Iterable[Mapping[str, Any]], day: dt.date) -> dict[str, Mapping[str, Any]]:
    """Bulk rows for exactly `day`, keyed by code. Other dates are dropped."""
    return {str(r["code"]): r for r in rows
            if r.get("code") and str(r.get("date") or "")[:10] == day.isoformat()}


def action_codes(*lists: Iterable[Mapping[str, Any]]) -> set[str]:
    """Codes with a split or dividend ex-date in the bulk answer."""
    return {str(r["code"]) for rows in lists for r in rows if r.get("code")}


def validate_bulk_row(
    row: Mapping[str, Any], last_close: float, day: dt.date
) -> tuple[pd.DataFrame | None, str]:
    """One bulk bar appended after the store's last bar, or (None, reason).

    Only for a symbol with no split or dividend on `day` (the caller routes
    those to the per-symbol path, which reads the corporate-action endpoints
    and runs `verify_adjustment`). `prev_close` must match the store's last
    close: that is the continuity check the per-symbol overlap gives.
    """
    if str(row.get("date") or "")[:10] != day.isoformat():
        return None, "bulk bar is not for the target session"
    o, h, lo, c = (row.get(k) for k in ("open", "high", "low", "close"))
    if not all(_finite_positive(x) for x in (o, h, lo, c)):
        return None, "bulk bar has a non-finite or non-positive price"
    o, h, lo, c = float(o), float(h), float(lo), float(c)
    if not (lo <= min(o, c) + 1e-9 and max(o, c) <= h + 1e-9):
        return None, "bulk bar high/low do not bracket open/close"
    if not _finite_positive(row.get("adjusted_close")) or \
            abs(float(row["adjusted_close"]) / c - 1) > CLOSE_TOLERANCE:
        return None, "bulk adjusted close disagrees with close"
    prev = row.get("prev_close")
    if not _finite_positive(prev):
        return None, "bulk bar has no prev_close"
    if not (last_close > 0 and abs(float(prev) / last_close - 1) <= CLOSE_TOLERANCE):
        return None, "bulk prev_close disagrees with store"
    try:
        volume = float(row.get("volume"))
    except (TypeError, ValueError):
        return None, "invalid volume"
    if not (math.isfinite(volume) and volume >= 0):
        return None, "invalid volume"
    frame = pd.DataFrame([{"date": day, "open": o, "high": h, "low": lo, "close": c,
                           "volume": volume, "div_cash": 0.0, "split_factor": 1.0}])
    return frame, ""


async def fetch_window(client: Any, symbol: str, start: dt.date, end: dt.date):
    """(store rows, raw bars, calls). Splits/dividends only when bars came back."""
    bars = await client.get_bars(symbol, start, end)
    if not bars:
        return [], [], 1
    splits = await client.get_splits(symbol)
    dividends = await client.get_dividends(symbol, start, end)
    return to_store_rows(bars, splits, dividends, since=start), bars, CALLS_PER_SYMBOL


async def gap_fill(
    client: Any,
    symbols: Iterable[str],
    store_root: Path,
    staging_root: Path,
    end: dt.date,
    *,
    max_calls: int,
    bulk: Mapping[str, Mapping[str, Any]] | None = None,
    actions: Iterable[str] = (),
) -> GapFillReport:
    """Write missing sessions for `symbols` under `staging_root`.

    Reads `store_root` (a `daily` folder). `staging_root` is a staging folder,
    or the store's own parent for the nightly refresh. With `bulk` (from
    `index_bulk`), a symbol exactly one session short and with no corporate
    action on `end` gets its bar from the bulk answer at no per-symbol cost;
    anything else takes the validated per-symbol window.
    """
    source = Path(store_root)
    staging = BarRepository(Path(staging_root))
    report = GapFillReport(end=str(end))
    acted = set(actions)
    one_short = previous_trading_day(end)
    for symbol in dict.fromkeys(s.strip().upper() for s in symbols):
        path = source / f"{symbol}.parquet"
        if not path.exists():
            report.results.append(SymbolResult(symbol, "SKIPPED", "no stored history"))
            continue
        existing = pd.read_parquet(path)
        if existing.empty:
            report.results.append(SymbolResult(symbol, "SKIPPED", "empty stored history"))
            continue
        last = max(existing["date"])
        if isinstance(last, dt.datetime):
            last = last.date()
        result = SymbolResult(symbol, "CURRENT", last_stored=str(last))
        if last >= end:
            report.results.append(result)
            continue
        staged = staging.path_for(symbol)
        if staged.resolve() != path.resolve() and staged.exists():
            have = max(pd.read_parquet(staged, columns=["date"])["date"])
            if (have.date() if isinstance(have, dt.datetime) else have) >= end:
                result.status = "ALREADY_STAGED"
                report.results.append(result)
                continue
        code = bulk_code(symbol)
        if bulk is not None and last == one_short and code in bulk and code not in acted:
            last_close = float(existing.loc[existing["date"] == last, "close"].iloc[-1])
            row, reason = validate_bulk_row(bulk[code], last_close, end)
            if row is not None:
                result.status, result.rows_added = "APPENDED", staging.write(symbol, row)
                report.results.append(result)
                continue
            result.bulk_reason = reason  # why the bulk bar fell back to per-symbol
        if report.calls + CALLS_PER_SYMBOL > max_calls:
            result.status, result.reason = "SKIPPED", "call budget reached"
            report.results.append(result)
            continue
        try:
            rows, raw, calls = await fetch_window(client, symbol, overlap_start(last), end)
        except Exception as exc:  # never surface provider messages or URLs
            result.status, result.reason, result.calls = "REJECTED", type(exc).__name__, 1
            report.results.append(result)
            continue
        result.calls = calls
        new, reason = validate_window(rows, raw, existing, last, end)
        if new is None:
            result.status, result.reason = "REJECTED", reason
        else:
            result.rows_added = staging.write(symbol, new)
            result.status = "STAGED"
        report.results.append(result)
    return report


async def refresh(
    client: Any,
    symbols: Iterable[str],
    store_root: Path,
    write_root: Path,
    now: dt.datetime,
    *,
    max_calls: int,
) -> GapFillReport:
    """The nightly refresh: one bulk day (+ that day's splits and dividends),
    then the per-symbol window for anything the bulk bar cannot safely extend.

    Raises `BulkNotPublished` before writing anything when EODHD's bulk answer
    is not yet for the last completed session, so a run that fires too early
    does not fall back to thousands of per-symbol calls.
    """
    end = last_completed_session(now)
    bulk = index_bulk(await client.get_bulk_day(end), end)
    if "SPY" not in bulk:
        raise BulkNotPublished(f"EODHD bulk has no SPY bar for {end}")
    prior_day = previous_trading_day(end)
    prior = index_bulk(await client.get_bulk_day(prior_day), prior_day)
    # The previous session's RAW close is the continuity check: it must match
    # the store's last close before a single bulk bar may extend it.
    bulk = {code: {**row, "prev_close": prior[code].get("close")}
            for code, row in bulk.items() if code in prior}
    splits, dividends = await client.get_bulk_actions(end)
    report = await gap_fill(client, symbols, store_root, write_root, end,
                            max_calls=max_calls, bulk=bulk,
                            actions=action_codes(splits, dividends))
    report.bulk_calls = 4
    return report


def write_manifest(report: GapFillReport, staging_root: Path, observed_at: str) -> Path:
    """Append one run summary and per-symbol outcomes. No URLs or keys."""
    out = Path(staging_root) / "gapfill_runs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"observed_at": observed_at, "source": "EODHD eod/splits/div",
                             **report.summary(),
                             "per_symbol": [asdict(r) for r in report.results]}) + "\n")
    return out
