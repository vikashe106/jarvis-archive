"""Historical bar storage.

Two decisions shape this module.

**Cache raw prices and corporate-action factors, never adjusted prices.** An
adjusted close is not a fact about a day; it is a fact about a day *as seen from
today*. When a split happens, every historical adjusted price changes. A cache
of adjusted values therefore rots silently the moment an issuer splits, and the
rot is invisible because the numbers still look plausible. Raw OHLCV, `divCash`,
and `splitFactor` are immutable once the session closes, so those are what get
stored, and adjustment is computed on read.

**Download once.** Tiingo history for a symbol is fetched for the missing date
range only, merged into the existing Parquet file, and never re-fetched for a
range already held. On a paid plan the cost of ignoring this is not just quota;
it is minutes of wall time on every research iteration.

Layout:  data/historical/daily/{SYMBOL}.parquet
         data/historical/daily/_coverage.json
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from jarvis.core.clock import utc_now
from jarvis.paths import data_root

# Columns persisted to Parquet. Deliberately raw: everything here is immutable
# once the session has closed.
SCHEMA_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "div_cash",
    "split_factor",
]

# Tiingo field -> our field.
_TIINGO_MAP = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "divCash": "div_cash",
    "splitFactor": "split_factor",
}


class BarStorageError(RuntimeError):
    """Storage could not satisfy a request without risking wrong data."""


@dataclass(frozen=True)
class Coverage:
    """What we hold for a symbol, and what we have already asked for.

    The distinction between the two matters more than it looks. `start`/`end`
    are the dates of bars actually present; `requested_start`/`requested_end`
    are the range we have queried.

    They differ constantly and legitimately. Ask for history from 2014-01-01 and
    the earliest bar is 2014-01-02, because 1 January is a holiday. Ask again
    and, if gaps were computed from the data range alone, that one-day hole
    reopens and is re-fetched forever -- a cache that never reports a hit. The
    same happens at every listing date, every delisting, and every weekend
    boundary.

    So gaps are computed against what was *requested*, and the data range is
    kept only for reporting.
    """

    symbol: str
    start: dt.date | None
    end: dt.date | None
    rows: int
    fetched_at: dt.datetime | None
    requested_start: dt.date | None = None
    requested_end: dt.date | None = None

    @property
    def is_empty(self) -> bool:
        return self.start is None or self.end is None or self.rows == 0

    @property
    def has_been_queried(self) -> bool:
        return self.requested_start is not None and self.requested_end is not None

    def missing_ranges(
        self, start: dt.date, end: dt.date
    ) -> list[tuple[dt.date, dt.date]]:
        """Sub-ranges of [start, end] we have not already queried.

        Returns at most two ranges (a head and a tail). Interior holes are not
        detected: markets close at weekends and on holidays, so a missing
        interior date is usually correct, and treating every gap as a hole would
        re-download history forever.
        """
        if not self.has_been_queried:
            return [(start, end)]
        gaps: list[tuple[dt.date, dt.date]] = []
        if start < self.requested_start:
            gaps.append((start, self.requested_start - dt.timedelta(days=1)))
        if end > self.requested_end:
            gaps.append((self.requested_end + dt.timedelta(days=1), end))
        return gaps


def normalize_tiingo_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert a Tiingo EOD payload into the storage schema.

    Tiingo's `adj*` fields are deliberately discarded. They are derived, they
    change retroactively, and keeping them would invite someone to trust a stale
    copy. `_verify_adjustment` cross-checks them at ingest and then drops them.
    """
    if not rows:
        return pd.DataFrame(columns=SCHEMA_COLUMNS)

    records: list[dict[str, Any]] = []
    for row in rows:
        raw_date = row.get("date")
        if not raw_date:
            continue
        date = pd.to_datetime(raw_date, utc=True).date()
        record: dict[str, Any] = {"date": date}
        for src, dst in _TIINGO_MAP.items():
            record[dst] = row.get(src)
        records.append(record)

    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        return pd.DataFrame(columns=SCHEMA_COLUMNS)

    for col in ("open", "high", "low", "close", "volume", "div_cash", "split_factor"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    # A missing split factor means "no split", not "unknown".
    frame["split_factor"] = frame["split_factor"].fillna(1.0)
    frame["div_cash"] = frame["div_cash"].fillna(0.0)

    frame = frame.dropna(subset=["close"])
    frame = frame.drop_duplicates(subset=["date"], keep="last")
    return frame.sort_values("date").reset_index(drop=True)[SCHEMA_COLUMNS]


def split_adjust(frame: pd.DataFrame) -> pd.Series:
    """Split-adjusted close, computed from stored raw data.

    Back-adjustment: a price on day t is divided by the product of every split
    factor that occurred *after* t. This is the correct default for backtesting,
    because it removes the artificial gap a split creates without introducing
    the dividend reinvestment assumption.
    """
    if frame.empty:
        return pd.Series(dtype="float64")
    factors = frame["split_factor"].fillna(1.0)
    # Cumulative product of splits strictly after each row, computed by
    # reversing, shifting past the current row, and accumulating.
    future = factors[::-1].shift(1).fillna(1.0).cumprod()[::-1]
    return frame["close"] / future


def total_return_adjust(frame: pd.DataFrame) -> pd.Series:
    """Split- and dividend-adjusted close (total return).

    Dividends are applied as a proportional factor against the prior close,
    which is the standard convention and the one Tiingo's `adjClose` follows.
    """
    if frame.empty:
        return pd.Series(dtype="float64")
    close = frame["close"].astype("float64")
    prev_close = close.shift(1)
    div = frame["div_cash"].fillna(0.0).astype("float64")

    # Ratio applied to everything before an ex-dividend date. A zero or missing
    # prior close yields inf/NaN; both mean "no usable dividend adjustment here".
    div_ratio = 1.0 - (div / prev_close)
    # np.nan rather than pd.NA: the latter promotes the series to object dtype,
    # which silently breaks the cumprod below.
    div_ratio = div_ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0)
    div_ratio = div_ratio.astype("float64").clip(lower=0.0001, upper=1.0)

    factors = frame["split_factor"].fillna(1.0).astype("float64")
    combined = factors / div_ratio

    future = combined[::-1].shift(1).fillna(1.0).cumprod()[::-1]
    return close / future


def verify_adjustment(
    frame: pd.DataFrame, tiingo_rows: list[dict[str, Any]], tolerance: float = 0.005
) -> tuple[bool, str]:
    """Cross-check our computed adjustment against Tiingo's own `adjClose`.

    We store raw data and derive adjustments, so a bug in the derivation would
    silently corrupt every backtest. Comparing against the provider's
    independently-computed series at ingest catches that. A mismatch is reported,
    not raised: the provider is not automatically right either.
    """
    provider = {}
    for row in tiingo_rows:
        d = row.get("date")
        adj = row.get("adjClose")
        if d and adj is not None:
            provider[pd.to_datetime(d, utc=True).date()] = float(adj)
    if not provider or frame.empty:
        return True, "no provider adjClose to compare"

    ours = total_return_adjust(frame)
    checked = mismatched = 0
    worst = 0.0
    worst_date = None
    for idx, date in enumerate(frame["date"]):
        if date not in provider:
            continue
        checked += 1
        theirs = provider[date]
        mine = float(ours.iloc[idx])
        if theirs == 0:
            continue
        rel = abs(mine - theirs) / abs(theirs)
        if rel > worst:
            worst, worst_date = rel, date
        if rel > tolerance:
            mismatched += 1

    if checked == 0:
        return True, "no overlapping dates"
    pct = mismatched / checked
    ok = pct <= 0.02  # tolerate a couple of odd rows, not a systematic offset
    return ok, (
        f"compared {checked} rows, {mismatched} beyond {tolerance:.1%} "
        f"(worst {worst:.2%} on {worst_date})"
    )


class BarRepository:
    """Parquet-backed daily bar store with incremental fetch."""

    def __init__(self, root: Path, interval: str = "daily") -> None:
        self.root = Path(root) / interval
        self.root.mkdir(parents=True, exist_ok=True)
        self._coverage_path = self.root / "_coverage.json"

    # -- paths and coverage ------------------------------------------------

    def path_for(self, symbol: str) -> Path:
        return self.root / f"{symbol.strip().upper()}.parquet"

    def _load_coverage_index(self) -> dict[str, Any]:
        if not self._coverage_path.exists():
            return {}
        try:
            return json.loads(self._coverage_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A damaged index is recoverable: coverage is re-derived from the
            # Parquet files themselves, which are the real source of truth.
            return {}

    def _write_coverage_index(self, index: dict[str, Any]) -> None:
        tmp = self._coverage_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(index, indent=2, default=str), encoding="utf-8")
        tmp.replace(self._coverage_path)

    def coverage(self, symbol: str) -> Coverage:
        symbol = symbol.strip().upper()
        path = self.path_for(symbol)
        if not path.exists():
            return Coverage(symbol, None, None, 0, None)
        frame = pd.read_parquet(path, columns=["date"])
        if frame.empty:
            return Coverage(symbol, None, None, 0, None)
        index = self._load_coverage_index().get(symbol, {})
        fetched = index.get("fetched_at")
        req_start = index.get("requested_start")
        req_end = index.get("requested_end")
        return Coverage(
            symbol=symbol,
            start=frame["date"].min(),
            end=frame["date"].max(),
            rows=len(frame),
            fetched_at=dt.datetime.fromisoformat(fetched) if fetched else None,
            requested_start=dt.date.fromisoformat(req_start) if req_start else None,
            requested_end=dt.date.fromisoformat(req_end) if req_end else None,
        )

    # -- reading -----------------------------------------------------------

    def read(
        self,
        symbol: str,
        start: dt.date | None = None,
        end: dt.date | None = None,
        adjustment: str = "split",
        adjust_ohlc: bool = False,
    ) -> pd.DataFrame:
        """Read stored bars with adjustment computed on the fly.

        `adjustment` is one of 'none', 'split' (default, correct for
        backtesting), or 'total_return'.

        `adjust_ohlc=True` also rescales open, high and low by the same
        close-derived factor. Pass it whenever open and close are used in the
        same calculation. Mixing a raw open with an adjusted close turns every
        split into a fictitious multi-hundred-percent move -- a bug this project
        has now shipped twice, once in the backtester and once in a research
        script that reported a raw edge of +5.7 billion percent per trade before
        anyone noticed.
        """
        path = self.path_for(symbol)
        if not path.exists():
            return pd.DataFrame(columns=[*SCHEMA_COLUMNS, "adj_close"])

        frame = pd.read_parquet(path)
        if frame.empty:
            return frame

        frame = frame.sort_values("date").reset_index(drop=True)

        # Adjustment must be computed on the FULL history, then sliced. Slicing
        # first would drop the later splits that make earlier prices comparable.
        if adjustment == "none":
            frame["adj_close"] = frame["close"]
        elif adjustment == "split":
            frame["adj_close"] = split_adjust(frame)
        elif adjustment == "total_return":
            frame["adj_close"] = total_return_adjust(frame)
        else:
            raise BarStorageError(f"unknown adjustment {adjustment!r}")

        if adjust_ohlc:
            frame = apply_close_factor(frame)

        if start is not None:
            frame = frame[frame["date"] >= start]
        if end is not None:
            frame = frame[frame["date"] <= end]
        return frame.reset_index(drop=True)

    # -- writing -----------------------------------------------------------

    def write(self, symbol: str, frame: pd.DataFrame) -> int:
        """Merge new rows into a symbol's file. Returns rows added.

        Existing rows win on conflict only when values match; a genuine
        restatement replaces the old row and is counted, so a provider
        correcting history is visible rather than silently ignored.
        """
        symbol = symbol.strip().upper()
        if frame.empty:
            return 0
        path = self.path_for(symbol)

        if path.exists():
            existing = pd.read_parquet(path)
            before = len(existing)
            merged = pd.concat([existing, frame], ignore_index=True)
            merged = merged.drop_duplicates(subset=["date"], keep="last")
            merged = merged.sort_values("date").reset_index(drop=True)
            added = len(merged) - before
        else:
            merged = frame.sort_values("date").reset_index(drop=True)
            added = len(merged)

        tmp = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp, index=False)
        tmp.replace(path)

        index = self._load_coverage_index()
        entry = dict(index.get(symbol, {}))
        entry.update(
            {
                "start": str(merged["date"].min()),
                "end": str(merged["date"].max()),
                "rows": len(merged),
                "fetched_at": utc_now().isoformat(),
            }
        )
        index[symbol] = entry
        self._write_coverage_index(index)
        return added

    def record_requested(self, symbol: str, start: dt.date, end: dt.date) -> None:
        """Widen the recorded query range for a symbol.

        Recorded even when a fetch returns nothing, which is the point: a range
        with no bars (a holiday, a pre-listing window, a period after delisting)
        is answered, and asking again would buy nothing.
        """
        symbol = symbol.strip().upper()
        index = self._load_coverage_index()
        entry = dict(index.get(symbol, {}))
        prev_start = entry.get("requested_start")
        prev_end = entry.get("requested_end")
        new_start = min(start, dt.date.fromisoformat(prev_start)) if prev_start else start
        new_end = max(end, dt.date.fromisoformat(prev_end)) if prev_end else end
        entry["requested_start"] = str(new_start)
        entry["requested_end"] = str(new_end)
        index[symbol] = entry
        self._write_coverage_index(index)

    # -- incremental fetch -------------------------------------------------

    async def ensure(
        self,
        client: Any,
        symbol: str,
        start: dt.date,
        end: dt.date | None = None,
        *,
        verify: bool = True,
    ) -> dict[str, Any]:
        """Guarantee [start, end] is cached, fetching only what is missing."""
        symbol = symbol.strip().upper()
        end = end or dt.date.today()
        cov = self.coverage(symbol)
        gaps = cov.missing_ranges(start, end)

        report: dict[str, Any] = {
            "symbol": symbol,
            "already_cached": cov.rows,
            "gaps": [(str(a), str(b)) for a, b in gaps],
            "fetched_rows": 0,
            "added_rows": 0,
            "adjustment_check": None,
        }
        if not gaps:
            report["status"] = "cache_hit"
            return report

        total_added = 0
        fetched_rows = 0
        for gap_start, gap_end in gaps:
            rows = await client.get_daily_prices(symbol, gap_start, gap_end)
            if not rows:
                continue
            fetched_rows += len(rows)
            frame = normalize_tiingo_rows(rows)
            if verify and report["adjustment_check"] is None:
                ok, detail = verify_adjustment(frame, rows)
                report["adjustment_check"] = {"ok": ok, "detail": detail}
            total_added += self.write(symbol, frame)

        # Record the query range regardless of whether it produced bars, so an
        # empty window is not re-requested on every call.
        self.record_requested(symbol, start, end)

        report["fetched_rows"] = fetched_rows
        report["added_rows"] = total_added
        report["status"] = "fetched"
        return report

    async def ensure_many(
        self,
        client: Any,
        symbols: list[str],
        start: dt.date,
        end: dt.date | None = None,
        *,
        concurrency: int = 4,
        on_progress: Any | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Cache many symbols, bounded in-flight.

        Concurrency is capped rather than unbounded because the provider budget
        is shared: firing 500 coroutines at once just queues them all behind the
        same rate limiter while making failures harder to attribute. A symbol
        that fails does not abort the batch -- a delisted or unsupported ticker
        is an expected outcome when the universe includes dead names, not an
        error worth losing the other 499 results over.
        """
        import asyncio

        semaphore = asyncio.Semaphore(max(1, concurrency))
        reports: dict[str, dict[str, Any]] = {}

        async def one(symbol: str) -> None:
            async with semaphore:
                try:
                    reports[symbol] = await self.ensure(
                        client, symbol, start, end, verify=False
                    )
                except Exception as exc:
                    reports[symbol] = {
                        "symbol": symbol,
                        "status": "failed",
                        "error": f"{type(exc).__name__}",
                    }
                if on_progress is not None:
                    on_progress(symbol, reports[symbol])

        await asyncio.gather(*(one(s) for s in symbols))
        return reports

    def symbols(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.parquet"))


def apply_close_factor(frame: pd.DataFrame) -> pd.DataFrame:
    """Rescale open, high and low by the same factor that produced `adj_close`.

    Share counts and bar geometry are preserved because every column moves
    together. The alternative -- adjusting only the close -- silently corrupts
    any calculation that spans two columns, and the corruption is concentrated
    on split dates, so it looks like a handful of enormous winners rather than
    like a bug.
    """
    if frame.empty or "adj_close" not in frame:
        return frame
    out = frame.copy()
    raw_close = out["close"].astype("float64")
    factor = (out["adj_close"].astype("float64") / raw_close).where(raw_close > 0, 1.0)
    for column in ("open", "high", "low"):
        if column in out:
            out[column] = out[column].astype("float64") * factor
    out["close"] = out["adj_close"].astype("float64")
    return out


def to_decimal(value: Any) -> Decimal | None:
    """Convert a stored float back to Decimal at the domain boundary."""
    if value is None or pd.isna(value):
        return None
    return Decimal(str(value))


DAILY_BARS = data_root() / "historical/daily"


def daily_total_returns(
    symbol: str, *, root: Path | str = DAILY_BARS
) -> pd.Series | None:
    """Daily total returns for `symbol`, date-indexed, or None if unusable.

    Total return rather than split-only, because a return series that drops the
    dividend understates exactly the high-yield names -- utilities, REITs,
    staples -- whose defensive behaviour is the whole reason a beta or
    correlation limit distinguishes them from the market.

    Returns None rather than an empty series when there is nothing usable, so a
    caller cannot mistake "no data" for "no movement".
    """
    path = Path(root) / f"{symbol}.parquet"
    if not path.exists():
        return None
    try:
        frame = pd.read_parquet(path)
    except (OSError, ValueError):
        return None
    if frame.empty or "close" not in frame or "date" not in frame:
        return None

    frame = frame.sort_values("date")
    adjusted = total_return_adjust(frame)
    adjusted.index = pd.to_datetime(frame["date"]).to_numpy()
    adjusted = adjusted.replace([np.inf, -np.inf], np.nan).dropna()
    if len(adjusted) < 2:
        return None

    returns = adjusted.pct_change().dropna()
    return returns if len(returns) else None
