"""Loading what the scorecard needs, from what is actually on disk.

`scan.py` holds the ranking logic and touches no filesystem, so it can be tested
without fixtures. This is the other half: the I/O, kept separate so that a
change in how the panel is stored cannot quietly alter what the scan decides.

**Nothing is cached, and that is measured rather than assumed.** Reading a price
parquet costs about 8ms, so the full liquid universe is 29 seconds and the
fundamentally-covered subset is under 10. Against a thirty-minute cadence that
is free, and a cache would add a staleness bug in exchange for nothing. If the
universe grows an order of magnitude this is the first thing to revisit.

**Prices are read through `BarRepository`, never straight off the parquet, and
the reason is a bug this module shipped with.** The stored `close` column is
UNADJUSTED. `adj_close`, which `BarRepository.read` adds, is the split-adjusted
series. Reading the raw column looked fine on most names and was catastrophic on
any name that had split: BKNG carries a 25:1 split, so its raw closes run from
$5,815 down to $170 with a 25x cliff in the middle. That cliff put a -96%
single-day return into the volatility estimate (319% annualised) and straddled
the 200-day average with pre- and post-split prices (92% "below" it). Both
dimensions then fed conviction, silently, for every split name in the universe.

The rule this leaves: anything reading bars goes through the repository, which
is where the adjustment logic is tested. `pd.read_parquet` on a bar file is
always a bug waiting for a split.

**Volatility and the 200-day come from the price file; everything else comes
from the panel.** They are joined on symbol and the join is deliberately an
inner one on the fundamental side: a name with prices but no filings is not
scoreable, and carrying it through to be rejected later by the coverage floor
wastes 8ms per name to reach the same answer.

**The panel is read at its latest date per symbol, not at today.** Filings
arrive when they arrive. Asking for a row dated today would return nothing for
most names, and forward-filling silently would date a number to a day on which
it was not yet public -- which is the look-ahead this project's rules single out.

**Two sources, and the snapshot wins when it exists.**
`data/panels/apex_snapshot.parquet` is one row per symbol computed at a single
as-of date by `scripts/build_apex_snapshot.py`; the research panel is ~128
monthly rebalances built for walk-forward testing. The scan reads the latest row
and discards the other 127, so the research panel is an expensive way to answer
its question -- O(dates x companies), hours to build, and slower with every CIK
added, which means the thing that widens the scan also slows its rebuild.

The snapshot is preferred when present and the research panel is the fallback,
so the scan keeps working on a fresh clone with no snapshot built yet. Which one
was used is returned rather than inferred, because the two can disagree on
breadth by a factor of ten and a digest that did not say which it read would be
unreadable evidence.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.apex.freshness import SESSIONS_FRESH
from jarvis.core.clock import previous_trading_day, utc_now
from jarvis.paths import data_root
from jarvis.research.freshness import last_complete_session
from jarvis.storage.bars import BarRepository

__all__ = [
    "REPO",
    "describe_source",
    "input_fingerprint",
    "load_betas",
    "load_panel",
    "preferred_source",
    "price_metrics",
    "scan_inputs",
]

REPO = Path(__file__).resolve().parents[2]
PANEL = data_root() / "panels/fundamental_panel.parquet"
BETAS = data_root() / "reference/betas.json"

# Below this, the "beta" is the Blume shrinkage prior rather than a measurement.
#
# The map shrinks two-thirds of the way toward 1.0, so a name whose regression
# explains nothing comes back near 1.0 looking like an ordinary-risk stock
# rather than like an unknown. Median R-squared across the scanned universe is
# 0.069 and the tenth percentile is 0.004; at those levels the number carries
# the prior and not the data.
#
# 0.05 is this project's own precedent -- PROJECT_STATE flags betas below it as
# "shrunk priors, not measurements" when reporting the value screen. It admits
# 58% of the universe. Even the admitted ones are weak, which is why beta is one
# of two inputs to a dimension carrying 8% of the weight rather than a dimension
# of its own.
MIN_BETA_R2 = 0.05
SNAPSHOT = data_root() / "panels/apex_snapshot.parquet"
PRICES = data_root() / "historical/daily"
TRADING_DAYS = 252


def preferred_source(explicit: Path | None = None) -> tuple[Path, str]:
    """Which fundamentals file to read, and a label naming it.

    The snapshot is preferred when it exists. An explicit path always wins, so a
    caller comparing the two is never silently redirected.
    """
    if explicit is not None:
        return explicit, "explicit"
    if SNAPSHOT.exists():
        return SNAPSHOT, "snapshot"
    return PANEL, "research panel"


@lru_cache(maxsize=1)
def load_betas(path: str | None = None) -> dict[str, float]:
    """Symbol to beta, keeping only estimates the regression actually supports.

    A missing entry is an absent dimension input, never a default of 1.0.
    Substituting 1.0 would say "ordinary market risk" about a name nothing is
    known about, which is a claim rather than an absence.
    """
    target = Path(path) if path else BETAS
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    entries = payload.get("betas", {}) if isinstance(payload, dict) else {}
    usable: dict[str, float] = {}
    for symbol, record in entries.items():
        if not isinstance(record, dict):
            continue
        r_squared = record.get("r2")
        beta = record.get("beta")
        if not isinstance(r_squared, int | float) or not isinstance(beta, int | float):
            continue
        if r_squared >= MIN_BETA_R2:
            usable[str(symbol).upper()] = float(beta)
    return usable


def load_panel(path: Path | None = None) -> pd.DataFrame:
    """The most recent fundamental row per symbol.

    Sorted by date and taken last rather than by max-date lookup, because the
    research panel carries one row per symbol per rebalance date and the last is
    the only one whose inputs were all public. The snapshot already holds one
    row per symbol, and the same grouping is a no-op on it rather than a special
    case worth branching for.
    """
    target, _ = preferred_source(path)
    frame = pd.read_parquet(target)
    # GroupBy.last skips nulls column by column, mixing different vintages.
    return (frame.sort_values("date", kind="stable").drop_duplicates("symbol", keep="last")
            .sort_values("symbol").reset_index(drop=True))


def recent_sessions(end: dt.date) -> set[dt.date]:
    """Dates accepted by the existing APEX freshness threshold."""
    sessions = {end}
    for _ in range(SESSIONS_FRESH):
        end = previous_trading_day(end)
        sessions.add(end)
    return sessions


def price_metrics(
    symbol: str, *, prices_dir: Path | None = None, sessions: set[dt.date] | None = None,
) -> dict[str, float]:
    """Annualised volatility, the 200-day average, and the last close.

    Uses the SPLIT-ADJUSTED series. Reading the raw `close` column instead put a
    25x cliff into BKNG and produced a 319% volatility; see the module
    docstring. Anything here that looks like a price must be adjusted.

    Returns an empty dict when the file is missing or too short to support a
    200-day average. An empty dict is the honest answer: the scorecard treats a
    missing key as an absent dimension, and a 200-day average computed from 60
    observations is a different statistic wearing the same name.
    """
    root = prices_dir.parent if prices_dir is not None else PRICES.parent
    try:
        frame = BarRepository(root).read(symbol, adjustment="split")
    except (OSError, ValueError, KeyError, FileNotFoundError):
        return {}
    if frame is None or frame.empty:
        return {}

    column = "adj_close" if "adj_close" in frame.columns else "close"
    closes = frame[column].astype("float64").dropna()
    if len(closes) < 200:
        return {}
    if sessions is not None:
        if closes.index[-1] != frame.index[-1]:
            return {}
        last = pd.Timestamp(frame["date"].iloc[-1]).date()
        if last not in sessions or not np.isfinite(closes.iloc[-1]) or closes.iloc[-1] <= 0:
            return {}

    returns = np.log(closes / closes.shift(1)).dropna()
    if len(returns) < 60:
        return {}

    return {
        "price": float(closes.iloc[-1]),
        "sma_200": float(closes.tail(200).mean()),
        "volatility": float(returns.tail(TRADING_DAYS).std() * np.sqrt(TRADING_DAYS)),
    }


def scan_inputs(
    *,
    panel_path: Path | None = None,
    prices_dir: Path | None = None,
    limit: int | None = None,
) -> tuple[list[tuple[str, dict[str, float | None]]], int]:
    """Assemble (symbol, row) pairs for the scorecard, and the universe size.

    The second element is what the scan reports as coverage. It is the number of
    names CONSIDERED, not the number scored, so the digest can say "985 of 3618"
    rather than quietly implying the whole universe was searched.
    """
    sessions = recent_sessions(last_complete_session(utc_now()))
    panel = load_panel(panel_path)
    betas = load_betas()
    if limit is not None:
        panel = panel.head(limit)

    rows: list[tuple[str, dict[str, float | None]]] = []
    for record in panel.to_dict("records"):
        symbol = str(record["symbol"])
        metrics = price_metrics(symbol, prices_dir=prices_dir, sessions=sessions)
        if not metrics:
            continue
        beta = betas.get(symbol.upper())
        if beta is not None:
            metrics["beta"] = beta
        rows.append((symbol, {**record, **metrics}))
    return rows, len(panel)


def input_fingerprint(explicit: Path | None = None, *, benchmark: str = "SPY") -> str:
    """A cheap hash of everything the ranking is computed from.

    A full scan costs 27 seconds, 27 of which is reading 2,263 parquet files.
    At a thirty-minute cadence that is 22 minutes of disk work a day, and across
    a weekend it is 44 minutes spent re-deriving a ranking that cannot have
    changed: daily bars only advance after a trading close, and the snapshot is
    rebuilt after one. On a machine that has already lost three builds to memory
    pressure, that load is worth not creating.

    The fingerprint is (sha256 of the snapshot bytes, benchmark last bar date).
    Reading one benchmark file costs about 12ms against 27 seconds for the
    universe, and the bar refresh moves the whole liquid universe together, so
    SPY failing to advance means no new session has landed.

    **The snapshot is hashed by CONTENT, not by (mtime, size).** The first
    version used the stat, and a test rewriting the file inside the same second
    with a different value produced an identical fingerprint -- truncated mtime
    and an unchanged parquet size. A fifteen-minute rebuild would never collide
    that way in practice, which is exactly why it would have gone unnoticed
    until something faster wrote the file. The snapshot is 300KB and hashing it
    is sub-millisecond, so there is no reason to approximate.

    **The honest limitation**: a backfill that adds history for some name
    WITHOUT advancing the benchmark would not move this fingerprint, and a
    caller short-circuiting on it would miss that name until the next real
    session. Backfills are rare and the next close picks them up, but it is a
    correctness cost traded for load, not a free win, and a caller that cannot
    accept it should not use this.
    """
    target, _ = preferred_source(explicit)
    try:
        parts = [hashlib.sha256(target.read_bytes()).hexdigest()]
    except OSError:
        parts = ["no-snapshot"]

    try:
        frame = BarRepository(PRICES.parent).read(benchmark, adjustment="split")
        parts.append(
            str(frame["date"].iloc[-1])
            if frame is not None and not frame.empty
            else "no-bars"
        )
    except (OSError, ValueError, KeyError):
        parts.append("no-bars")

    # Eligibility changes after a close even if the entire price feed freezes.
    parts.extend((last_complete_session(utc_now()).isoformat(), str(SESSIONS_FRESH)))
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def describe_source(explicit: Path | None = None) -> str:
    """One line naming the fundamentals file in use and how many names it holds."""
    target, label = preferred_source(explicit)
    if not target.exists():
        return f"{label}: {target} is missing"
    try:
        names = pd.read_parquet(target, columns=["symbol"])["symbol"].nunique()
    except (OSError, ValueError, KeyError):
        return f"{label}: {target.name} unreadable"
    return f"{label} ({target.name}), {names:,} symbols"


def as_of_date() -> str:
    return dt.datetime.now(dt.UTC).date().isoformat()
