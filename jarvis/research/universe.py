"""The research universe every screen draws from.

The catalyst screen, the closing-price refresh and the estimates job used to
read `context.watchlist`: holdings, the latest pipeline book and
data/live/watchlist.json. On 2026-12-13 that was nine stocks, so every screen
built on it saw nine stocks, and a timing experiment fed by it could only ever
trade those nine.

This is the replacement: the watchlist first (so per-run budgets reach the
names the operator holds before anything else), then every name that passed
the newest liquid-universe snapshot, most liquid first. The snapshot is the
same one `build_liquid_universe.py` writes and the paper runner trades from,
so what is screened is what is tradable.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from jarvis.research import context

__all__ = ["latest_snapshot", "liquid_names", "research_universe"]


def latest_snapshot(data: Path) -> Path | None:
    folder = data / "reference/liquid_universe"
    files = sorted(folder.glob("*.parquet")) if folder.exists() else []
    return files[-1] if files else None


def snapshot_date(path: Path | None) -> dt.date | None:
    if path is None:
        return None
    try:
        return dt.date.fromisoformat(path.stem)
    except ValueError:
        return None


def liquid_names(data: Path) -> list[str]:
    """Names that passed the newest liquid-universe snapshot, by dollar volume."""
    path = latest_snapshot(data)
    if path is None:
        return []
    import pandas as pd

    frame = pd.read_parquet(path, columns=["symbol", "passed", "dollar_volume"])
    frame = frame[frame["passed"].astype(bool)]
    frame = frame.sort_values("dollar_volume", ascending=False, na_position="last")
    return [str(s).upper() for s in frame["symbol"]]


def research_universe(data: Path, *, limit: int | None = None) -> list[str]:
    """Watchlist first, then the liquid universe; de-duplicated, ordered.

    `limit` bounds a job that pays per name (it never drops a watchlist name).
    """
    watch = context.watchlist(data)
    rest = [s for s in liquid_names(data) if s not in set(watch)]
    if limit is not None:
        rest = rest[: max(0, limit - len(watch))]
    return [*watch, *rest]
