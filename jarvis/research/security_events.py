"""Registered terminal events: dated, sourced ends of a security's history.

A bar file can outlive the instrument it describes: the vendor keeps a ticker
alive with zero-volume placeholders, or reissues it to a new security after a
gap (BNKU, called by BMO on 2024-07-25 and reissued on 2025-02-20). This
registry records the ones resolved from dated evidence. Anything not here is
handled by the backtest's explicit policy, never silently.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REGISTRY = Path(__file__).with_name("security_events.json")


@dataclass(frozen=True)
class TerminalEvent:
    symbol: str
    kind: str
    last_trade: dt.date
    settlement: dt.date
    value_per_share: float | None  # None: last traded close is the proxy
    source: str


def _parse(row: dict) -> TerminalEvent:
    value = row.get("value_per_share")
    event = TerminalEvent(
        symbol=str(row["symbol"]).upper(),
        kind=str(row["kind"]),
        last_trade=dt.date.fromisoformat(row["last_trade"]),
        settlement=dt.date.fromisoformat(row["settlement"]),
        value_per_share=None if value is None else float(value),
        source=str(row["source"]),
    )
    if event.settlement <= event.last_trade:
        raise ValueError(f"{event.symbol}: settlement must follow the last trade")
    if event.value_per_share is not None and not event.value_per_share >= 0:
        raise ValueError(f"{event.symbol}: negative terminal value")
    if not event.source.startswith("http"):
        raise ValueError(f"{event.symbol}: a terminal event needs an openable source")
    return event


def load(path: Path = REGISTRY) -> dict[str, TerminalEvent]:
    rows = json.loads(path.read_text(encoding="utf-8"))["events"]
    events = [_parse(r) for r in rows]
    symbols = [e.symbol for e in events]
    if len(set(symbols)) != len(symbols):
        raise ValueError("One terminal event per symbol")
    return {e.symbol: e for e in events}


@lru_cache(maxsize=1)
def registered() -> dict[str, TerminalEvent]:
    return load()
