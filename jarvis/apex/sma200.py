"""The one supported timing rule, tracked forward (plan P2 #11; H-a63045821c).

Frozen exactly as registered and reproduced on 2026-09-26 (10.45%/yr, max
drawdown -24.54%, 1993-2026): SPY's close vs its 200-day average, sampled on
the LAST trading day of each month and held all month; outside, 3-month
T-bills. Forward it is implemented one bar later than the backtest assumed --
decided on the month-end close, traded the next session -- which in history
cost ~0.44%/yr and left the drawdown claim intact (-26.48%).

`record()` appends one row per trading day to data/research/sma200/signals.jsonl
(append-only; the prospective record). It is ADVISORY: nothing here places an
order, and no window, threshold or cadence may be changed without a new
registration.
"""

from __future__ import annotations

import datetime as dt
import json

from jarvis.paths import data_root

WINDOW = 200  # frozen


def _path():
    return data_root() / "research" / "sma200" / "signals.jsonl"


def compute() -> dict | None:
    import pandas as pd

    from jarvis.core.clock import is_trading_day
    from jarvis.storage.bars import BarRepository

    f = BarRepository(data_root() / "historical").read("SPY", adjustment="total_return")
    if len(f) < WINDOW + 1:
        return None
    s = pd.Series(f["adj_close"].to_numpy(), index=pd.to_datetime(f["date"]))
    sma = s.rolling(WINDOW).mean()
    day = s.index[-1].date()
    nxt = day + dt.timedelta(days=1)
    while not is_trading_day(nxt):
        nxt += dt.timedelta(days=1)
    month_end = nxt.month != day.month
    # The position held NOW is the one decided at the last month-end close.
    ends = [d for d, d2 in zip(s.index[:-1], s.index[1:], strict=True) if d2.month != d.month]
    last_end = ends[-1] if ends else None
    held = bool(s[last_end] > sma[last_end]) if last_end is not None and pd.notna(sma[last_end]) else None
    return {"date": day.isoformat(), "spy_tr": round(float(s.iloc[-1]), 4), "sma200": round(float(sma.iloc[-1]), 4),
            "above": bool(s.iloc[-1] > sma.iloc[-1]), "gap_pct": round(float(s.iloc[-1] / sma.iloc[-1] - 1), 4),
            "is_month_end": month_end,
            "decision": ("IN" if s.iloc[-1] > sma.iloc[-1] else "OUT") if month_end else None,
            "held_now": None if held is None else ("IN" if held else "OUT"),
            "last_decision_date": None if last_end is None else last_end.date().isoformat()}


def record() -> dict | None:
    """Append today's row once (idempotent per date)."""
    row = compute()
    if row is None:
        return None
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if lines and json.loads(lines[-1]).get("date") == row["date"]:
            return row
    row["recorded_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def latest() -> dict | None:
    path = _path()
    if not path.exists():
        return compute()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    return json.loads(lines[-1]) if lines else compute()
