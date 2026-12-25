"""Is every input the screens and the paper runner read actually current?

Built because job success is not data freshness, demonstrably. `overnight_bars`
recorded success for weeks while it was refused by Webull and wrote nothing;
on 2026-12-13 SPY and 2,111 names ended one session short and 1,379 names
ended on 2026-09-17, and nothing anywhere said so. A ranking or a stop built
on that data is confident and wrong, which is worse than absent.

So this checks the DATA, not just the jobs: the newest bar in the price store,
the share of the universe whose bars are current, the age of the universe
snapshot and the APEX snapshot, the catalyst log's newest sighting, the macro
read, the earnings calendar -- and, separately, each job's last success.

`jarvis/apex/freshness.py` is the narrower check the APEX scan runs on its own
price inputs; this one covers every input the screens and the paper runner read.

It never raises. A monitor that fails when what it monitors is stale would be
disabled by the scheduler after five such runs, at exactly the moment it is
needed. It returns a report; the caller writes it to data/live/freshness.json
and alerts on what is newly stale.
"""

from __future__ import annotations

import datetime as dt
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from jarvis.core.clock import (
    ET,
    is_trading_day,
    monitor_cutoff,
    regular_close_time,
    trading_days_between,
)

__all__ = ["JOB_MAX_AGE", "Check", "check_all", "sessions_missing"]

#: Longest a job may go without a success before its outputs count as stale.
#: Daily after-close jobs get four calendar days, which spans a long weekend.
JOB_MAX_AGE: dict[str, dt.timedelta] = {
    "catalyst_watch": dt.timedelta(minutes=35),
    "apex_scan": dt.timedelta(hours=2),
    "overnight_bars": dt.timedelta(days=4),
    "apex_snapshot": dt.timedelta(days=4),
    "earnings_calendar": dt.timedelta(days=4),
    "research_followup": dt.timedelta(days=4),
    "fundamentals_refresh": dt.timedelta(days=9),
    "flow_daily": dt.timedelta(days=4),
    "price_refresh": dt.timedelta(days=4),
    "volatility_daily": dt.timedelta(days=4),
}
#: How many random universe names the breadth check reads each run.
BREADTH_SAMPLE = 150


@dataclass
class Check:
    name: str
    ok: bool
    as_of: str | None
    detail: str


def monitor_checks(jobs: dict, now: dt.datetime) -> list[Check]:
    """Allow three five-minute polling intervals, counting only regular hours."""
    from jarvis.scheduler.loop import ACCOUNT_MONITORS

    cutoff = monitor_cutoff(now)
    checks = []
    for name in ACCOUNT_MONITORS:
        row = jobs.get(name)
        row = row if isinstance(row, dict) else {}
        stamp = row.get("last_success")
        age = _age(stamp, now)
        if row.get("disabled_reason"):
            detail = "DISABLED"
        elif row.get("consecutive_failures"):
            detail = "last attempt failed"
        elif age is None or age < dt.timedelta(0):
            detail = "missing or invalid success time"
        elif now - age < cutoff:
            detail = "stale"
        elif row.get("monitor_clear") is False:
            detail = {"reconcile": "incomplete stop coverage",
                      "loss_limits": "loss limit breach or measurement unverified",
                      "position_monitor": "unresolved exit or escalation"}[name]
        elif row.get("monitor_clear") is not True:
            detail = "no verified check result"
        else:
            detail = "recent run"
        checks.append(Check(f"job {name}", detail == "recent run",
                            stamp if age is not None else None, detail))
    return checks


def last_complete_session(now: dt.datetime) -> dt.date:
    """The newest regular session whose close has passed."""
    local = now.astimezone(ET)
    day = local.date()
    if is_trading_day(day) and local.time() >= regular_close_time(day):
        return day
    day -= dt.timedelta(days=1)
    while not is_trading_day(day):
        day -= dt.timedelta(days=1)
    return day


def sessions_missing(last: dt.date, now: dt.datetime) -> int:
    """Completed sessions after `last` that have no bar."""
    return len(trading_days_between(last + dt.timedelta(days=1), last_complete_session(now)))


def _last_bar(store: Path, symbol: str) -> dt.date | None:
    from jarvis.storage.bars import BarRepository

    try:
        frame = BarRepository(store).read(symbol, adjustment="split")
    except Exception:
        return None
    if frame is None or frame.empty or "date" not in frame.columns:
        return None
    return dt.date.fromisoformat(str(frame["date"].iloc[-1])[:10])


def _age(stamp: str | None, now: dt.datetime) -> dt.timedelta | None:
    try:
        at = dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return now - at if at.tzinfo else None


def _newest_first_seen(log: Path) -> str | None:
    """The last line's first_seen, read from the end of a large append-only file."""
    try:
        with log.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            tail = fh.read().decode("utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    for line in reversed(tail):
        try:
            return json.loads(line).get("first_seen")
        except ValueError:
            continue
    return None


def check_all(data: Path, now: dt.datetime, *, universe: list[str] | None = None,
              jobs: dict | None = None, seed: int | None = None) -> list[Check]:
    out: list[Check] = []
    store = data / "historical"

    spy = _last_bar(store, "SPY")
    missing = sessions_missing(spy, now) if spy else None
    out.append(Check("prices: SPY in the main store", spy is not None and missing <= 1,
                     spy.isoformat() if spy else None,
                     f"{missing} completed session(s) missing" if spy else "no SPY bars"))

    if universe:
        rng = random.Random(seed if seed is not None else now.date().toordinal())
        sample = rng.sample(universe, min(BREADTH_SAMPLE, len(universe)))
        dates = [_last_bar(store, s) for s in sample]
        current = sum(1 for d in dates if d is not None and sessions_missing(d, now) <= 1)
        share = current / len(sample)
        out.append(Check("prices: universe breadth", share >= 0.95, None,
                         f"{current}/{len(sample)} sampled names within 1 session ({share:.0%})"))

    snapshots = sorted((data / "reference/liquid_universe").glob("*.parquet"))
    snap = snapshots[-1].stem if snapshots else None
    try:
        snap_age = (now.date() - dt.date.fromisoformat(snap)).days if snap else None
    except ValueError:
        snap_age = None
    out.append(Check("universe snapshot", snap_age is not None and snap_age <= 120, snap,
                     f"{snap_age} days old (quarterly; limit 120)" if snap_age is not None else "none"))

    apex = data / "panels/apex_snapshot.parquet"
    if apex.exists():
        mtime = dt.datetime.fromtimestamp(apex.stat().st_mtime, dt.UTC)
        age = now - mtime
        out.append(Check("APEX fundamentals snapshot", age <= dt.timedelta(days=4), mtime.isoformat(),
                         f"rebuilt {age.days}d {age.seconds // 3600}h ago"))
    else:
        out.append(Check("APEX fundamentals snapshot", False, None, "missing"))

    # Liveness of intake is the feed checkpoint below, not the newest event:
    # a quiet Sunday logs nothing new and is not stale. The newest sighting is
    # reported for context only.
    seen = _newest_first_seen(data / "live/catalysts.jsonl")
    age = _age(seen, now)
    out.append(Check("catalyst log (newest event, context only)", True, seen,
                     f"newest event first seen {int(age.total_seconds() // 60)} min ago" if age else "empty"))

    try:
        state = json.loads((data / "live/market_feeds_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    age = _age(state.get("checkpoint"), now)
    out.append(Check("market-wide feeds", age is not None and age <= dt.timedelta(minutes=35),
                     state.get("checkpoint"),
                     f"last good pass {int(age.total_seconds() // 60)} min ago" if age else "never ran"))

    try:
        macro = json.loads((data / "live/macro_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        macro = {}
    age = _age(macro.get("at"), now)
    out.append(Check("macro regime", age is not None and age <= dt.timedelta(hours=7), macro.get("at"),
                     f"{macro.get('label', 'UNKNOWN')}, read {age.days * 24 + age.seconds // 3600}h ago"
                     if age else "never read"))

    cal = data / "reference/earnings_calendar.json"
    if cal.exists():
        mtime = dt.datetime.fromtimestamp(cal.stat().st_mtime, dt.UTC)
        out.append(Check("earnings calendar", now - mtime <= dt.timedelta(days=4), mtime.isoformat(),
                         f"written {(now - mtime).days}d ago"))
    else:
        out.append(Check("earnings calendar", False, None, "missing"))

    out.extend(monitor_checks(jobs or {}, now))
    for name, limit in JOB_MAX_AGE.items():
        row = (jobs or {}).get(name)
        if row is None:
            out.append(Check(f"job {name}", False, None, "never recorded"))
            continue
        if row.get("disabled_reason"):
            out.append(Check(f"job {name}", False, row.get("last_success"),
                             "DISABLED"))
            continue
        age = _age(row.get("last_success"), now)
        out.append(Check(f"job {name}", age is not None and dt.timedelta(0) <= age <= limit, row.get("last_success"),
                         f"last success {age} ago (limit {limit})" if age is not None else "never succeeded"))
    return out


def summary(checks: list[Check]) -> str:
    stale = [c for c in checks if not c.ok]
    if not stale:
        return f"all {len(checks)} inputs current"
    return f"STALE {len(stale)}/{len(checks)}: " + "; ".join(f"{c.name} ({c.detail})" for c in stale)


def to_json(checks: list[Check], now: dt.datetime) -> str:
    return json.dumps({"checked_at": now.isoformat(), "ok": all(c.ok for c in checks),
                       "checks": [asdict(c) for c in checks]}, indent=2)
