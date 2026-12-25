"""Heartbeats: each scheduled job records when it last ran, whether it
finished, and on which commit. The web app lists any job that has gone quiet.

A PC that is off or asleep cannot report its own silence. The heartbeats show
it the next time anything reads them (the app, or a check after wake), and an
unreachable app is itself the signal. There is no off-device monitor.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

from jarvis.paths import PACKAGE_ROOT, data_root

#: job -> (expected interval in minutes, only during US market hours?)
EXPECTED = {
    "paper_trade": (15, True),
    "paper_trade_ai": (15, True),
    # Market-hours task (weekdays 09:30-16:30 ET), not round the clock.
    "paper_snapshot": (5, True),
    "real_recorder": (5, False),
    "paper_review": (7 * 24 * 60, False),
}

#: Jobs of the Webull paper book, RETIRED by the operator on 2026-12-10 (their
#: scheduled tasks are disabled). Still listed, never judged overdue: a job that
#: is off on purpose is not a failure. Remove a name here if it is revived.
RETIRED = frozenset({"paper_trade", "paper_trade_ai", "paper_snapshot", "paper_review"})


def _dir() -> Path:
    return data_root() / "paper" / "heartbeats"


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PACKAGE_ROOT,
                              capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def beat(job: str, ok: bool = True, note: str = "") -> None:
    d = _dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{job}.json").write_text(json.dumps({
        "job": job, "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "ok": ok,
        "commit": _commit(), "code": str(PACKAGE_ROOT), "note": note[:300],
    }), encoding="utf-8")


def status(now: dt.datetime | None = None, market_open: bool = True,
           retired: frozenset[str] = RETIRED) -> list[dict]:
    """Every expected job with its age and whether it is overdue (3x its
    interval; market-hours jobs are only judged while the market is open;
    retired jobs are never judged)."""
    now = now or dt.datetime.now(dt.UTC)
    out = []
    for job, (minutes, market_only) in EXPECTED.items():
        path = _dir() / f"{job}.json"
        rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        at = dt.datetime.fromisoformat(rec["at"]) if rec.get("at") else None
        age = (now - at).total_seconds() / 60 if at else None
        judged = (market_open or not market_only) and job not in retired
        if judged and market_only:
            # Grace after the open: the first run of the day is due one
            # interval after 09:30, and the last beat is from the prior session.
            import zoneinfo

            et = now.astimezone(zoneinfo.ZoneInfo("America/New_York"))
            since_open = (et - et.replace(hour=9, minute=30, second=0, microsecond=0)).total_seconds() / 60
            if since_open < 3 * minutes:
                judged = False
        # Frequent jobs: overdue at 3x the interval, and never-ran counts. Daily
        # or rarer jobs: a day of slack, and not flagged before their first run.
        limit = 3 * minutes if minutes < 24 * 60 else minutes + 24 * 60
        overdue = judged and ((age is None and minutes < 24 * 60) or (age is not None and age > limit))
        out.append({"job": job, "last": rec.get("at"), "age_min": None if age is None else round(age, 1),
                    "ok": rec.get("ok"), "commit": rec.get("commit"), "code": rec.get("code"),
                    "note": rec.get("note", ""), "overdue": bool(overdue),
                    "failing": rec.get("ok") is False and job not in retired,
                    "retired": job in retired})
    return out
