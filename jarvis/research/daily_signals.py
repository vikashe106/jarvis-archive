"""Local daily signal measurement. No order or provider calls."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time
from pathlib import Path

from jarvis.core.clock import previous_trading_day, regular_session_window, to_et
from jarvis.research.opportunities import instant, replay
from jarvis.research.opportunity_outcomes import MODEL, track
from jarvis.storage.bars import BarRepository


def target(now):
    local = to_et(now)
    day = local.date()
    if regular_session_window(day) and local.hour >= 20:
        return day
    return previous_trading_day(day)


def study_id(root):
    config = json.loads((root / "paper/catalyst/experiment.json").read_bytes())
    return config["hypothesis"] + "/" + config["start"]


def latest(path, study):
    if not path.is_file():
        return None
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    try:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='outcome_reports'").fetchone():
            return None
        row = db.execute("""SELECT report FROM outcome_reports WHERE study=? AND model=?
            AND json_extract(report,'$.source')='Reconciled paper replay'
            ORDER BY as_of DESC LIMIT 1""", (study, MODEL)).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        db.close()


class DailySignals:
    def __init__(self, root: Path):
        self.root = root
        self.path = root / "research/opportunities.sqlite3"
        self.error = None
        self.running = False

    def view(self, now):
        day = target(now)
        result = {"due": str(day), "running": self.running, "error": self.error}
        try:
            study = study_id(self.root)
            report = latest(self.path, study)
            if report is None:
                return dict(result, status="waiting")
            stamp = instant(report["as_of"])
            if stamp > now or report["study"] != study:
                raise ValueError("Inconsistent report")
            missing = any(v.get("missing_spy") or v.get("missing_stock")
                          for horizons in report["horizons"].values() for v in horizons.values())
            status = "stale" if target(stamp) < day else "incomplete" if missing else "current"
            return dict(result, status=status, report=report)
        except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, AttributeError):
            return dict(result, status="unavailable")

    def tick(self, now):
        local = to_et(now)
        session = regular_session_window(local.date())
        # Never freeze a closing mark while the day's files are being built.
        if session and now >= session.end and local.hour < 20:
            return
        if self.view(now)["status"] == "current":
            self.error = None
            return
        self.running = True
        try:
            study = study_id(self.root)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=5)
            try:
                replay(self.root, db, now)
                if study_id(self.root) != study:
                    raise ValueError("Study changed during replay")
                track(db, study, BarRepository(self.root / "historical"), now, source="Reconciled paper replay")
            finally:
                db.close()
            self.error = None
        finally:
            self.running = False

    def run(self):
        retry_at = 0
        last_target = None
        while True:
            try:
                now = dt.datetime.now(dt.UTC)
                day = target(now)
                if day != last_target or time.monotonic() >= retry_at:
                    last_target = day
                    retry_at = time.monotonic() + 1800
                    self.tick(now)
            except Exception as exc:
                self.error = type(exc).__name__
                print(f"Daily signal report failed ({self.error})", flush=True)
            time.sleep(60)

