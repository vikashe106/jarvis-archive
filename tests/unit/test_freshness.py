"""Data freshness monitor (jarvis/research/freshness.py)."""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from jarvis.core.clock import ET
from jarvis.research import freshness as fr


def et(y, m, d, h, mi=0) -> dt.datetime:
    return dt.datetime(y, m, d, h, mi, tzinfo=ET).astimezone(dt.UTC)


def test_last_complete_session_waits_for_the_close() -> None:
    assert fr.last_complete_session(et(2026, 12, 14, 15, 59)) == dt.date(2026, 12, 11)  # Mon before close
    assert fr.last_complete_session(et(2026, 12, 14, 16, 1)) == dt.date(2026, 12, 14)
    assert fr.last_complete_session(et(2026, 12, 13, 12)) == dt.date(2026, 12, 11)      # Sunday
    assert fr.last_complete_session(et(2026, 12, 24, 13, 5)) == dt.date(2026, 12, 24)   # early close


def test_sessions_missing() -> None:
    sunday = et(2026, 12, 13, 12)
    assert fr.sessions_missing(dt.date(2026, 12, 11), sunday) == 0
    assert fr.sessions_missing(dt.date(2026, 12, 10), sunday) == 1
    assert fr.sessions_missing(dt.date(2026, 9, 17), sunday) > 50


def test_empty_data_is_reported_stale_and_never_raises(tmp_path) -> None:
    checks = fr.check_all(tmp_path, et(2026, 12, 13, 12), universe=["AAA"], jobs={})
    stale = {c.name for c in checks if not c.ok}
    assert "prices: SPY in the main store" in stale
    assert "universe snapshot" in stale and "market-wide feeds" in stale
    assert "job catalyst_watch" in stale
    assert fr.summary(checks).startswith("STALE")
    assert json.loads(fr.to_json(checks, et(2026, 12, 13, 12)))["ok"] is False


def test_job_success_does_not_hide_disabled_or_old_jobs(tmp_path) -> None:
    now = et(2026, 12, 14, 12)
    jobs = {
        "catalyst_watch": {"last_success": (now - dt.timedelta(minutes=10)).isoformat()},
        "apex_scan": {"last_success": (now - dt.timedelta(hours=5)).isoformat()},
        "overnight_bars": {"last_success": now.isoformat(), "disabled_reason": "5 consecutive failures"},
    }
    by_name = {c.name: c for c in fr.check_all(tmp_path, now, jobs=jobs)}
    assert by_name["job catalyst_watch"].ok
    assert not by_name["job apex_scan"].ok
    assert not by_name["job overnight_bars"].ok and "DISABLED" in by_name["job overnight_bars"].detail


def test_universe_snapshot_age(tmp_path) -> None:
    folder = tmp_path / "reference/liquid_universe"
    folder.mkdir(parents=True)
    pd.DataFrame({"symbol": ["A"]}).to_parquet(folder / "2026-09-30.parquet")
    by_name = {c.name: c for c in fr.check_all(tmp_path, et(2026, 12, 13, 12))}
    assert by_name["universe snapshot"].ok and by_name["universe snapshot"].as_of == "2026-09-30"
    by_name = {c.name: c for c in fr.check_all(tmp_path, et(2027, 3, 1, 12))}
    assert not by_name["universe snapshot"].ok


def test_a_quiet_catalyst_log_is_not_stale(tmp_path) -> None:
    (tmp_path / "live").mkdir()
    (tmp_path / "live/catalysts.jsonl").write_text(
        json.dumps({"first_seen": "2026-12-11T20:00:00+00:00"}) + "\n", encoding="utf-8")
    by_name = {c.name: c for c in fr.check_all(tmp_path, et(2026, 12, 13, 12))}
    assert by_name["catalyst log (newest event, context only)"].ok
