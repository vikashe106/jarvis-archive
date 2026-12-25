"""The Markets tab's freshness helpers: earnings window, pipeline status, scan time."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import web_features as wf

TODAY = dt.date(2026, 12, 14)


def _row(sym, date, timing="pm", actual=None, verified=True, est="1.50"):
    return {"symbol": sym, "eps": {"estimate": est, "actual": actual},
            "report": {"date": date, "timing": timing, "verified": verified}}


def _write_calendar(root: Path, rows: list[dict]) -> None:
    ref = root / "reference"
    ref.mkdir(parents=True)
    (ref / "earnings_calendar.json").write_text(
        json.dumps({"data": {"results": rows}}), encoding="utf-8")


def test_earnings_window_splits_holdings_and_watch_and_drops_old_or_reported(tmp_path):
    _write_calendar(tmp_path, [
        _row("ORCL", "2026-12-14"),                          # today: included
        _row("MU", "2026-12-17", timing="am"),
        _row("FDX", "2026-12-28"),                           # day 14: included
        _row("NKE", "2026-12-29"),                           # day 15: outside
        _row("OLD", "2026-12-10"),                           # before today: outside
        _row("DONE", "2026-12-15", actual="2.00"),           # already reported: dropped
        _row("TENT", "2026-12-16", verified=False, est=None),
    ])
    out = wf.upcoming_earnings(tmp_path, TODAY, 14, held={"MU", "OLD", "DONE"},
                               watch=["ORCL", "FDX", "NKE", "TENT"])
    assert [r["symbol"] for r in out["held"]] == ["MU"]
    assert out["held"][0]["timing"] == "am" and out["held"][0]["eps_est"] == 1.5
    assert [r["symbol"] for r in out["watch"]] == ["ORCL", "TENT", "FDX"]  # by date
    tent = next(r for r in out["watch"] if r["symbol"] == "TENT")
    assert tent["verified"] is False and tent["eps_est"] is None
    assert out["count"] == 4          # ORCL, MU, FDX, TENT report in the window
    assert out["universe"] == 6       # DONE was dropped by the parser
    assert out["as_of"]               # the calendar file's own age, never invented


def test_missing_calendar_reports_zero_universe_so_the_view_can_fall_back(tmp_path):
    out = wf.upcoming_earnings(tmp_path, TODAY, 14, held={"MU"}, watch=["ORCL"])
    assert out["universe"] == 0 and out["held"] == [] and out["watch"] == []
    assert out["as_of"] is None


def test_pipeline_status_lists_only_failing_checks(tmp_path):
    live = tmp_path / "live"
    live.mkdir()
    (live / "freshness.json").write_text(json.dumps({
        "checked_at": "2026-12-14T04:54:20+00:00", "ok": False,
        "checks": [{"name": "prices", "ok": True, "detail": "fine"},
                   {"name": "job flow_daily", "ok": False, "detail": "never succeeded"}]}),
        encoding="utf-8")
    out = wf.pipeline_status(tmp_path)
    assert out["total"] == 2 and out["checked_at"] == "2026-12-14T04:54:20+00:00"
    assert out["failing"] == [{"name": "job flow_daily", "detail": "never succeeded"}]


def test_pipeline_status_missing_file_is_an_error_not_a_clean_bill(tmp_path):
    assert "error" in wf.pipeline_status(tmp_path)


def test_job_last_success_reads_the_scheduler_state(tmp_path):
    live = tmp_path / "live"
    live.mkdir()
    (live / "scheduler_state.json").write_text(json.dumps({"jobs": {
        "apex_scan": {"last_success": "2026-12-14T04:33:34+00:00"},
        "never": {"last_success": None}}}), encoding="utf-8")
    assert wf._job_last_success(tmp_path, "apex_scan") == "2026-12-14T04:33:34+00:00"
    assert wf._job_last_success(tmp_path, "never") is None
    assert wf._job_last_success(tmp_path, "absent") is None
    assert wf._job_last_success(tmp_path / "nowhere", "apex_scan") is None


def test_health_uses_only_cached_accounts(tmp_path, monkeypatch):
    calls = []

    class Book:
        sleeves = {}

        def cached_real_state(self):
            calls.append("cache")
            return {"accounts": []}

        def real_state(self):
            calls.append("refresh")
            raise AssertionError("health must not request an account refresh")

    monkeypatch.setattr(wf, "MAIN", tmp_path)
    wf.exceptions(Book())
    assert calls == ["cache"]
