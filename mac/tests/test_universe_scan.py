import json

import pytest

import scanner_config as cfg
import universe as uni
import universe_screen as screen


# --------------------------------------------------------------------------- #
# Build-time hard filters (injected price_provider -> network-free)
# --------------------------------------------------------------------------- #
def _fake_records(monkeypatch, records):
    monkeypatch.setattr(uni, "load_sp1500_records", lambda: (records, {"sp500": len(records)}))


def test_build_universe_filters_price_and_adv(monkeypatch, tmp_path):
    recs = [{"ticker": "AAA", "name": "A", "sector": "Tech"},
            {"ticker": "BBB", "name": "B", "sector": "Tech"},   # below price
            {"ticker": "CCC", "name": "C", "sector": "Tech"},   # below ADV
            {"ticker": "DDD", "name": "D", "sector": "Tech"}]    # no data
    _fake_records(monkeypatch, recs)
    prices = {
        "AAA": {"price": 50.0, "adv": 50_000_000.0},   # keep
        "BBB": {"price": 3.0,  "adv": 50_000_000.0},   # price < $5
        "CCC": {"price": 50.0, "adv": 1_000_000.0},    # adv < $10M
        # DDD missing entirely -> removed_no_price_data
    }
    monkeypatch.setattr(cfg, "UNIVERSE_FILE", tmp_path / "universe.json")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    log = uni.build_universe(price_provider=lambda tks: prices)
    assert log["kept"] == 1
    assert log["removed_below_min_price"] == 1
    assert log["removed_below_min_adv"] == 1
    assert log["removed_no_price_data"] == 1
    blob = json.loads((tmp_path / "universe.json").read_text())
    assert [n["ticker"] for n in blob["names"]] == ["AAA"]
    assert blob["names"][0]["market_cap"] is None   # deferred to scan step


# --------------------------------------------------------------------------- #
# Cache-age labeling (never silently trust an old constituent list)
# --------------------------------------------------------------------------- #
def test_load_universe_flags_stale(monkeypatch, tmp_path):
    old = {"date": "2020-01-01", "count": 1, "names": [{"ticker": "AAA"}]}
    p = tmp_path / "universe.json"
    p.write_text(json.dumps(old))
    monkeypatch.setattr(cfg, "UNIVERSE_FILE", p)
    u = uni.load_universe(warn=True)
    assert u["_age_days"] > cfg.UNIVERSE_MAX_AGE_DAYS
    assert "_stale_warning" in u and "STALE" in u["_stale_warning"]


def test_load_universe_fresh_no_warning(monkeypatch, tmp_path):
    from datetime import date
    fresh = {"date": date.today().isoformat(), "count": 1, "names": [{"ticker": "AAA"}]}
    p = tmp_path / "universe.json"
    p.write_text(json.dumps(fresh))
    monkeypatch.setattr(cfg, "UNIVERSE_FILE", p)
    u = uni.load_universe(warn=True)
    assert "_stale_warning" not in u


def test_load_universe_absent_returns_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "UNIVERSE_FILE", tmp_path / "nope.json")
    assert uni.load_universe() == {}


# --------------------------------------------------------------------------- #
# Unrankable handling (no fabrication rule)
# --------------------------------------------------------------------------- #
def test_prescreen_unrankable_has_reason_not_score():
    recs = [{"ticker": "NODATA", "sector": "X"}]   # no valuation, no revisions
    rows = screen.prescreen(recs)
    assert len(rows) == 1
    r = rows[0]
    assert r.rankable is False
    assert r.prescreen_score is None
    assert "valuation" in r.reason and "revision" in r.reason


def test_prescreen_monotonic_cheap_revising_beats_expensive():
    recs = [
        {"ticker": "CHEAP", "peg": 0.8, "eps_up_30d": 10, "eps_down_30d": 0,
         "fcf": 1e9, "total_cash": 2e9, "total_debt": 0, "roe": 0.3},
        {"ticker": "RICH", "peg": 4.0, "eps_up_30d": 0, "eps_down_30d": 9,
         "fcf": -1e9, "total_cash": 0, "total_debt": 5e9, "roe": -0.1},
    ]
    rows = {r.ticker: r for r in screen.prescreen(recs)}
    assert rows["CHEAP"].prescreen_score > rows["RICH"].prescreen_score
    assert rows["CHEAP"].rankable and rows["RICH"].rankable


def test_prescreen_missing_quality_is_neutral_not_disqualifying():
    # valuation + revisions present, quality inputs absent -> still rankable
    recs = [{"ticker": "OK", "peg": 1.0, "eps_up_30d": 3, "eps_down_30d": 1}]
    rows = screen.prescreen(recs)
    assert rows[0].rankable and rows[0].prescreen_score is not None


# --------------------------------------------------------------------------- #
# scan_universe MCP tool NEVER triggers a live full scan
# --------------------------------------------------------------------------- #
def test_scan_universe_tool_reads_cache_only_never_live(monkeypatch, tmp_path):
    import jarvis_mcp_server as srv
    # point the cache at a non-existent file
    monkeypatch.setattr(cfg, "SCAN_CACHE_FILE", tmp_path / "nope.json")
    # if the tool tried to scan live it would import/call run_scan -> make that explode
    import run_universe_scan as rus
    monkeypatch.setattr(rus, "run_scan", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("scan_universe must NOT run a live scan")))
    out = srv.scan_universe()
    assert "No universe scan cache" in out
    assert "run_universe_scan.py" in out


def test_scan_universe_reads_and_filters_cache(monkeypatch, tmp_path):
    import jarvis_mcp_server as srv
    from datetime import datetime
    cache = {"scanned_at": datetime.now().isoformat(timespec="seconds"),
             "rankable": 2, "unrankable": 0,
             "rows": [
                 {"ticker": "HI", "rankable": True, "prescreen_score": 90.0,
                  "eps_up": 5, "eps_down": 0, "fwd_pe": 20, "growth": 0.3,
                  "setup_score": 70, "setup_type": "breakout", "rs_vs_spy": 0.4, "sector": "Tech"},
                 {"ticker": "LO", "rankable": True, "prescreen_score": 40.0,
                  "eps_up": 1, "eps_down": 2, "fwd_pe": 40, "growth": 0.1,
                  "setup_score": 50, "setup_type": "watch", "rs_vs_spy": -0.1, "sector": "Health"},
             ]}
    p = tmp_path / "scan.json"
    p.write_text(json.dumps(cache))
    monkeypatch.setattr(cfg, "SCAN_CACHE_FILE", p)
    out = srv.scan_universe(min_score=50)
    assert "HI" in out and "LO" not in out          # min_score filter applied
    out2 = srv.scan_universe(sector="health")
    assert "LO" in out2 and "HI" not in out2         # sector filter applied
