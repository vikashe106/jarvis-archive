"""
Tests for swing layer 3: wait conditions, outcome --update, calibration,
quota, open-risk sources, alerts. Synthetic data only — no network.
"""

from __future__ import annotations

import sys
from datetime import datetime, date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import swing_config as scfg
import swing_scanner as sc
import trade_proposal as tp
import swing_outcomes as so
import swing_calibration as cal
import swing_catalysts as scat
import open_risk as orisk
import swing_alerts as sa
from tests.test_swing import make_ohlcv, bullish_bias, bearish_bias


# --------------------------------------------------------------------------- #
# Wait conditions / no-trade taxonomy
# --------------------------------------------------------------------------- #

def test_late_chase_has_wait_conditions():
    df = make_ohlcv(drift=0.004, spike=0.25)
    bench = make_ohlcv(drift=0.001)["Close"]
    c = sc.score_candidate("X", df, bench, None, bullish_bias(),
                           scfg.SWING_PROFILES["balanced_swing"])
    p = tp.build_proposal(c, 10000)
    assert p.verdict_detail in ("BAD_ENTRY", "LATE_CHASE", "WATCH_PULLBACK")
    assert len(p.wait_conditions) >= 1

def test_weak_rr_states_wait_condition():
    df = make_ohlcv(drift=0.0035, vol=0.008, seed=7)
    bench = make_ohlcv(drift=0.0005, seed=99)["Close"]
    strict = scfg.SwingProfile(**{**scfg.SWING_PROFILES["balanced_swing"].__dict__,
                                  "min_risk_reward": 5.0})
    c = sc.score_candidate("X", df, bench, None, bullish_bias(), strict)
    p = tp.build_proposal(c, 10000, profile=strict)
    assert any("R:R" in w for w in p.wait_conditions) or p.verdict_detail == "WEAK_RR"

def test_no_setup_has_wait_condition():
    df = make_ohlcv(drift=-0.005)
    bench = make_ohlcv(drift=0.002)["Close"]
    c = sc.score_candidate("X", df, bench, None, bearish_bias(),
                           scfg.SWING_PROFILES["balanced_swing"])
    p = tp.build_proposal(c, 10000)
    assert p.wait_conditions  # always tell the user what would make it valid


# --------------------------------------------------------------------------- #
# Outcome --update persistence + waiting
# --------------------------------------------------------------------------- #

def _journal_row(ticker, score, ts="2026-01-02T10:00:00", taken=""):
    return {"timestamp": ts, "ticker": ticker, "direction": "long",
            "verdict": "PROPOSE", "setup_type": "breakout", "entry_low": 100,
            "entry_high": 101, "stop": 95, "target1": 110, "target2": 115,
            "swing_score": score, "market_bias": "bullish", "sector_bias": "",
            "risk_reward": 2.0, "max_dollar_risk": 50, "data_fresh": True,
            "catalyst_flags": "", "taken": taken, "outcome": ""}

def test_update_persists_outcomes(tmp_path):
    import swing_journal as sj
    p = tmp_path / "j.csv"
    pd.DataFrame([_journal_row("WIN", 88, taken="yes")]).to_csv(p, index=False)
    idx = pd.bdate_range("2026-01-02", periods=40)
    up = pd.Series(np.linspace(100, 145, 40), index=idx)   # clears T1=110 fast
    ev = so.update_journal(path=p, prices={"WIN": up, "SPY": up, "QQQ": up},
                           as_of=datetime(2026, 3, 1))
    reloaded = pd.read_csv(p)
    assert "r1w" in reloaded.columns          # persisted
    assert "timestamp" in reloaded.columns     # original detail preserved
    assert reloaded.iloc[0]["hit_t1"] in (True, "True", np.True_)

def test_outcome_waits_until_data_exists():
    j = pd.DataFrame([_journal_row("X", 80, ts=datetime.today().isoformat())])
    old = pd.Series([100, 101], index=pd.bdate_range("2025-01-01", periods=2))
    ev = so.evaluate(j, as_of=datetime.today(),
                     prices={"X": old, "SPY": old, "QQQ": old})
    assert ev.iloc[0]["outcome_status"] in ("pending", "no_price")


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #

def _synth_trades(n, useful_component="momentum", seed=0):
    rng = np.random.default_rng(seed)
    trades = []
    for _ in range(n):
        cval = rng.random()
        ret = (cval - 0.5) * 0.1 + rng.normal(0, 0.02)   # ret tracks the component
        comps = {"market_regime": rng.random(), "sector": 0.5, "momentum": 0.5,
                 "rel_strength": 0.5, "volume": 0.5, "entry_quality": 0.5,
                 "catalyst": 0.5, "risk_reward": 0.5, "rs_raw": 0.0, "ext": 0.0,
                 "atr_pct": 0.02}
        comps[useful_component] = cval
        trades.append({"ret": ret, "score": 70 + cval * 20, "comps": comps})
    return trades

def test_calibration_insufficient_sample(monkeypatch):
    monkeypatch.setattr(cal, "_gather_trades", lambda syms: _synth_trades(20))
    r = cal.calibrate(["A", "B", "C"])
    assert r["status"] == "insufficient_evidence"

def test_calibration_detects_useful_component():
    trades = _synth_trades(400, useful_component="momentum")
    u = cal.component_usefulness(trades)
    assert u["momentum"]["verdict"] == "useful"

def test_calibration_does_not_autowrite_weights(monkeypatch, tmp_path):
    wf = tmp_path / "weights.json"
    monkeypatch.setattr(cal, "WEIGHTS_FILE", wf)
    monkeypatch.setattr(cal, "_gather_trades", lambda syms: _synth_trades(400))
    r = cal.calibrate(["A", "B", "C"])
    assert r["status"] == "ok"
    assert not wf.exists()              # calibrate NEVER writes weights itself

def test_calibration_apply_is_versioned(monkeypatch, tmp_path):
    wf = tmp_path / "weights.json"
    monkeypatch.setattr(cal, "WEIGHTS_FILE", wf)
    monkeypatch.setattr(cal, "_gather_trades", lambda syms: _synth_trades(400))
    r = cal.calibrate(["A", "B", "C"])
    cal.apply_suggestion(r)
    import json
    assert json.loads(wf.read_text())["version"] == 1
    cal.apply_suggestion(r)
    assert json.loads(wf.read_text())["version"] == 2

def test_suggested_weights_sum_to_100():
    trades = _synth_trades(400)
    u = cal.component_usefulness(trades)
    w = cal.suggest_weights(u)
    assert abs(sum(w.values()) - 100) < 0.5


# --------------------------------------------------------------------------- #
# Backtest no-look-ahead
# --------------------------------------------------------------------------- #

def test_hist_score_no_lookahead():
    import swing_backtest as bt
    import swing_config as scfg
    idx = pd.bdate_range("2024-01-01", periods=300)
    rng = np.random.default_rng(1)
    c = pd.Series(100 * np.cumprod(1 + rng.normal(0.001, 0.01, 300)), index=idx)
    h = c * 1.01; l = c * 0.99
    v = pd.Series(rng.integers(1e6, 5e6, 300), index=idx, dtype=float)
    spy = (c * 0.9).reindex(c.index).ffill()
    spy200 = spy.rolling(200).mean()
    prof = scfg.SWING_PROFILES["balanced_swing"]
    i = 250
    s1 = bt._hist_score(bt._feature_frame(c, h, l, v, spy), i, spy, spy200, prof)[0]
    # mutate the FUTURE (bars after i) drastically; score at i must not change
    c2 = c.copy(); c2.iloc[i + 1:] *= 5
    h2, l2 = c2 * 1.01, c2 * 0.99
    s2 = bt._hist_score(bt._feature_frame(c2, h2, l2, v, spy), i, spy, spy200, prof)[0]
    assert s1 == s2


# --------------------------------------------------------------------------- #
# Quota / catalyst
# --------------------------------------------------------------------------- #

def test_quota_exhausted_skips_fetch(monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-key-not-real")
    monkeypatch.setattr(scat, "_read_cache", lambda *a, **k: None)
    monkeypatch.setattr(scat, "_quota_remaining", lambda: 0)
    res = scat._news("ZZZZ", allow_fetch=True)
    assert res["status"] in ("exhausted", "skipped")

def test_cache_prevents_quota_use(monkeypatch):
    monkeypatch.setattr(scat, "_read_cache",
                        lambda *a, **k: {"status": "ok", "titles": ["x"], "scores": [0.2]})
    def _boom(*a, **k):
        raise AssertionError("network call despite cache")
    monkeypatch.setattr(scat.urllib.request, "urlopen", _boom)
    res = scat._news("AAA")
    assert res["status"] == "ok" and res.get("from_cache")

def test_quota_limited_catalyst_is_incomplete():
    c = scat.Catalyst("X", status="exhausted")
    comp, pen, notes = scat.catalyst_component(c, allow_earnings=False)
    assert comp == 0.5 and any("incomplete" in n for n in notes)


# --------------------------------------------------------------------------- #
# Open-risk sources / unknown stop
# --------------------------------------------------------------------------- #

def test_unknown_stop_creates_warning():
    pos = [orisk.OpenPosition("NVDA", 200, 190, 4),
           orisk.OpenPosition("AMD", 150, None, 6)]
    st = orisk.aggregate(pos, 10000, scfg.SWING_PROFILES["balanced_swing"])
    assert any("UNKNOWN stop" in r for r in st.reasons)
    assert st.new_trade_permission == "reduced"

def test_manual_csv_source(tmp_path):
    p = tmp_path / "pos.csv"
    p.write_text("ticker,shares,entry,stop\nNVDA,4,200,190\nAMD,6,150,\n")
    st = orisk.from_manual_csv(p, 10000, scfg.SWING_PROFILES["balanced_swing"])
    assert st.n_positions == 2
    assert any("UNKNOWN" in r for r in st.reasons)   # AMD blank stop

def test_robinhood_export_unavailable(tmp_path):
    st = orisk.from_robinhood_export(10000, path=tmp_path / "nope.json")
    assert st.incomplete
    assert any("unavailable" in r.lower() for r in st.reasons)

def test_robinhood_export_reads_positions(tmp_path):
    import json
    p = tmp_path / "rh.json"
    p.write_text(json.dumps([{"ticker": "NVDA", "shares": 4,
                              "average_cost": 200, "stop": 190}]))
    st = orisk.from_robinhood_export(10000, path=p)
    assert st.n_positions == 1

def test_robinhood_export_reads_daily_state_wrapper_shape(tmp_path):
    # daily_state.write_state() writes {"as_of":.., "positions":[...]} with
    # "price"/"cost_basis" field names, not a bare list of "average_cost" rows
    # -- both are real producers of ~/.rh_positions.json and must both work.
    import json
    p = tmp_path / "rh.json"
    p.write_text(json.dumps({"as_of": "2026-07-23", "positions": [
        {"ticker": "MRVL", "shares": 0.069107, "price": 211.03,
         "value": 14.58, "weight": 0.018, "stop": None, "cost_basis": 260.47},
    ]}))
    st = orisk.from_robinhood_export(790.65, path=p)
    assert st.n_positions == 1
    assert st.incomplete  # stop is None -> unknown-stop, correctly flagged


# --------------------------------------------------------------------------- #
# Alerts
# --------------------------------------------------------------------------- #

class _C:
    def __init__(self, t, s, d="long", f=True):
        self.ticker, self.score, self.direction = t, s, d
        self.setup_type, self.fresh = "breakout", f

def test_alerts_fire_on_high_conviction():
    state = {"date": "", "seen": [], "last_bias": "bullish", "last_scores": {}}
    a = sa.detect([_C("NVDA", 88)], "bullish", None, 0, state=state)
    assert any(x["kind"] == "high_conviction" for x in a)

def test_alerts_idempotent_same_day():
    today = date.today().isoformat()
    cands = [_C("NVDA", 88)]
    s1 = {"date": "", "seen": [], "last_bias": "bullish", "last_scores": {}}
    a1 = sa.detect(cands, "bullish", None, 0, state=dict(s1))
    seen = [f"{today}:{x['kind']}:{x['ticker']}" for x in a1]
    s2 = {"date": today, "seen": seen, "last_bias": "bullish",
          "last_scores": {"NVDA": 88}}
    a2 = sa.detect(cands, "bullish", None, 0, state=s2)
    assert len(a2) == 0

def test_alerts_bias_flip():
    state = {"date": date.today().isoformat(), "seen": [],
             "last_bias": "bullish", "last_scores": {}}
    a = sa.detect([], "bearish", None, 0, state=state)
    assert any(x["kind"] == "bias_flip" for x in a)


# --------------------------------------------------------------------------- #
# detect_stops — pure function, no I/O
# --------------------------------------------------------------------------- #

def test_detect_stops_breach():
    pos = [{"ticker": "MRVL", "stop": 205.0, "entry_price": 260.0}]
    alerts = sa.detect_stops(pos, {"MRVL": 204.50})
    assert len(alerts) == 1
    assert alerts[0]["kind"] == "stop_breach"
    assert "MRVL" in alerts[0]["message"]
    assert "sell MRVL" in alerts[0]["message"]

def test_detect_stops_breach_at_exact_stop():
    pos = [{"ticker": "FTNT", "stop": 132.57, "entry_price": 141.0}]
    alerts = sa.detect_stops(pos, {"FTNT": 132.57})
    assert alerts[0]["kind"] == "stop_breach"

def test_detect_stops_warn():
    pos = [{"ticker": "LRCX", "stop": 303.28, "entry_price": 339.0}]
    # 1% above stop = 306.31 — within default 1.5% warn band
    alerts = sa.detect_stops(pos, {"LRCX": 306.00})
    assert len(alerts) == 1
    assert alerts[0]["kind"] == "stop_warn"
    assert "%" in alerts[0]["message"]

def test_detect_stops_safe():
    pos = [{"ticker": "MRVL", "stop": 205.0, "entry_price": 260.0}]
    alerts = sa.detect_stops(pos, {"MRVL": 280.0})
    assert alerts == []

def test_detect_stops_missing_price():
    pos = [{"ticker": "MRVL", "stop": 205.0, "entry_price": 260.0}]
    alerts = sa.detect_stops(pos, {})      # no price data
    assert alerts == []

def test_detect_stops_multiple_positions():
    positions = [
        {"ticker": "MRVL", "stop": 205.0, "entry_price": 260.0},  # safe
        {"ticker": "LRCX", "stop": 303.28, "entry_price": 339.0}, # breach
        {"ticker": "FTNT", "stop": 132.57, "entry_price": 141.0}, # warn
    ]
    prices = {"MRVL": 280.0, "LRCX": 300.0, "FTNT": 134.5}
    alerts = sa.detect_stops(positions, prices)
    kinds = {a["ticker"]: a["kind"] for a in alerts}
    assert "MRVL" not in kinds
    assert kinds["LRCX"] == "stop_breach"
    assert kinds["FTNT"] == "stop_warn"

def test_detect_stops_no_stop_field():
    pos = [{"ticker": "MRVL", "stop": None, "entry_price": 260.0}]
    alerts = sa.detect_stops(pos, {"MRVL": 100.0})
    assert alerts == []

def test_open_positions_filters_correctly(tmp_path):
    import csv
    import swing_journal as sj
    # Write journal rows directly — this test targets _open_positions(), not log_proposal()
    path = tmp_path / "j.csv"
    fields = sj.FIELDS
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        base = {k: "" for k in fields}
        w.writerow({**base, "ticker": "AAPL", "stop": "160.00",
                    "entry_price": "172.50", "taken": "yes", "outcome": ""})
        w.writerow({**base, "ticker": "AAPL", "stop": "160.00",
                    "taken": "no", "outcome": ""})          # not taken — excluded
        w.writerow({**base, "ticker": "MSFT", "stop": "380.00",
                    "entry_price": "395.00", "taken": "yes",
                    "outcome": "win"})                      # closed — excluded
    jdf = sj.load_journal(path)
    positions = sa._open_positions(jdf)
    assert len(positions) == 1
    assert positions[0]["ticker"] == "AAPL"
    assert positions[0]["entry_price"] == 172.50
    assert positions[0]["stop"] == 160.0

# --------------------------------------------------------------------------- #
# Safety
# --------------------------------------------------------------------------- #

def test_no_execution_in_layer3_modules():
    for mod in ("swing_calibration", "swing_alerts"):
        src = (Path(__file__).resolve().parents[1] / f"{mod}.py").read_text(encoding="utf-8")
        for banned in ("place_equity_order", "place_order", "submit_order"):
            assert banned not in src
