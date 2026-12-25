"""
Tests for the swing-trading engine. Synthetic OHLCV -> deterministic, no
network. Covers the Task-11 checklist.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import swing_config as scfg
import swing_scanner as sc
import trade_proposal as tp
import position_review as pr
import market_bias as mb
import swing_journal as sj


# --------------------------------------------------------------------------- #
# Synthetic data builders
# --------------------------------------------------------------------------- #

def make_ohlcv(n=260, start=100.0, drift=0.004, vol=0.01, seed=1,
               end_offset_days=0, spike=0.0):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    close = start * np.cumprod(1 + rets)
    if spike:
        close[-3:] = close[-3:] * (1 + spike)  # recent vertical move
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=end_offset_days)
    idx = pd.bdate_range(end=end, periods=n)
    high = close * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.004, n)))
    volume = pd.Series(rng.integers(2_000_000, 6_000_000, n), index=idx, dtype=float)
    return pd.DataFrame({"Open": close, "High": high, "Low": low,
                         "Close": close, "Volume": volume}, index=idx)


def bullish_bias(vix=15.0):
    up = {s: make_ohlcv(drift=0.004, seed=hash(s) % 100)["Close"]
          for s in ("SPY", "QQQ", "IWM")}
    return mb.assess(up, vix=vix, curve_spread_pp=0.9, as_of=datetime.today())


def bearish_bias(vix=30.0):
    dn = {s: make_ohlcv(drift=-0.004, seed=hash(s) % 100)["Close"]
          for s in ("SPY", "QQQ", "IWM")}
    return mb.assess(dn, vix=vix, curve_spread_pp=-0.2, as_of=datetime.today())


# --------------------------------------------------------------------------- #
# Swing config
# --------------------------------------------------------------------------- #

def test_swing_profiles_validate():
    assert scfg.validate_swing_profiles() == []

def test_swing_sandbox_isolated():
    assert scfg.SWING_PROFILES["speculative_sandbox"].main_account_eligible is False

def test_swing_risk_ladder_monotonic():
    hi = [scfg.SWING_PROFILES[k].risk_per_trade_high for k in scfg.SWING_LADDER]
    assert hi == sorted(hi)


# --------------------------------------------------------------------------- #
# Market bias engine
# --------------------------------------------------------------------------- #

def test_strong_trend_permits_long():
    b = bullish_bias(vix=15)
    assert b.bias == "bullish"
    assert b.long_permission == "allowed"
    assert b.short_permission == "blocked"

def test_weak_trend_blocks_aggressive_long():
    b = bearish_bias(vix=30)
    assert b.bias == "bearish"
    assert b.long_permission in ("reduced", "blocked")
    assert b.aggressive_permission == "paused"

def test_high_vix_reduces_aggressive():
    b = bullish_bias(vix=27)          # bullish trend but elevated VIX
    assert b.aggressive_permission in ("reduced", "paused")

def test_stale_bias_blocks_buy_now():
    up = {s: make_ohlcv(drift=0.004)["Close"] for s in ("SPY", "QQQ", "IWM")}
    old = datetime.today() - timedelta(days=10)
    b = mb.assess(up, vix=15, curve_spread_pp=0.9, as_of=old)
    assert b.fresh is False
    assert b.aggressive_permission == "paused"


# --------------------------------------------------------------------------- #
# Scanner / Swing Setup Score
# --------------------------------------------------------------------------- #

def test_score_handles_missing_data():
    df = make_ohlcv()[["Close"]]      # no High/Low/Volume
    bench = make_ohlcv(drift=0.001)["Close"]
    cand = sc.score_candidate("X", df, bench, None, bullish_bias(),
                              scfg.SWING_PROFILES["balanced_swing"])
    assert 0 <= cand.score <= 100     # did not crash

def test_overextended_flags_chase_risk():
    df = make_ohlcv(drift=0.004, spike=0.25)   # vertical recent move
    bench = make_ohlcv(drift=0.001)["Close"]
    cand = sc.score_candidate("X", df, bench, None, bullish_bias(),
                              scfg.SWING_PROFILES["balanced_swing"])
    assert cand.chase_risk or cand.setup_type == "overextended" \
        or any("chase" in p for p in cand.penalties)

def test_breakdown_is_avoid():
    df = make_ohlcv(drift=-0.005)
    bench = make_ohlcv(drift=0.002)["Close"]
    cand = sc.score_candidate("X", df, bench, None, bearish_bias(),
                              scfg.SWING_PROFILES["balanced_swing"])
    assert cand.direction in ("avoid", "watch")

def test_blocked_market_caps_long():
    df = make_ohlcv(drift=0.004)
    bench = make_ohlcv(drift=0.001)["Close"]
    cand = sc.score_candidate("X", df, bench, None, bearish_bias(vix=32),
                              scfg.SWING_PROFILES["balanced_swing"])
    # bearish + very high VIX -> long blocked -> cannot be a clean long propose
    assert cand.direction != "long" or cand.score <= 55


# --------------------------------------------------------------------------- #
# Trade proposal: risk, RR, sizing, stale, chase
# --------------------------------------------------------------------------- #

def _good_long_candidate(profile=None):
    df = make_ohlcv(drift=0.0035, vol=0.008, seed=7)
    bench = make_ohlcv(drift=0.0005, seed=99)["Close"]
    return sc.score_candidate("X", df, bench, None, bullish_bias(),
                              profile or scfg.SWING_PROFILES["balanced_swing"])

def test_position_sizing_respects_risk_per_trade():
    cand = _good_long_candidate()
    if cand.direction != "long" or np.isnan(cand.stop):
        pytest.skip("synthetic candidate not a clean long")
    prof = scfg.SWING_PROFILES["balanced_swing"]
    p = tp.build_proposal(cand, bankroll=10000, profile=prof)
    if p.verdict == "PROPOSE":
        # max risk must not exceed the profile's high risk-per-trade band
        assert p.max_dollar_risk <= 10000 * prof.risk_per_trade_high + 0.5

def test_rr_below_threshold_rejected():
    cand = _good_long_candidate()
    strict = scfg.SwingProfile(**{**scfg.SWING_PROFILES["balanced_swing"].__dict__,
                                  "min_risk_reward": 5.0})
    p = tp.build_proposal(cand, bankroll=10000, profile=strict)
    assert p.verdict in ("NO-TRADE", "WATCH", "LATE")

def test_stale_data_blocks_proposal():
    df = make_ohlcv(drift=0.004, end_offset_days=15)   # last bar 15d old
    bench = make_ohlcv(drift=0.001, end_offset_days=15)["Close"]
    cand = sc.score_candidate("X", df, bench, None, bullish_bias(),
                              scfg.SWING_PROFILES["balanced_swing"])
    p = tp.build_proposal(cand, bankroll=10000)
    assert cand.fresh is False
    assert p.verdict == "NO-TRADE"
    assert p.shares == 0.0

def test_bigger_stop_distance_smaller_size():
    cand = _good_long_candidate()
    if cand.direction != "long" or np.isnan(cand.stop):
        pytest.skip("not a clean long")
    p1 = tp.build_proposal(cand, bankroll=10000)
    wide = sc.SwingCandidate(**{**cand.__dict__, "stop": cand.last * 0.5})
    p2 = tp.build_proposal(wide, bankroll=10000)
    if p1.verdict == "PROPOSE" and p2.verdict == "PROPOSE":
        assert p2.shares <= p1.shares


# --------------------------------------------------------------------------- #
# Exit / position review: never widen stops
# --------------------------------------------------------------------------- #

def test_exit_never_widens_stop_on_loser():
    s = pr.PositionState("X", entry=100, current=96, stop=95, target1=110,
                         target2=120, days_in_trade=4, time_stop_days=30,
                         market_bias="bullish", momentum_ok=False,
                         rel_strength_ok=False)
    r = pr.review(s)
    assert r.suggested_stop >= s.stop    # never below original

def test_exit_at_stop_triggers_exit():
    # In a non-bull regime the stop is honored immediately (no grace window).
    s = pr.PositionState("X", entry=100, current=95, stop=95, target1=110,
                         target2=120, days_in_trade=4, time_stop_days=30,
                         market_bias="choppy", momentum_ok=True,
                         rel_strength_ok=True)
    assert pr.review(s).primary == "exit"

def test_bull_grace_holds_through_early_stop():
    # In a bull regime, an early stop touch (within grace) holds, not exits.
    s = pr.PositionState("X", entry=100, current=95, stop=95, target1=110,
                         target2=120, days_in_trade=2, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True)
    assert pr.review(s).primary == "hold"

def test_bull_grace_expires_then_exits():
    # Past the grace window, the stop is honored even in a bull regime.
    s = pr.PositionState("X", entry=100, current=95, stop=95, target1=110,
                         target2=120, days_in_trade=6, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True)
    assert pr.review(s).primary == "exit"

def test_bear_regime_no_grace_exits_immediately():
    s = pr.PositionState("X", entry=100, current=95, stop=95, target1=110,
                         target2=120, days_in_trade=2, time_stop_days=30,
                         market_bias="bearish", momentum_ok=True,
                         rel_strength_ok=True)
    assert pr.review(s).primary == "exit"

def test_grace_disabled_exits_immediately():
    # grace_days=0 reverts to honoring the stop immediately even in bull.
    s = pr.PositionState("X", entry=100, current=95, stop=95, target1=110,
                         target2=120, days_in_trade=2, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True, grace_days=0)
    assert pr.review(s).primary == "exit"

def test_target1_triggers_partial_and_breakeven_stop():
    s = pr.PositionState("X", entry=100, current=110, stop=95, target1=110,
                         target2=120, days_in_trade=4, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True)
    r = pr.review(s)
    assert "take_partial" in r.actions
    assert r.suggested_stop >= 100       # raised to >= breakeven


# --- ATR trailing stop (the OOS-validated exit edge, wired live) ------------- #
def test_trail_ratchets_stop_up_to_peak_minus_atr():
    # peak 130, ATR 5, 2xATR trail -> stop should ratchet to 120 (above the 95
    # original), price 126 still above it so no exit.
    s = pr.PositionState("X", entry=100, current=126, stop=95, target1=140,
                         target2=160, days_in_trade=12, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True, atr=5.0, peak_price=130)
    r = pr.review(s)
    assert "trail_stop" in r.actions
    assert r.suggested_stop == pytest.approx(120.0)

def test_trail_breach_exits_when_giveback_exceeds_2atr():
    # gave back >2xATR from the peak (130 - 2*5 = 120; price 118 <= 120) -> exit.
    s = pr.PositionState("X", entry=100, current=118, stop=95, target1=140,
                         target2=160, days_in_trade=12, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True, atr=5.0, peak_price=130)
    assert pr.review(s).primary == "exit"

def test_trail_breach_suppressed_during_grace():
    # same breach but still inside the bull-regime grace window -> hold, not exit.
    s = pr.PositionState("X", entry=100, current=118, stop=95, target1=140,
                         target2=160, days_in_trade=2, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True, atr=5.0, peak_price=130)
    assert pr.review(s).primary != "exit"

def test_trail_never_widens_stop():
    # a trail level below the existing stop must never lower it.
    s = pr.PositionState("X", entry=100, current=126, stop=124, target1=140,
                         target2=160, days_in_trade=12, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True, atr=5.0, peak_price=130)
    r = pr.review(s)               # trail level 120 < stop 124 -> keep 124
    assert r.suggested_stop >= 124

def test_no_atr_means_no_trailing():
    # without ATR the engine behaves exactly as before (no trail action).
    s = pr.PositionState("X", entry=100, current=126, stop=95, target1=140,
                         target2=160, days_in_trade=12, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True)
    assert "trail_stop" not in pr.review(s).actions

def test_fetch_position_context_from_injected_df():
    idx = pd.date_range("2024-01-01", periods=60, freq="B")
    c = pd.Series(np.linspace(100, 160, 60), index=idx)
    df = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99,
                       "Close": c, "Volume": pd.Series(1e6, index=idx)})
    ctx = pr.fetch_position_context("X", entry_date="2024-03-01", df=df)
    assert ctx["current"] == pytest.approx(float(c.iloc[-1]))
    assert ctx["atr"] > 0
    since = df[df.index >= pd.Timestamp("2024-03-01")]["High"]
    assert ctx["peak_price"] == pytest.approx(float(since.max()))

def test_fetch_position_context_no_entry_date_leaves_peak_none():
    idx = pd.date_range("2024-01-01", periods=40, freq="B")
    c = pd.Series(np.linspace(100, 120, 40), index=idx)
    df = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99,
                       "Close": c, "Volume": pd.Series(1e6, index=idx)})
    ctx = pr.fetch_position_context("X", df=df)
    assert ctx["peak_price"] is None      # no give-back exit without a peak

def test_fetch_position_context_empty_df_is_none():
    assert pr.fetch_position_context("X", df=pd.DataFrame()) is None

def test_fractional_flag_adds_monitored_caveat():
    base = dict(target1=140, target2=160, days_in_trade=12, time_stop_days=30,
                market_bias="bullish", momentum_ok=True, rel_strength_ok=True,
                atr=5.0, peak_price=130)
    frac = pr.PositionState("X", 100, 126, 95, fractional=True, **base)
    whole = pr.PositionState("X", 100, 126, 95, fractional=False, **base)
    assert "MONITORED" in pr.review(frac).note
    assert "MONITORED" not in pr.review(whole).note

def test_earnings_triggers_exit_before_earnings():
    s = pr.PositionState("X", entry=100, current=104, stop=98, target1=110,
                         target2=120, days_in_trade=4, time_stop_days=30,
                         market_bias="bullish", momentum_ok=True,
                         rel_strength_ok=True, earnings_in_days=2)
    assert "exit_before_earnings" in pr.review(s).actions


# --------------------------------------------------------------------------- #
# Journal
# --------------------------------------------------------------------------- #

def test_journal_saves_proposal(tmp_path):
    cand = _good_long_candidate()
    p = tp.build_proposal(cand, bankroll=10000, market_bias_label="bullish")
    path = tmp_path / "j.csv"
    sj.log_proposal(p, sector_bias="risk-on", catalyst_flags="none", path=path)
    df = sj.load_journal(path)
    assert len(df) == 1
    assert df.iloc[0]["ticker"] == "X"
    assert "swing_score" in df.columns
    assert "entry_price" in df.columns   # field present even when not filled

def test_journal_fill_price_via_log_proposal(tmp_path):
    cand = _good_long_candidate()
    p = tp.build_proposal(cand, bankroll=10000, market_bias_label="bullish")
    path = tmp_path / "j.csv"
    sj.log_proposal(p, taken="yes", fill_price=123.45, path=path)
    df = sj.load_journal(path)
    assert float(df.iloc[0]["entry_price"]) == 123.45

def test_mark_taken_with_fill_price(tmp_path):
    cand = _good_long_candidate()
    p = tp.build_proposal(cand, bankroll=10000, market_bias_label="bullish")
    path = tmp_path / "j.csv"
    sj.log_proposal(p, path=path)                    # no fill price yet
    sj.mark_taken("X", True, fill_price=99.99, path=path)
    df = sj.load_journal(path)
    assert df.iloc[0]["taken"] == "yes"
    assert float(df.iloc[0]["entry_price"]) == 99.99

def test_mark_taken_without_fill_price(tmp_path):
    cand = _good_long_candidate()
    p = tp.build_proposal(cand, bankroll=10000, market_bias_label="bullish")
    path = tmp_path / "j.csv"
    sj.log_proposal(p, path=path)
    result = sj.mark_taken("X", True, path=path)
    assert result is True
    df = sj.load_journal(path)
    assert df.iloc[0]["taken"] == "yes"


# --------------------------------------------------------------------------- #
# trade_proposal CLI argument parsing
# --------------------------------------------------------------------------- #

def test_parse_args_no_args():
    ticker, bankroll, profile = tp._parse_args([])
    # default bankroll now tracks real account equity (pnl_state), not phantom $10k
    assert bankroll == tp.live_bankroll()
    assert ticker is None
    assert profile is None

def test_parse_args_ticker_uppercased():
    ticker, bankroll, profile = tp._parse_args(["aapl"])
    assert ticker == "AAPL"
    assert bankroll == tp.live_bankroll()
    assert profile is None

def test_parse_args_ticker_and_bankroll():
    ticker, bankroll, _ = tp._parse_args(["NVDA", "37.23"])
    assert ticker == "NVDA"
    assert abs(bankroll - 37.23) < 0.001

def test_parse_args_full_three_args():
    ticker, bankroll, profile = tp._parse_args(["MRVL", "5000", "speculative_sandbox"])
    assert ticker == "MRVL"
    assert bankroll == 5000.0
    assert profile is not None
    assert profile.sandbox_only is True

def test_parse_args_invalid_bankroll_falls_back():
    _, bankroll, _ = tp._parse_args(["TSLA", "notanumber"])
    assert bankroll == tp.live_bankroll()   # bad input → real equity, not a crash

def test_parse_args_help_flag_stripped():
    ticker, _, _ = tp._parse_args(["-h"])
    assert ticker is None

def test_parse_args_unknown_profile_returns_none():
    _, _, profile = tp._parse_args(["NVDA", "10000", "does_not_exist"])
    assert profile is None

def test_parse_args_real_profile_names():
    import swing_config as scfg
    for name in scfg.SWING_PROFILES:
        _, _, profile = tp._parse_args(["AAPL", "10000", name])
        assert profile is not None, f"Profile '{name}' should resolve"
        assert profile.name == scfg.SWING_PROFILES[name].name


# --------------------------------------------------------------------------- #
# Safety: no autonomous execution introduced
# --------------------------------------------------------------------------- #

def test_no_order_placement_in_swing_modules():
    banned = ("place_equity_order", "place_order", "submit_order")
    for mod in ("swing_scanner", "trade_proposal", "position_review",
                "market_bias", "swing_journal", "swing_config"):
        src = (Path(__file__).resolve().parents[1] / f"{mod}.py").read_text(encoding="utf-8")
        for b in banned:
            assert b not in src, f"{mod} references {b}"

def test_proposal_states_human_approval():
    cand = _good_long_candidate()
    p = tp.build_proposal(cand, bankroll=10000)
    assert "HUMAN APPROVAL REQUIRED" in p.approval
    assert "Execution disabled" in p.approval
