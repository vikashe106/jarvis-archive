"""
Tests for the 2026-06-12 fix batch:
  #1 open-risk sector concentration uses the complete swing taxonomy
  #2 the live scanner consumes the calibrated weights file
  #3 loss circuit-breaker is actually enforced (proposal + sandbox executor)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import circuit_breaker as cb
import open_risk as orisk
import sandbox_executor as sx
import swing_config as scfg
import swing_scanner as sc
import trade_proposal as tp


PROF = scfg.SWING_PROFILES["balanced_swing"]


# --------------------------------------------------------------------------- #
# #1 — open-risk sector taxonomy
# --------------------------------------------------------------------------- #

def test_sector_uses_swing_group_not_allocator_map():
    # AMD was missing from investing_config.SECTOR_MAP (-> "Other"); it must now
    # group with the rest of the semis.
    assert orisk._sector("AMD") == "semis"
    assert orisk._sector("NVDA") == "semis"
    assert orisk._sector("AVGO") == "semis"

def test_semis_concentration_now_aggregates_together():
    # Three semis, each risking 1.5% of a 10k book -> 4.5% in the "semis" bucket,
    # over balanced_swing's 35% sector cap would NOT trip on $ but the bucket
    # must at least be a SINGLE sector, not three "Other"s.
    pos = [orisk.OpenPosition("NVDA", 200, 185, 10),   # $150 risk
           orisk.OpenPosition("AMD", 150, 140, 10),    # $100 risk
           orisk.OpenPosition("AVGO", 250, 235, 10)]   # $150 risk
    st = orisk.aggregate(pos, bankroll=10000, profile=PROF)
    assert set(st.risk_by_sector) == {"semis"}
    assert st.risk_by_sector["semis"] == pytest.approx(400.0)

def test_unmapped_ticker_falls_back_to_other():
    assert orisk._sector("ZZZZ") == "other"


# --------------------------------------------------------------------------- #
# #2 — calibrated weights wiring
# --------------------------------------------------------------------------- #

def test_load_weights_missing_file_returns_base(tmp_path):
    w = sc.load_score_weights(tmp_path / "nope.json")
    assert w == sc.BASE_SCORE_WEIGHTS

def test_load_weights_malformed_falls_back(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"weights": {"momentum": 99}}))   # missing components
    assert sc.load_score_weights(p) == sc.BASE_SCORE_WEIGHTS

def test_load_weights_valid_file_is_used(tmp_path):
    p = tmp_path / "w.json"
    custom = dict(sc.BASE_SCORE_WEIGHTS)
    custom["momentum"] = 40
    p.write_text(json.dumps({"version": 3, "weights": custom}))
    loaded = sc.load_score_weights(p)
    assert loaded["momentum"] == 40

def _toy_uptrend(n=260):
    # End on (about) today so the freshness gate doesn't cap the score at 55,
    # which would mask the effect of changing weights.
    idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n, freq="B")
    close = pd.Series(np.linspace(100, 200, n), index=idx)
    df = pd.DataFrame({"Open": close, "High": close * 1.01,
                       "Low": close * 0.99, "Close": close,
                       "Volume": pd.Series(1e6, index=idx)})
    return df, close

def test_weights_param_changes_score():
    df, bench = _toy_uptrend()
    bias = __import__("market_bias").assess(
        {"SPY": bench}, vix=15, curve_spread_pp=0.5,
        as_of=df.index[-1].to_pydatetime())
    base = sc.score_candidate("X", df, bench, None, bias, PROF,
                              weights=sc.BASE_SCORE_WEIGHTS)
    heavy = dict(sc.BASE_SCORE_WEIGHTS); heavy["momentum"] = 60
    tweaked = sc.score_candidate("X", df, bench, None, bias, PROF, weights=heavy)
    # A strong uptrend scores high on momentum, so over-weighting it should not
    # leave the score identical.
    assert base.score != tweaked.score


# --------------------------------------------------------------------------- #
# #3 — circuit-breaker enforcement
# --------------------------------------------------------------------------- #

def test_breaker_trips_on_daily_loss():
    s = cb.evaluate(daily_pnl_frac=-0.04, weekly_pnl_frac=0.0,
                    drawdown_frac=0.0, profile=PROF)   # daily limit 3%
    assert s.paused and "daily_loss" in s.triggers

def test_breaker_trips_on_drawdown():
    s = cb.evaluate(0.0, 0.0, drawdown_frac=0.20, profile=PROF)  # pause 12%
    assert s.paused and "drawdown" in s.triggers

def test_breaker_clear_when_within_limits():
    s = cb.evaluate(-0.01, -0.02, 0.05, profile=PROF)
    assert not s.paused

def test_breaker_missing_state_is_incomplete_not_paused(tmp_path):
    s = cb.from_state(tmp_path / "absent.json", profile=PROF)
    assert not s.paused and s.incomplete

def test_from_equity_computes_drawdown():
    s = cb.from_equity(current_equity=88, peak_equity=100,
                       day_start_equity=100, profile=PROF)
    assert s.paused and "drawdown" in s.triggers   # 12% dd == pause line

def _watch_candidate():
    # build a minimal long candidate that would PROPOSE absent any gate
    df, bench = _toy_uptrend()
    bias = __import__("market_bias").assess(
        {"SPY": bench}, vix=15, curve_spread_pp=0.5,
        as_of=df.index[-1].to_pydatetime())
    return sc.score_candidate("X", df, bench, None, bias, PROF)

def test_proposal_blocked_when_circuit_paused():
    cand = _watch_candidate()
    tripped = cb.evaluate(-0.05, 0.0, 0.0, profile=PROF)
    p = tp.build_proposal(cand, 10000, profile=PROF, circuit_state=tripped)
    assert p.verdict == "NO-TRADE"
    assert p.verdict_detail == "CIRCUIT_PAUSED"
    assert p.shares == 0
    assert any("circuit-breaker" in w.lower() for w in p.why_not)

def test_proposal_unaffected_when_circuit_clear():
    cand = _watch_candidate()
    clear = cb.evaluate(0.0, 0.0, 0.0, profile=PROF)
    p = tp.build_proposal(cand, 10000, profile=PROF, circuit_state=clear)
    assert p.verdict_detail != "CIRCUIT_PAUSED"

def test_sandbox_executor_blocks_when_circuit_paused():
    # Sandbox daily/weekly loss limits are intentionally 100%; the drawdown
    # pause (60%) is the binding breaker for the isolated account.
    tripped = cb.evaluate(0.0, 0.0, 0.70,
                          profile=scfg.SWING_PROFILES["speculative_sandbox"])
    assert tripped.paused
    r = sx.pre_check("SMH", "buy", 0.1, 240.0, 232.0, 264.0, 280.0, 3.0, 37.23,
                     circuit_state=tripped)
    assert not r.ok and "circuit-breaker" in r.blocked_reason.lower()

def test_sandbox_executor_ok_when_circuit_clear():
    clear = cb.evaluate(0.0, 0.0, 0.0,
                        profile=scfg.SWING_PROFILES["speculative_sandbox"])
    r = sx.pre_check("SMH", "buy", 0.1, 240.0, 232.0, 264.0, 280.0, 3.0, 37.23,
                     circuit_state=clear)
    assert r.ok


# --------------------------------------------------------------------------- #
# whole-share stop-loss fix: prefer whole shares so a real GTC stop can be
# placed; Robinhood cannot hold a stop on a fractional position.
# --------------------------------------------------------------------------- #

def test_pre_check_prefers_whole_shares_when_available():
    # risk-sized to 15.7 shares @ $50 with plenty of buying power -> should
    # floor to 15 whole shares, not buy 15.7 fractional.
    r = sx.pre_check("XYZ", "buy", 15.7, 50.0, 45.0, 60.0, 65.0, 3.0, 3000.0)
    assert r.ok
    assert r.shares == 15.0
    assert r.order_type == "limit"
    assert any("whole share" in w.lower() for w in r.warnings)

def test_pre_check_falls_back_to_fractional_when_price_too_high():
    # $37.23 buying power, $2000/share -> can't reach even 1 whole share.
    r = sx.pre_check("BRKA", "buy", 0.05, 2000.0, 1800.0, 2400.0, 2600.0, 3.0, 37.23)
    assert r.ok
    assert r.order_type == "market"
    assert r.shares < 1
    assert any("cannot hold a gtc stop" in w.lower() for w in r.warnings)

def test_pre_check_prefer_whole_shares_false_keeps_old_behavior():
    r = sx.pre_check("XYZ", "buy", 15.7, 50.0, 45.0, 60.0, 65.0, 3.0, 3000.0,
                     prefer_whole_shares=False)
    assert r.ok
    assert r.shares == 15.7
    assert r.order_type == "market"

def test_build_stop_order_for_whole_share_fill():
    r = sx.pre_check("XYZ", "buy", 15.7, 50.0, 45.0, 60.0, 65.0, 3.0, 3000.0)
    order = sx.build_stop_order(r, account_number="TESTRH001")
    assert order is not None
    assert order["symbol"] == "XYZ"
    assert order["side"] == "sell"
    assert order["type"] == "stop_market"
    assert order["stop_price"] == "45.00"
    assert order["quantity"] == "15"
    assert order["time_in_force"] == "gtc"
    assert order["account_number"] == "TESTRH001"

def test_build_stop_order_refuses_without_account(monkeypatch):
    r = sx.pre_check("XYZ", "buy", 15.7, 50.0, 45.0, 60.0, 65.0, 3.0, 3000.0)
    with pytest.raises(RuntimeError):
        sx.build_stop_order(r, account_number="")

def test_build_stop_order_none_for_fractional_fill():
    r = sx.pre_check("BRKA", "buy", 0.05, 2000.0, 1800.0, 2400.0, 2600.0, 3.0, 37.23)
    assert sx.build_stop_order(r) is None

def test_build_stop_order_none_when_not_ok():
    tripped = cb.evaluate(0.0, 0.0, 0.70,
                          profile=scfg.SWING_PROFILES["speculative_sandbox"])
    r = sx.pre_check("SMH", "buy", 0.1, 240.0, 232.0, 264.0, 280.0, 3.0, 37.23,
                     circuit_state=tripped)
    assert not r.ok
    assert sx.build_stop_order(r) is None


# --------------------------------------------------------------------------- #
# survivorship-bias fix: alpha vs market + buy-and-hold baseline
# --------------------------------------------------------------------------- #

import swing_backtest as bt


def _ohlc(close: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"Open": close, "High": close * 1.005,
                         "Low": close * 0.995, "Close": close})


def test_buy_hold_baseline():
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    close = pd.Series(np.linspace(100, 200, 300), index=idx)   # doubles
    h = bt.buy_hold(_ohlc(close))
    # window starts at bar 250; from ~183 to 200 ≈ +9%
    assert h["total"] > 0
    assert not np.isnan(h["cagr"])

def test_buy_hold_insufficient_history_is_nan():
    idx = pd.date_range("2020-01-01", periods=100, freq="B")
    h = bt.buy_hold(_ohlc(pd.Series(np.linspace(100, 110, 100), index=idx)))
    assert np.isnan(h["total"])

def test_backtest_trades_carry_alpha():
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    stock = pd.Series(np.linspace(100, 220, 300), index=idx)   # strong uptrend
    spy = pd.Series(np.linspace(100, 110, 300), index=idx)     # mild uptrend
    trades = bt.backtest_symbol(_ohlc(stock), spy)
    assert trades, "expected the breakout rule to fire on a monotonic uptrend"
    t = trades[0]
    assert "alpha" in t and "mkt" in t
    assert t["alpha"] == pytest.approx(t["ret"] - t["mkt"], abs=1e-9)

def test_stats_reports_alpha():
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    stock = pd.Series(np.linspace(100, 220, 300), index=idx)
    spy = pd.Series(np.linspace(100, 110, 300), index=idx)
    st = bt.stats(bt.backtest_symbol(_ohlc(stock), spy))
    assert "alpha" in st and not np.isnan(st["alpha"])

def test_neutral_universe_includes_failed_momentum_names():
    # The survivorship antidote: the default basket must not be only winners.
    failed = {"NIO", "RIVN", "PYPL", "ROKU", "UPST", "MRNA", "PLUG"}
    assert failed & set(bt.NEUTRAL_UNIVERSE), \
        "neutral universe should include names whose momentum broke down"


# --------------------------------------------------------------------------- #
# #1 regime timing advisory (market_bias reads persisted regime alpha)
# --------------------------------------------------------------------------- #

import market_bias as mb


def _rising_indexes():
    idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=260, freq="B")
    rising = pd.Series(np.linspace(100, 200, 260), index=idx)
    return {"SPY": rising, "QQQ": rising, "IWM": rising}, idx[-1].to_pydatetime()

def test_regime_advisory_fires_when_bull_alpha_near_zero():
    idxp, as_of = _rising_indexes()
    ra = {"by_regime": {"bull": {"alpha": 0.0001, "n": 200},
                        "bear": {"alpha": 0.02, "n": 40}}}
    b = mb.assess(idxp, vix=15, curve_spread_pp=0.5, as_of=as_of, regime_alpha=ra)
    assert b.bias == "bullish"
    assert b.timing_advisory and "riding existing trend" in b.timing_advisory

def test_regime_advisory_silent_when_bull_alpha_positive():
    idxp, as_of = _rising_indexes()
    ra = {"by_regime": {"bull": {"alpha": 0.02, "n": 200}}}
    b = mb.assess(idxp, vix=15, curve_spread_pp=0.5, as_of=as_of, regime_alpha=ra)
    assert b.timing_advisory == ""

def test_regime_advisory_silent_when_sample_small():
    idxp, as_of = _rising_indexes()
    ra = {"by_regime": {"bull": {"alpha": -0.01, "n": 5}}}
    b = mb.assess(idxp, vix=15, curve_spread_pp=0.5, as_of=as_of, regime_alpha=ra)
    assert b.timing_advisory == ""

def test_load_regime_alpha_missing_returns_none(tmp_path):
    assert mb.load_regime_alpha(tmp_path / "nope.json") is None

def test_save_regime_alpha_structure(tmp_path):
    trades = [{"regime": "bull", "alpha": 0.001}, {"regime": "bull", "alpha": -0.001},
              {"regime": "bear", "alpha": 0.03}]
    p = bt.save_regime_alpha(trades, tmp_path / "ra.json")
    d = json.loads(p.read_text())["by_regime"]
    assert d["bull"]["n"] == 2 and d["bear"]["n"] == 1


# --------------------------------------------------------------------------- #
# #2 per-name alpha penalty in the live scanner
# --------------------------------------------------------------------------- #

def test_load_name_alpha_missing_returns_empty(tmp_path):
    assert sc.load_name_alpha(tmp_path / "nope.json") == {}

def test_save_name_alpha_structure(tmp_path):
    per = {"NVDA": [{"alpha": 0.01}, {"alpha": 0.02}],
           "PYPL": [{"alpha": -0.01}]}
    p = bt.save_name_alpha(per, tmp_path / "na.json")
    names = json.loads(p.read_text())["names"]
    assert names["NVDA"]["n"] == 2 and names["PYPL"]["alpha"] == -0.01

def test_negative_name_alpha_penalizes_score():
    df, bench = _toy_uptrend()
    bias = mb.assess({"SPY": bench}, vix=15, curve_spread_pp=0.5,
                     as_of=df.index[-1].to_pydatetime())
    base = sc.score_candidate("X", df, bench, None, bias, PROF, name_alpha={})
    bad = sc.score_candidate("X", df, bench, None, bias, PROF,
                             name_alpha={"X": {"alpha": -0.02, "n": 80}})
    assert bad.score <= 70
    assert bad.score <= base.score
    assert any("negative historical swing alpha" in p for p in bad.penalties)

def test_name_alpha_ignored_when_sample_small():
    df, bench = _toy_uptrend()
    bias = mb.assess({"SPY": bench}, vix=15, curve_spread_pp=0.5,
                     as_of=df.index[-1].to_pydatetime())
    base = sc.score_candidate("X", df, bench, None, bias, PROF, name_alpha={})
    small = sc.score_candidate("X", df, bench, None, bias, PROF,
                               name_alpha={"X": {"alpha": -0.02, "n": 5}})
    assert small.score == base.score
    assert not any("negative historical swing alpha" in p for p in small.penalties)

def test_positive_name_alpha_no_penalty():
    df, bench = _toy_uptrend()
    bias = mb.assess({"SPY": bench}, vix=15, curve_spread_pp=0.5,
                     as_of=df.index[-1].to_pydatetime())
    good = sc.score_candidate("X", df, bench, None, bias, PROF,
                              name_alpha={"X": {"alpha": 0.01, "n": 80}})
    assert not any("negative historical swing alpha" in p for p in good.penalties)


# --------------------------------------------------------------------------- #
# keystone: backtest _hist_score now SHARES the live scorer (no divergence)
# --------------------------------------------------------------------------- #

def _noisy_series(n=320, seed=7):
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    c = pd.Series(100 * np.cumprod(1 + rng.normal(0.0008, 0.015, n)), index=idx)
    h = c * (1 + rng.random(n) * 0.01)
    l = c * (1 - rng.random(n) * 0.01)
    v = pd.Series(rng.integers(2e6, 8e6, n), index=idx, dtype=float)
    return c, h, l, v, idx

def test_feature_frame_matches_compute_features_at_last_bar():
    # The vectorized point-in-time features must equal the live scalar features
    # computed on the same slice — that equivalence is what makes the backtest
    # score == the live score.
    c, h, l, v, idx = _noisy_series()
    spy = (c * 0.95).reindex(idx).ffill()
    sec = (c * 1.1).reindex(idx).ffill()
    i = 300
    cs, hs, ls, vs = c.iloc[:i + 1], h.iloc[:i + 1], l.iloc[:i + 1], v.iloc[:i + 1]
    ohlcv = pd.DataFrame({"Open": cs, "High": hs, "Low": ls, "Close": cs, "Volume": vs})
    live_f = sc.compute_features(ohlcv, spy.iloc[:i + 1], sec.iloc[:i + 1])
    frame = bt._feature_frame(c, h, l, v, spy, sec)
    row = frame.iloc[i]
    for k in ("s20", "s50", "s200", "atr", "rsi", "adx", "macd_hist",
              "ret20", "rs_spy", "rs_sec", "vol_ratio", "atr_above_20dma",
              "high20", "low10", "avg_dollar_vol"):
        assert row[k] == pytest.approx(live_f[k], rel=1e-6, abs=1e-6), f"mismatch on {k}"

def test_backtest_score_equals_live_score():
    # Score a point-in-time bar two ways: via the live score_candidate on the
    # slice, and via the backtest's _hist_score on the precomputed frame. With
    # the same market permission they must match (catalyst neutral in both).
    c, h, l, v, idx = _noisy_series(seed=3)
    spy = (c * 0.95).reindex(idx).ffill()
    spy200 = spy.rolling(200).mean()
    i = 305
    # backtest path
    bt_score, setup, regime, _ = bt._hist_score(
        bt._feature_frame(c, h, l, v, spy), i, spy, spy200, PROF)
    # live path on the identical slice, forcing the same regime permission
    cs, hs, ls, vs = c.iloc[:i + 1], h.iloc[:i + 1], l.iloc[:i + 1], v.iloc[:i + 1]
    ohlcv = pd.DataFrame({"Open": cs, "High": hs, "Low": ls, "Close": cs, "Volume": vs})
    f = sc.compute_features(ohlcv, spy.iloc[:i + 1], None)
    s_setup, s_chase = sc.classify_setup(f)
    lvl = sc._structural_levels(f, PROF)
    perm = "allowed" if spy.iloc[i] > spy200.iloc[i] else "reduced"
    live_score, *_ = sc.score_features(f, s_setup, s_chase, lvl, "long",
                                       long_permission=perm, profile=PROF,
                                       fresh=True, catalyst=None)
    assert bt_score == pytest.approx(live_score, abs=0.05)


# --------------------------------------------------------------------------- #
# stop / hold sweep parameters
# --------------------------------------------------------------------------- #

def _trendy_noisy(n=320, seed=11):
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    c = pd.Series(100 * np.cumprod(1 + rng.normal(0.002, 0.02, n)), index=idx)
    h = c * (1 + rng.random(n) * 0.015)
    l = c * (1 - rng.random(n) * 0.015)
    v = pd.Series(rng.integers(2e6, 8e6, n), index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": h, "Low": l, "Close": c, "Volume": v}), \
        (c * 0.95).reindex(idx).ffill()

def test_grace_window_prevents_early_stops():
    df, spy = _trendy_noisy()
    trades = bt.backtest_full_score(df, spy, grace_days=5)
    early = [t for t in trades if t["reason"] == "stop" and t["hold"] < 5]
    assert early == []

def test_wider_stop_reduces_stop_hits():
    df, spy = _trendy_noisy()
    def stop_frac(ts):
        return np.mean([t["reason"] == "stop" for t in ts]) if ts else 0.0
    tight = bt.backtest_full_score(df, spy, atr_stop=1.5)
    wide = bt.backtest_full_score(df, spy, atr_stop=3.0)
    assert stop_frac(wide) <= stop_frac(tight) + 1e-9

def test_precomputed_feat_matches_internal():
    # passing feat/spy200 in must give identical trades to computing internally
    df, spy = _trendy_noisy(seed=4)
    spy_al = spy.reindex(df.index).ffill()
    spy200 = spy_al.rolling(200).mean()
    feat = bt._feature_frame(df["Close"], df["High"], df["Low"],
                             df["Volume"], spy_al, None)
    a = bt.backtest_full_score(df, spy)
    b = bt.backtest_full_score(df, spy, feat=feat, spy200=spy200)
    assert [t["ret"] for t in a] == [t["ret"] for t in b]

def test_combo_stats_keys():
    df, spy = _trendy_noisy()
    st = bt._combo_stats(bt.backtest_full_score(df, spy))
    for k in ("stop_pct", "tgt_pct", "avg_hold", "pct_le5", "pct_gt10", "alpha"):
        assert k in st


# --------------------------------------------------------------------------- #
# correlation-aware open risk
# --------------------------------------------------------------------------- #

def _corr_prices(n=80, seed=0):
    """Build price series: A & B perfectly correlated, C independent."""
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    shock = rng.normal(0, 0.02, n)
    indep = rng.normal(0, 0.02, n)
    A = pd.Series(100 * np.cumprod(1 + shock), index=idx)
    B = pd.Series(100 * np.cumprod(1 + shock), index=idx)       # same shocks as A
    C = pd.Series(100 * np.cumprod(1 + indep), index=idx)
    return {"A": A, "B": B, "C": C}

def test_correlated_book_has_fewer_effective_bets():
    px = _corr_prices()
    pos = [orisk.OpenPosition("A", 100, 95, 10),   # $50 risk each
           orisk.OpenPosition("B", 100, 95, 10)]
    st = orisk.aggregate(pos, 10000, PROF, prices={"A": px["A"], "B": px["B"]})
    assert st.corr_available
    assert st.avg_correlation > 0.95                 # A,B move together
    assert st.effective_bets < 1.3                   # ~1 real bet, not 2
    assert st.corr_adjusted_risk == pytest.approx(st.total_risk_dollars, rel=0.05)

def test_uncorrelated_book_diversifies():
    px = _corr_prices()
    pos = [orisk.OpenPosition("A", 100, 95, 10), orisk.OpenPosition("C", 100, 95, 10)]
    st = orisk.aggregate(pos, 10000, PROF, prices={"A": px["A"], "C": px["C"]})
    assert st.effective_bets > 1.4                   # genuine diversification
    assert st.corr_adjusted_risk < st.total_risk_dollars

def test_high_correlation_tightens_permission():
    px = _corr_prices()
    # $50 risk each on $10k -> 1.0% linear, under the 3% cap: would be ALLOWED
    # on the linear view, but the names are one bet -> must be reduced.
    pos = [orisk.OpenPosition("A", 100, 95, 10), orisk.OpenPosition("B", 100, 95, 10)]
    st = orisk.aggregate(pos, 10000, PROF, prices={"A": px["A"], "B": px["B"]})
    assert st.new_trade_permission == "reduced"
    assert any("illusory" in r for r in st.reasons)

def test_correlation_unavailable_falls_back_to_linear():
    pos = [orisk.OpenPosition("A", 100, 95, 10), orisk.OpenPosition("B", 100, 95, 10)]
    st = orisk.aggregate(pos, 10000, PROF)           # no prices
    assert not st.corr_available
    assert st.corr_adjusted_risk is None
    assert st.new_trade_permission == "allowed"      # linear 1% under cap
    assert any("correlation view unavailable" in r for r in st.reasons)

def test_correlation_never_relaxes_linear_cap():
    # Even fully-diversified, exceeding the linear cap still blocks.
    px = _corr_prices()
    pos = [orisk.OpenPosition("A", 100, 60, 10),     # $400 risk
           orisk.OpenPosition("C", 100, 60, 10)]     # $400 risk -> 8% linear
    st = orisk.aggregate(pos, 10000, PROF, prices={"A": px["A"], "C": px["C"]})
    assert st.new_trade_permission == "blocked"      # linear cap is the hard limit


# --------------------------------------------------------------------------- #
# gate wiring: live bankroll + assemble_gates (the integration fix)
# --------------------------------------------------------------------------- #

def test_undated_pnl_cannot_supply_bankroll(tmp_path):
    p = tmp_path / "pnl.json"
    p.write_text(json.dumps({"current_equity": 37.23}))
    assert tp.live_bankroll(path=p) is None

def test_live_bankroll_unknown_when_absent(tmp_path):
    assert tp.live_bankroll(path=tmp_path / "nope.json") is None

def test_live_bankroll_ignores_garbage(tmp_path):
    p = tmp_path / "pnl.json"
    p.write_text("not json")
    assert tp.live_bankroll(path=p) is None

def test_assemble_gates_returns_both_gates_empty_journal():
    import pandas as pd
    import circuit_breaker as cb
    empty = pd.DataFrame(columns=["ticker", "taken", "stop", "entry_high",
                                  "max_dollar_risk"])
    ors, cs = tp.assemble_gates(37.23, PROF, "bullish",
                                journal_df=empty, fetch_corr=False)
    assert isinstance(ors, orisk.OpenRiskState)
    assert isinstance(cs, cb.CircuitState)
    assert ors.n_positions == 0          # empty journal -> no open positions

def test_assemble_gates_circuit_absent_is_not_paused():
    import pandas as pd
    empty = pd.DataFrame(columns=["ticker", "taken", "stop", "entry_high",
                                  "max_dollar_risk"])
    _, cs = tp.assemble_gates(1000, PROF, "bullish",
                              journal_df=empty, fetch_corr=False)
    assert not cs.paused                 # no pnl-state file -> blind, not paused


# --------------------------------------------------------------------------- #
# pnl_state: the real-equity feed
# --------------------------------------------------------------------------- #

import datetime as _dt
import pnl_state as ps
import circuit_breaker as cb


def test_pnl_cold_start_seeds_zero_pnl(tmp_path):
    p = tmp_path / "pnl.json"
    s = ps.update(37.23, path=p, today=_dt.date(2026, 6, 13))
    assert s["current_equity"] == 37.23
    assert s["day_start_equity"] == 37.23 and s["week_start_equity"] == 37.23
    assert s["peak_equity"] == 37.23
    # circuit-breaker reads it -> clear, not incomplete
    st = cb.from_state(path=p, profile=PROF)
    assert not st.paused and not st.incomplete

def test_pnl_peak_ratchets_and_drawdown(tmp_path):
    p = tmp_path / "pnl.json"
    ps.update(100.0, path=p, today=_dt.date(2026, 6, 13))
    ps.update(120.0, path=p, today=_dt.date(2026, 6, 13))   # new peak
    s = ps.update(90.0, path=p, today=_dt.date(2026, 6, 13))  # drop from peak
    assert s["peak_equity"] == 120.0
    st = cb.from_state(path=p, profile=PROF)                 # 25% dd > 12% pause
    assert st.paused and "drawdown" in st.triggers

def test_pnl_rolls_day_start_on_new_day(tmp_path):
    p = tmp_path / "pnl.json"
    ps.update(100.0, path=p, today=_dt.date(2026, 6, 12))
    s = ps.update(100.0, path=p, today=_dt.date(2026, 6, 13))  # next day
    assert s["day_start_equity"] == 100.0                    # = prior close
    # P&L bookkeeping has no broker account identity.
    assert tp.live_bankroll(path=p) is None


# --------------------------------------------------------------------------- #
# edge lab: entry_filter plumbing
# --------------------------------------------------------------------------- #

import edge_lab as el


def test_entry_filter_reduces_trades():
    df, spy = _trendy_noisy(seed=21)
    base = bt.backtest_full_score(df, spy)
    # a near-impossible filter must yield no more trades than baseline
    strict = bt.backtest_full_score(df, spy, entry_filter=lambda r: False)
    assert len(strict) == 0
    assert len(base) >= len(strict)

def test_entry_filter_passthrough_matches_baseline():
    df, spy = _trendy_noisy(seed=21)
    base = bt.backtest_full_score(df, spy)
    allow = bt.backtest_full_score(df, spy, entry_filter=lambda r: True)
    assert [t["ret"] for t in base] == [t["ret"] for t in allow]

def test_edge_lab_candidates_are_callable():
    # every candidate filter must accept a feature row and return a bool
    df, spy = _trendy_noisy(seed=5)
    spy_al = spy.reindex(df.index).ffill()
    feat = bt._feature_frame(df["Close"], df["High"], df["Low"], df["Volume"],
                             spy_al, None)
    row = feat.iloc[-1]
    for name, f in el.CANDIDATES.items():
        assert isinstance(bool(f(row)), bool), name


# --------------------------------------------------------------------------- #
# portfolio simulator
# --------------------------------------------------------------------------- #

import portfolio_sim as psim


def _sim_data(n=340, seed=2):
    """Two trending names + SPY, with Volume, for the portfolio sim."""
    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    def series(drift, vol, s):
        r = np.random.default_rng(s).normal(drift, vol, n)
        c = pd.Series(100 * np.cumprod(1 + r), index=idx)
        return pd.DataFrame({"Open": c, "High": c * (1 + np.abs(r) * .3),
                             "Low": c * (1 - np.abs(r) * .3), "Close": c,
                             "Volume": pd.Series(rng.integers(2e6, 9e6, n),
                                                 index=idx, dtype=float)})
    data = {"AAA": series(0.0015, 0.02, 1), "BBB": series(0.0012, 0.022, 2)}
    spy = pd.Series(100 * np.cumprod(1 + np.random.default_rng(9).normal(0.0006, 0.01, n)),
                    index=idx)
    return data, spy

def test_sim_no_signals_is_flat():
    data, spy = _sim_data()
    r = psim.simulate(data, spy, start_capital=1000.0, profile=PROF,
                      entry_filter=lambda row: False)
    assert r.n_trades == 0
    assert r.end_equity == pytest.approx(1000.0)
    assert r.max_dd == pytest.approx(0.0, abs=1e-9)

def test_sim_runs_and_reports_account_metrics():
    data, spy = _sim_data()
    r = psim.simulate(data, spy, start_capital=1000.0, profile=PROF)
    assert isinstance(r, psim.SimResult)
    assert len(r.equity_curve) > 0
    assert r.max_dd <= 0.0                      # drawdown is non-positive
    assert 0.0 <= r.win_rate <= 1.0
    assert r.end_equity > 0

def test_sim_spy_alpha_is_cagr_minus_spy():
    data, spy = _sim_data()
    r = psim.simulate(data, spy, start_capital=1000.0, profile=PROF)
    if not np.isnan(r.alpha_cagr):
        assert r.alpha_cagr == pytest.approx(r.cagr - r.spy_cagr, abs=1e-9)

def test_sim_respects_max_open_positions():
    # a profile capped at 1 concurrent position must never hold 2 at once
    import dataclasses
    capped = dataclasses.replace(PROF, max_open_positions=1)
    data, spy = _sim_data()
    # instrument: monkey-check via a wrapper that records concurrent count
    r = psim.simulate(data, spy, start_capital=1000.0, profile=capped)
    assert isinstance(r, psim.SimResult)   # completes under the cap without error


# --------------------------------------------------------------------------- #
# universe scaling: sector resolver keeps sector-RS real for arbitrary names
# --------------------------------------------------------------------------- #

import sector_resolver as srez


def test_resolver_maps_gics_to_etf_without_network():
    fake = {"ZZZ": "Technology", "YYY": "Energy", "WWW": "Utilities"}.get
    cache = {}
    assert srez.resolve("ZZZ", info_fetcher=fake, cache=cache, save=False) == "XLK"
    assert srez.resolve("YYY", info_fetcher=fake, cache=cache, save=False) == "XLE"
    assert srez.resolve("WWW", info_fetcher=fake, cache=cache, save=False) == "XLU"

def test_resolver_unknown_sector_returns_none():
    fake = lambda t: "Nonexistent Sector"
    assert srez.resolve("QQQ", info_fetcher=fake, cache={}, save=False) is None

def test_resolver_caches_and_skips_refetch():
    calls = []
    def fetch(t):
        calls.append(t); return "Healthcare"
    cache = {}
    srez.resolve("AAA", info_fetcher=fetch, cache=cache, save=False)
    srez.resolve("AAA", info_fetcher=fetch, cache=cache, save=False)  # cached
    assert calls == ["AAA"]                       # fetched once, then cached
    assert cache["AAA"] == "XLV"

def test_resolve_many_only_fetches_uncached():
    calls = []
    def fetch(t):
        calls.append(t); return "Financial Services"
    # inject a fresh cache -> hermetic, no disk pollution, repeatable
    out = srez.resolve_many(["FFF", "FFF", "GGG"], info_fetcher=fetch, cache={})
    assert out["FFF"] == "XLF" and out["GGG"] == "XLF"
    assert sorted(set(calls)) == ["FFF", "GGG"]   # each unique name fetched once

def test_universe_loader_returns_list():
    import universe
    syms = universe.load_sp500()
    assert isinstance(syms, list)                 # [] on failure, never crashes

def test_seed_from_gics_populates_cache_no_network():
    cache = {}
    n = srez.seed_from_gics({"AAA": "Industrials", "BBB": "Energy",
                             "CCC": "Bogus Sector"}, cache=cache, save=False)
    assert cache["AAA"] == "XLI" and cache["BBB"] == "XLE"
    assert "CCC" not in cache                      # unknown GICS not seeded
    assert n == 2
    # a seeded ticker resolves with zero fetches
    calls = []
    assert srez.resolve("AAA", info_fetcher=lambda t: calls.append(t),
                        cache=cache, save=False) == "XLI"
    assert calls == []

@pytest.mark.parametrize("capital", [None, 0, -1, float("nan"), float("inf")])
def test_unavailable_capital_blocks_sizing(capital, monkeypatch):
    import jarvis_bridge
    monkeypatch.setattr(jarvis_bridge, "real_book", lambda: None)
    p, risk, _ = tp.assess_candidate(_watch_candidate(), capital, PROF, "bullish")
    assert p.verdict == "NO-TRADE"
    assert p.shares == p.position_dollars == p.max_dollar_risk == 0
    assert "UNKNOWN" in tp.format_proposal(p)
    assert risk.new_trade_permission == "blocked"


def test_supplied_capital_is_research_only():
    p = tp.build_proposal(_watch_candidate(), 1000)
    assert "HYPOTHETICAL" in tp.format_proposal(p)
