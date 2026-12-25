"""Tests for the daily-decision stack: research_governance, core_overlay_sim,
daily_state, terminal. Pure, no network."""

import numpy as np
import pandas as pd
import pytest

import research_governance as rg
import core_overlay_sim as co
import daily_state as ds
import terminal as tm


# --- research governance ----------------------------------------------------- #
def _good_spec(version="v1"):
    return rg.SignalSpec("s", "h", "r", "u", "IWN", "liq", "10d", "alpha", "none", version)


def _passing_result():
    return rg.SignalResult(
        n=400, n_clusters=20, p_value=0.01, ci_low=0.005, after_cost_alpha=0.02,
        beats_correct_benchmark=True, both_halves_positive=True,
        survives_liquidity_cost=True, survives_pessimistic_unpriceable=True,
        survives_multiple_testing=True, unpriceable_gap=0.05,
        effect_worth_after_tax=True)


def test_governance_adopts_when_all_criteria_met():
    v = rg.evaluate(_good_spec(), _passing_result())
    assert v.status == "adopted" and v.can_adopt and not v.kill_reasons


def test_governance_cannot_adopt_without_model_version():
    v = rg.evaluate(_good_spec(version=""), _passing_result())
    assert not v.can_adopt and v.status != "adopted"
    assert any("model_version" in f for f in v.adoption_failures)


def test_governance_rejects_on_kill_criteria():
    r = _passing_result()
    r.n_clusters = 3                      # < MIN_CLUSTERS
    r.survives_liquidity_cost = False     # kill
    r.after_cost_alpha = -0.01            # no redeeming merit
    r.both_halves_positive = False
    r.beats_correct_benchmark = False
    v = rg.evaluate(_good_spec(), r)
    assert v.status == "rejected" and not v.can_adopt
    assert any("liquidity" in k for k in v.kill_reasons)


def test_governance_insider_real_case_is_watchlist_not_adopted():
    spec, res = rg.insider_spec_result()
    v = rg.evaluate(spec, res)
    assert v.status == "watchlist"        # real info, but killed by liquidity + gap
    assert not v.can_adopt
    assert any("liquidity" in k for k in v.kill_reasons)
    assert any("unpriceable" in k for k in v.kill_reasons)
    assert v.redeeming                    # survives the correct benchmark


# --- core overlay sim -------------------------------------------------------- #
def test_metrics_basic():
    r = pd.Series([0.01, -0.005, 0.008, 0.0, 0.012] * 10)
    m = co.metrics(r)
    assert m["n"] == 50 and np.isfinite(m["sharpe"]) and m["max_dd"] <= 0


def test_blend_weights_correctly():
    idx = pd.bdate_range("2020-01-01", periods=10)
    core = pd.Series(0.01, index=idx)
    active = pd.Series(0.03, index=idx)
    b = co.blend(core, active, 0.25)
    assert b.iloc[0] == pytest.approx(0.25 * 0.03 + 0.75 * 0.01)   # 0.015


def test_recommend_zero_when_active_is_worse():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2019-01-01", periods=800)
    core = pd.Series(rng.normal(0.0005, 0.01, len(idx)), index=idx)
    active = pd.Series(rng.normal(-0.0002, 0.025, len(idx)), index=idx)   # strictly worse
    rec = co.recommend(co.compare(core, active))
    assert rec["recommended_active_weight"] == 0.0


# --- daily state ------------------------------------------------------------- #
def test_build_state_computes_weights_and_totals():
    accts = [{"id": "A", "equity": 1000.0, "cash": 200.0}]
    poss = [{"ticker": "qqq", "shares": 2, "price": 300, "account": "A", "cost_basis": 250},
            {"ticker": "sgov", "shares": 2, "price": 100, "account": "A"}]
    s = ds.build_state(accts, poss)
    assert s.total_equity == 1000.0 and s.total_cash == 200.0
    qqq = next(p for p in s.positions if p.ticker == "QQQ")
    assert qqq.value == 600.0 and qqq.weight == pytest.approx(0.6)
    assert qqq.unrealized_pct == pytest.approx(0.2)        # 300/250-1
    assert s.invested_pct == pytest.approx(0.8)
    assert any("cost basis missing" in n for n in s.notes)  # SGOV had none


# --- terminal: sizing + drift + memo ----------------------------------------- #
def test_risk_budget_respects_caps():
    # huge ATR-implied size would blow past the cap -> must be capped
    rb = tm.risk_budget(1000, 10, 0.05, risk_per_trade=0.0075, max_position_pct=0.15)
    assert rb.position_pct <= 0.15 + 1e-9
    assert rb.capped_by in ("max_position", "sleeve ceiling", "25% hard cap")


def test_risk_budget_never_exceeds_hard_25pct():
    rb = tm.risk_budget(1000, 10, 0.01, risk_per_trade=0.05, max_position_pct=0.50)
    assert rb.position_pct <= tm.HARD_SINGLE_CAP + 1e-9


def test_risk_budget_zero_on_bad_inputs():
    assert tm.risk_budget(1000, 0, 2.0).shares == 0


def test_drift_report_flags_beyond_band():
    d = tm.drift_report({"QQQ": 0.35, "SGOV": 0.15}, {"QQQ": 0.25, "SGOV": 0.15})
    qqq = next(x for x in d if x["ticker"] == "QQQ")
    sgov = next(x for x in d if x["ticker"] == "SGOV")
    assert qqq["action"] == "REBALANCE" and qqq["side"] == "trim"   # 10pp over
    assert sgov["action"] == "hold"                                  # on target


def test_build_memo_hold_vs_rebalance_and_caveat():
    drift_hold = tm.drift_report({"QQQ": 0.25}, {"QQQ": 0.25})
    memo = tm.build_memo(state_line="x", regime="bullish", regime_ok=True,
                         risk_line="clear", drift=drift_hold, adopted_signals=[])
    assert "HOLD" in memo and "no validated entry alpha" in memo
    assert "NONE" in memo                       # no adopted signals


def test_memo_blocks_entry_when_risk_off():
    rb = tm.risk_budget(1000, 50, 2.0)
    named = {"ticker": "NVDA", "verdict": "WATCH", "context": "", "budget": rb}
    memo = tm.build_memo(state_line="x", regime="bearish", regime_ok=False,
                         risk_line="clear", drift=[], adopted_signals=[], named=named)
    assert "RISK-OFF" in memo and "no new entry" in memo


# --- safety: the new stack introduces no autonomous execution ---------------- #
def test_no_execution_calls_in_stack():
    import inspect
    for mod in (rg, co, ds, tm):
        src = inspect.getsource(mod)
        assert "place_equity_order" not in src and "place_option_order" not in src
        assert "sandbox_executor" not in src     # no execution wiring in the decision layer

# --- performance decomposition ----------------------------------------------- #
def test_decomposition_components_sum_to_gap():
    import performance_decomposition as pd_
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(2)
    spy = pd.Series(rng.normal(0.0005, 0.01, len(idx)), index=idx)
    exposure = pd.Series(0.12, index=idx)
    active = exposure * (spy + rng.normal(0, 0.003, len(idx)))
    d = pd_.decompose(active, spy, exposure)
    s = d["cash_drag_daily"] + d["selection_daily"] + d["cost_drag_daily"]
    assert abs(s - d["gap_daily"]) < 1e-12          # exact additive identity
    assert d["avg_exposure"] == pytest.approx(0.12)


def test_decomposition_cost_drag_split_out():
    import performance_decomposition as pd_
    idx = pd.bdate_range("2020-01-01", periods=100)
    spy = pd.Series(0.001, index=idx)
    exposure = pd.Series(0.5, index=idx)
    gross = pd.Series(0.001, index=idx)
    net = gross - 0.0001                              # 1bp/day cost
    d = pd_.decompose(net, spy, exposure, gross_active_daily=gross)
    assert d["cost_drag_daily"] == pytest.approx(0.0001)
    s = d["cash_drag_daily"] + d["selection_daily"] + d["cost_drag_daily"]
    assert abs(s - d["gap_daily"]) < 1e-12


# --- terminal: sector concentration + live-path helpers ---------------------- #
def test_sector_concentration_flags_over_threshold():
    pos = [{"ticker": "MRVL", "value": 19.3}, {"ticker": "LRCX", "value": 13.0},
           {"ticker": "FTNT", "value": 7.5}]
    sect = {"MRVL": "semis", "LRCX": "semis", "FTNT": "cyber"}
    c = tm.sector_concentration(pos, lambda t: sect.get(t), threshold=0.40)
    assert c["weights"]["semis"] == pytest.approx((19.3 + 13.0) / 39.8, abs=1e-3)
    assert any("semis" in f for f in c["flags"])          # 81% > 40% -> flagged


def test_build_memo_renders_core_line():
    memo = tm.build_memo(state_line="x", regime="bullish", regime_ok=True,
                         risk_line="clear", drift=[], adopted_signals=[],
                         core_line="  CORE (VOO): 78.0% of account (target 80%)")
    assert "CORE / SATELLITE" in memo and "VOO" in memo


def test_build_memo_omits_core_section_when_absent():
    memo = tm.build_memo(state_line="x", regime="bullish", regime_ok=True,
                         risk_line="clear", drift=[], adopted_signals=[])
    assert "CORE / SATELLITE" not in memo


def test_build_memo_renders_flags_and_holds():
    memo = tm.build_memo(state_line="x", regime="bullish", regime_ok=True,
                         risk_line="clear", drift=[], adopted_signals=[],
                         flags=["sector concentration: semis is 81% of equity"],
                         holds=[{"ticker": "MRVL", "weight": 0.49, "unreal": "+7%",
                                 "note": "hold"}])
    assert "RISK FLAGS" in memo and "semis is 81%" in memo
    assert "HOLDINGS REVIEW" in memo and "MRVL" in memo
