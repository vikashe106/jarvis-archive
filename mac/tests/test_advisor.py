"""
Focused tests for the new Investment Advisor logic. No network calls — every
test uses synthetic inputs so it runs deterministically and fast.

Run from mac/ with python3 -m pytest tests/ -q
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

# Avoid shadowing the worktree modules with older scripts in the home directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import investing_config as cfg
import regime
import tax_lots as tl
import stress_test as st


# --------------------------------------------------------------------------- #
# Config validation + safety invariants
# --------------------------------------------------------------------------- #

def test_config_internally_consistent():
    assert cfg.validate_config() == []

def test_weights_sum_to_one():
    for acct in (cfg.TAXABLE, cfg.ROTH):
        assert abs(sum(acct.targets.values()) - 1.0) < 1e-9

def test_only_sandbox_can_execute():
    # SAFETY: no main account may ever be executable.
    for acct in cfg.ACCOUNTS.values():
        if acct.can_execute:
            assert acct.name == "agentic_sandbox"
    assert cfg.TAXABLE.can_execute is False
    assert cfg.ROTH.can_execute is False

def test_caps_respected_except_exempt():
    for acct in (cfg.TAXABLE, cfg.ROTH):
        for tkr, w in acct.targets.items():
            if tkr not in cfg.CAP_EXEMPT:
                assert w <= acct.max_weight + 1e-9

def test_validate_catches_bad_weights(monkeypatch):
    bad = cfg.Account("x", "t", {"AAA": 0.9, "BBB": 0.5})
    monkeypatch.setitem(cfg.ACCOUNTS, "x", bad)
    problems = cfg.validate_config()
    assert any("sum to" in p for p in problems)


# --------------------------------------------------------------------------- #
# Regime overlay guardrails
# --------------------------------------------------------------------------- #

def _sig(vix, trend, curve):
    return regime.RegimeSignals(vix=vix, trend_score=trend,
                                curve_spread_pp=curve, momentum_3m={})

def test_low_confidence_forces_no_change():
    # Mixed signal -> confidence below min -> strategic unchanged.
    res = regime.recommend(cfg.TAXABLE.targets, _sig(20, 2, 0.5))
    assert res.action == "no change"
    assert res.tilted_weights == res.strategic_weights

def test_tilt_respects_max_deviation():
    res = regime.recommend(cfg.TAXABLE.targets, _sig(30, 1, -0.3))
    for t in res.strategic_weights:
        dev = abs(res.tilted_weights[t] - res.strategic_weights[t])
        assert dev <= cfg.REGIME.max_deviation_pp + 1e-9

def test_tilt_respects_turnover_cap():
    res = regime.recommend(cfg.TAXABLE.targets, _sig(30, 1, -0.3))
    assert res.turnover <= cfg.REGIME.max_turnover + 1e-9

def test_tilted_weights_sum_to_one():
    res = regime.recommend(cfg.TAXABLE.targets, _sig(30, 1, -0.3))
    assert abs(sum(res.tilted_weights.values()) - 1.0) < 1e-9

def test_risk_off_increases_cash():
    res = regime.recommend(cfg.TAXABLE.targets, _sig(30, 1, -0.3))
    assert res.tilted_weights["SGOV"] > res.strategic_weights["SGOV"]


# --------------------------------------------------------------------------- #
# Tax lots — edge cases + correctness
# --------------------------------------------------------------------------- #

def test_load_lots_skips_invalid_rows(tmp_path):
    p = tmp_path / "lots.csv"
    p.write_text(
        "account,ticker,purchase_date,shares,cost_basis_per_share\n"
        "taxable,QQQ,2026-01-01,0.01,600\n"        # valid
        "taxable,,2026-01-01,0.01,600\n"            # blank ticker
        "taxable,XLE,2026-01-01,-1,60\n"            # negative shares
        "taxable,VTV,not-a-date,0.01,200\n"         # bad date
        "taxable,SGOV,2099-01-01,0.01,100\n"        # future date
    )
    lots, issues = tl.load_lots(p)
    assert len(lots) == 1
    assert lots.iloc[0]["ticker"] == "QQQ"
    assert len(issues) == 4

def test_load_lots_missing_columns(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("account,ticker\ntaxable,QQQ\n")
    with pytest.raises(ValueError):
        tl.load_lots(p)

def test_term_classification():
    lots = pd.DataFrame([
        {"account": "t", "ticker": "QQQ",
         "purchase_date": date.today() - timedelta(days=400),
         "shares": 1.0, "cost_basis_per_share": 100.0},
        {"account": "t", "ticker": "XLE",
         "purchase_date": date.today() - timedelta(days=100),
         "shares": 1.0, "cost_basis_per_share": 100.0},
    ])
    df = tl.enrich(lots, prices={"QQQ": 120.0, "XLE": 90.0})
    by = df.set_index("ticker")
    assert by.loc["QQQ", "term"] == "long"
    assert by.loc["XLE", "term"] == "short"

def test_tlh_and_wash_sale_flags():
    lots = pd.DataFrame([{
        "account": "t", "ticker": "XLE",
        "purchase_date": date.today() - timedelta(days=5),
        "shares": 1.0, "cost_basis_per_share": 100.0}])
    df = tl.flag_lots(tl.enrich(lots, prices={"XLE": 90.0}))
    assert df.iloc[0]["flag"] == "tlh_candidate"
    assert "wash-sale" in df.iloc[0]["wash_sale_risk"]

def test_long_term_loss_no_wash_window():
    lots = pd.DataFrame([{
        "account": "t", "ticker": "VTV",
        "purchase_date": date.today() - timedelta(days=400),
        "shares": 1.0, "cost_basis_per_share": 100.0}])
    df = tl.flag_lots(tl.enrich(lots, prices={"VTV": 90.0}))
    assert df.iloc[0]["flag"] == "tlh_candidate"
    assert df.iloc[0]["wash_sale_risk"] == ""  # purchase >30d ago

def test_empty_lots_no_crash():
    df = tl.flag_lots(tl.enrich(pd.DataFrame(columns=tl.LOT_COLUMNS)))
    assert tl.report(df).strip().startswith("No valid lots")


# --------------------------------------------------------------------------- #
# Stress-test proxy mapping honesty
# --------------------------------------------------------------------------- #

def test_proxy_substitution_labeled():
    proxied, notes = st.resolve_universe(cfg.TAXABLE.targets)
    # SGOV must be replaced by BIL and labeled.
    assert "SGOV" not in proxied
    assert "BIL" in proxied
    assert "BIL" in notes and "SGOV" in notes["BIL"]

def test_proxy_preserves_total_weight():
    proxied, _ = st.resolve_universe(cfg.TAXABLE.targets)
    assert abs(sum(proxied.values()) - 1.0) < 1e-9

def test_non_proxied_tickers_unchanged():
    proxied, _ = st.resolve_universe(cfg.TAXABLE.targets)
    for t in ("QQQ", "VTV", "VBR", "XLE"):
        assert proxied[t] == cfg.TAXABLE.targets[t]


# --------------------------------------------------------------------------- #
# Risk profiles
# --------------------------------------------------------------------------- #

def test_profiles_validate():
    assert cfg.validate_profiles() == []

def test_main_profiles_respect_25pct_stock_cap():
    for key, p in cfg.PROFILES.items():
        if p.main_account_eligible:
            assert p.max_stock_weight <= cfg.MAX_WEIGHT + 1e-9, key

def test_aggressive_more_aggressive_than_balanced():
    bal, agg = cfg.PROFILES["balanced"], cfg.PROFILES["aggressive_growth"]
    assert agg.target_vol_high > bal.target_vol_high
    assert agg.max_speculative_weight > bal.max_speculative_weight
    assert agg.cash_floor <= bal.cash_floor
    assert agg.max_drawdown_warn < bal.max_drawdown_warn  # deeper tolerance

def test_sandbox_isolated_from_main():
    sb = cfg.PROFILES["speculative_sandbox"]
    assert sb.main_account_eligible is False

def test_ladder_monotonic_detects_break(monkeypatch):
    broken = cfg.PROFILES["aggressive"].__class__(
        **{**cfg.PROFILES["aggressive"].__dict__, "target_vol_high": 0.01})
    monkeypatch.setitem(cfg.PROFILES, "aggressive", broken)
    assert any("ladder" in p for p in cfg.validate_profiles())


# --------------------------------------------------------------------------- #
# Aggressive Growth allocator (no network — cap logic only)
# --------------------------------------------------------------------------- #

import aggressive_growth as ag

def test_aggressive_target_respects_caps():
    prof = cfg.PROFILES["aggressive_growth"]
    assert ag.check_caps(ag.AGGRESSIVE_GROWTH_TARGET, prof) == []

def test_aggressive_target_sums_to_one():
    assert abs(sum(ag.AGGRESSIVE_GROWTH_TARGET.values()) - 1.0) < 1e-9

def test_check_caps_flags_speculative_breach():
    prof = cfg.PROFILES["aggressive_growth"]
    bad = dict(ag.AGGRESSIVE_GROWTH_TARGET)
    bad["SMH"] = 0.30          # spec sleeve > 20% cap
    bad["SGOV"] = 0.10 - 0.20  # keep sum ~1 (negative ok for test of spec rule)
    bad["SGOV"] = max(bad["SGOV"], 0.0)
    issues = ag.check_caps(bad, prof)
    assert any("speculative" in i for i in issues)

def test_check_caps_flags_cash_below_floor():
    prof = cfg.PROFILES["aggressive_growth"]
    bad = dict(ag.AGGRESSIVE_GROWTH_TARGET)
    bad["SGOV"] = 0.0          # below 5% floor
    bad["VTV"] = bad["VTV"] + 0.10
    issues = ag.check_caps(bad, prof)
    assert any("cash" in i and "floor" in i for i in issues)


# --------------------------------------------------------------------------- #
# Sandbox sizing (regime-aware, isolated)
# --------------------------------------------------------------------------- #

import sandbox_risk as sb

def test_sandbox_high_vix_halves_size():
    calm = sb.size_position(20.0, 14, 4, "risk-on")
    stressed = sb.size_position(20.0, 28, 1, "risk-off")
    assert stressed.regime_factor < calm.regime_factor
    assert stressed.max_position_dollars <= calm.max_position_dollars / 1.5

def test_sandbox_never_full_when_risk_off():
    s = sb.size_position(20.0, 30, 1, "recession-risk / risk-off")
    assert s.regime_factor <= 0.5


# --------------------------------------------------------------------------- #
# Regime profile-awareness
# --------------------------------------------------------------------------- #

def test_regime_deviation_scales_with_profile():
    s = regime.RegimeSignals(vix=30, trend_score=1, curve_spread_pp=-0.3, momentum_3m={})
    cons = regime.recommend(cfg.TAXABLE.targets, s, profile=cfg.PROFILES["conservative"])
    aggr = regime.recommend(cfg.TAXABLE.targets, s, profile=cfg.PROFILES["aggressive_growth"])
    dev_c = max(abs(cons.tilted_weights[t]-cons.strategic_weights[t]) for t in cons.strategic_weights)
    dev_a = max(abs(aggr.tilted_weights[t]-aggr.strategic_weights[t]) for t in aggr.strategic_weights)
    assert dev_c <= cfg.PROFILES["conservative"].max_regime_deviation_pp + 1e-9
    assert dev_a <= cfg.PROFILES["aggressive_growth"].max_regime_deviation_pp + 1e-9
    assert dev_a > dev_c

def test_regime_gate_disallowed_holds_strategic():
    no_tilt = cfg.PROFILES["balanced"].__class__(
        **{**cfg.PROFILES["balanced"].__dict__, "allow_regime_tilts": False})
    s = regime.RegimeSignals(vix=30, trend_score=1, curve_spread_pp=-0.3, momentum_3m={})
    r = regime.recommend(cfg.TAXABLE.targets, s, profile=no_tilt)
    assert r.action == "no change"
    assert r.tilted_weights == r.strategic_weights


# --------------------------------------------------------------------------- #
# Fundamentals: unavailable handling + cache (no network)
# --------------------------------------------------------------------------- #

import fundamentals as fund

def test_etf_profile_unavailable_no_crash():
    assert fund._parse("XYZ", {}).status == "unavailable"
    assert fund._parse("XYZ", {"Note": "limit"}).status == "rate_limited"
    assert fund._parse("XYZ", {"Information": "limit"}).status == "rate_limited"

def test_fundamentals_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(fund, "CACHE_DIR", tmp_path)
    fund._write_cache("QQQ", {"net_expense_ratio": "0.0018"})
    assert fund._read_cache("QQQ") is not None

def test_cache_prevents_network_call(tmp_path, monkeypatch):
    monkeypatch.setattr(fund, "CACHE_DIR", tmp_path)
    fund._write_cache("QQQ", {"net_expense_ratio": "0.0018", "holdings": [],
                              "sectors": []})
    def _boom(*a, **k):
        raise AssertionError("network called despite fresh cache")
    monkeypatch.setattr(fund, "_fetch_raw", _boom)
    out = fund.get_etf_fundamentals(["QQQ"])
    assert out["QQQ"].status == "ok"


# --------------------------------------------------------------------------- #
# Tax lots: cost-basis-missing
# --------------------------------------------------------------------------- #

def test_missing_cost_basis_kept_and_flagged(tmp_path):
    p = tmp_path / "lots.csv"
    p.write_text(
        "account,ticker,purchase_date,shares,cost_basis_per_share\n"
        "taxable,QQQ,2026-01-01,0.01,\n")    # blank cost basis
    lots, issues = tl.load_lots(p)
    assert len(lots) == 1                     # kept, not dropped
    df = tl.flag_lots(tl.enrich(lots, prices={"QQQ": 693.0}))
    assert df.iloc[0]["flag"] == "cost_basis_missing"
