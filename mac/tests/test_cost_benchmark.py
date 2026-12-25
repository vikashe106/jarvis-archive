"""Tests for cost_model.py and benchmark_attribution.py. Pure, no network."""

import numpy as np
import pandas as pd
import pytest

import cost_model as cm
import benchmark_attribution as ba


# --- cost_model: liquidity-aware costs --------------------------------------- #
def test_cost_increases_as_adv_falls():
    mega = cm.quote(500e6, 200).round_trip
    liquid = cm.quote(50e6, 80).round_trip
    thin = cm.quote(8e6, 15).round_trip
    vthin = cm.quote(2e6, 6).round_trip
    micro = cm.quote(4e5, 3).round_trip
    assert mega < liquid < thin < vthin < micro     # monotonic in illiquidity


def test_microcap_and_pennystock_rejected():
    assert cm.quote(4e5, 3).reject                  # ADV < $1M
    assert cm.quote(50e6, 0.50).reject              # penny stock (< $1 price)
    assert not cm.quote(50e6, 80).reject            # liquid, normal price -> ok


def test_unknown_adv_is_worst_case_and_rejected():
    q = cm.quote(None, None)
    assert q.reject and q.round_trip == cm.COST_LADDER[-1][1]


def test_pessimistic_never_improves_on_midpoint():
    for adv in [500e6, 50e6, 8e6, 2e6, 4e5]:
        q = cm.quote(adv, 50)
        assert q.pessimistic >= q.round_trip        # pessimistic cost >= mid cost
        assert cm.net_return(0.05, q, "pessimistic") <= cm.net_return(0.05, q, "liquidity")


def test_adv_usd_is_point_in_time():
    idx = pd.bdate_range("2024-01-01", periods=40)
    df = pd.DataFrame({"Close": 10.0, "Volume": 1_000_000.0}, index=idx)
    # as-of the 25th bar, ADV must ignore the future bars
    a = cm.adv_usd(df, as_of=idx[24], window=20)
    assert a == pytest.approx(10.0 * 1_000_000)     # $10M/day
    assert cm.adv_usd(df, as_of=idx[2], window=20) is None   # not enough history


def test_cost_sensitivity_orders_correctly():
    q = cm.quote(2e6, 6)                             # very thin
    s = cm.cost_sensitivity(0.05, q)
    assert s["gross"] > s["net_flat20bp"] > s["net_liquidity"] >= s["net_pessimistic"]


# --- benchmark_attribution: factor / size / beta ----------------------------- #
def test_excess_computed_vs_each_benchmark():
    a = ba.attribute(0.08, {"SPY": 0.02, "QQQ": 0.03, "IWM": 0.06})
    assert a.excess["SPY"] == pytest.approx(0.06)
    assert a.excess["IWM"] == pytest.approx(0.02)


def test_factor_warning_fires_when_smallvalue_excess_collapses():
    # big vs SPY, tiny vs IWN -> the edge is small-cap/value beta
    a = ba.attribute(0.08, {"SPY": 0.02, "IWN": 0.075})
    assert a.factor_warning is not None and "FACTOR EXPOSURE" in a.factor_warning


def test_factor_warning_fires_when_negative_vs_smallvalue():
    a = ba.attribute(0.05, {"SPY": 0.02, "IWN": 0.06})   # negative vs small-value
    assert a.factor_warning is not None and "NEGATIVE" in a.factor_warning


def test_no_factor_warning_when_alpha_survives_smallvalue():
    a = ba.attribute(0.10, {"SPY": 0.02, "IWN": 0.03})   # strong vs both
    assert a.factor_warning is None


def test_beta_adjusted_alpha_strips_market_move():
    # asset +8%, SPY +4%, beta 1.5 -> alpha = 0.08 - 1.5*0.04 = 0.02
    assert ba.beta_adjusted_alpha(0.08, 0.04, 1.5) == pytest.approx(0.02)
    assert ba.beta_adjusted_alpha(0.08, 0.04, None) is None   # no beta -> no fake


def test_estimate_beta_point_in_time_and_directional():
    idx = pd.bdate_range("2023-01-01", periods=200)
    rng = np.random.default_rng(0)
    mkt_ret = rng.normal(0, 0.01, len(idx))
    asset_ret = 1.5 * mkt_ret + rng.normal(0, 0.002, len(idx))   # true beta ~1.5
    mkt = pd.Series(100 * np.cumprod(1 + mkt_ret), index=idx)
    asset = pd.Series(100 * np.cumprod(1 + asset_ret), index=idx)
    b = ba.estimate_beta(asset, mkt, as_of=idx[-1], window=150)
    assert b is not None and 1.2 < b < 1.8          # recovers ~1.5
    assert ba.estimate_beta(asset, mkt, as_of=idx[20]) is None   # too little history


def test_suitability_flags_smallcap_benchmark():
    assert "NOT SPY" in ba.suitability_label(1.2e9, None)        # small-cap
    assert "SPY/QQQ are reasonable" in ba.suitability_label(50e9, None)  # large-cap


def test_aggregate_factor_verdict_reports_flag_share():
    attrs = [ba.attribute(0.08, {"SPY": 0.02, "IWN": 0.075}),   # flagged
             ba.attribute(0.10, {"SPY": 0.02, "IWN": 0.03})]    # clean
    v = ba.aggregate_factor_verdict(attrs)
    assert v["n"] == 2 and v["pct_flagged_factor"] == pytest.approx(0.5)
    assert v["SPY"] == pytest.approx((0.06 + 0.08) / 2)