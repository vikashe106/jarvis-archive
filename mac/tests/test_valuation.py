"""Tests for valuation.py (fundamentals parsing) and dcf.py (DCF math).
Pure/injected — no network."""

import pandas as pd
import pytest

import valuation as val
import dcf


# --- DCF pure math ----------------------------------------------------------- #
def test_dcf_positive_and_reasonable():
    v = dcf.dcf_value(fcf_base=100.0, growth=0.10, discount=0.10, years=10,
                      terminal_growth=0.025, net_debt=0.0, shares=1.0)
    assert v["intrinsic_per_share"] > 0
    assert v["enterprise_value"] == pytest.approx(
        v["pv_explicit"] + v["pv_terminal"])


def test_dcf_growth_monotonic():
    lo = dcf.dcf_value(100, 0.05, 0.10, shares=1)["intrinsic_per_share"]
    hi = dcf.dcf_value(100, 0.15, 0.10, shares=1)["intrinsic_per_share"]
    assert hi > lo


def test_dcf_discount_monotonic():
    cheap = dcf.dcf_value(100, 0.10, 0.08, shares=1)["intrinsic_per_share"]
    dear = dcf.dcf_value(100, 0.10, 0.12, shares=1)["intrinsic_per_share"]
    assert cheap > dear            # higher discount -> lower value


def test_dcf_net_debt_reduces_value():
    base = dcf.dcf_value(100, 0.10, 0.10, shares=10, net_debt=0)["intrinsic_per_share"]
    debt = dcf.dcf_value(100, 0.10, 0.10, shares=10, net_debt=500)["intrinsic_per_share"]
    cash = dcf.dcf_value(100, 0.10, 0.10, shares=10, net_debt=-500)["intrinsic_per_share"]
    assert cash > base > debt


def test_dcf_negative_fcf_refuses():
    with pytest.raises(ValueError):
        dcf.dcf_value(-50, 0.10, 0.10, shares=1)
    with pytest.raises(ValueError):
        dcf.dcf_value(0, 0.10, 0.10, shares=1)


def test_dcf_discount_guarded_above_terminal():
    # discount <= terminal would diverge; the model bumps it and stays finite
    v = dcf.dcf_value(100, 0.05, 0.02, terminal_growth=0.025, shares=1)
    assert v["intrinsic_per_share"] > 0 and v["intrinsic_per_share"] < 1e9


def test_capm_discount():
    assert dcf.capm_discount(1.0, 0.04, 0.05) == pytest.approx(0.09)
    assert dcf.capm_discount(None, 0.04, 0.05) == pytest.approx(0.09)   # beta->1
    assert dcf.capm_discount(2.0, 0.04, 0.05) == pytest.approx(0.14)


def test_run_dcf_refuses_negative_fcf():
    f = val.Fundamentals(ticker="X", price=100, market_cap=1e9, trailing_pe=None,
                         forward_pe=None, peg=None, pb=None, profit_margin=None,
                         operating_margin=None, roe=None, revenue_growth=None,
                         earnings_growth=None, beta=1.0, fcf=-5e8, operating_cf=None,
                         total_debt=0, total_cash=0, shares=1e7, target_mean=None,
                         target_high=None, target_low=None, recommendation=None,
                         eps_up_30d=None, eps_down_30d=None, ltg=None, fwd1y_growth=None)
    r = dcf.run_dcf("X", f=f)
    assert isinstance(r, str) and "not applicable" in r.lower()


# --- fundamentals parsing (injected) ----------------------------------------- #
def _info():
    return {"currentPrice": 200.0, "marketCap": 3e12, "trailingPE": 30.0,
            "forwardPE": 25.0, "pegRatio": 1.8, "priceToBook": 40.0,
            "profitMargins": 0.27, "operatingMargins": 0.32, "returnOnEquity": 1.4,
            "revenueGrowth": 0.16, "earningsGrowth": 0.22, "beta": 1.1,
            "freeCashflow": 1.0e11, "operatingCashflow": 1.4e11,
            "totalDebt": 8e10, "totalCash": 6e10, "sharesOutstanding": 1.5e10,
            "targetMeanPrice": 230.0, "targetHighPrice": 300.0,
            "targetLowPrice": 180.0, "recommendationKey": "buy"}


def _growth():
    return pd.DataFrame({"stockTrend": [0.096, 0.12]}, index=["+1y", "LTG"])


def _revisions():
    return pd.DataFrame({"upLast30days": [35], "downLast30days": [2]}, index=["0y"])


def test_fetch_fundamentals_parses_injected():
    f = val.fetch_fundamentals("AAPL", info=_info(), growth_df=_growth(),
                               revisions_df=_revisions())
    assert f.price == 200.0 and f.forward_pe == 25.0 and f.peg == 1.8
    assert f.eps_up_30d == 35 and f.eps_down_30d == 2
    assert f.ltg == pytest.approx(0.12) and f.fwd1y_growth == pytest.approx(0.096)


def test_fetch_fundamentals_handles_missing():
    f = val.fetch_fundamentals("X", info={"currentPrice": 50.0})
    assert f.price == 50.0 and f.peg is None and f.eps_up_30d is None


def test_assess_flags_revisions_and_quality():
    f = val.fetch_fundamentals("AAPL", info=_info(), growth_df=_growth(),
                               revisions_df=_revisions())
    flags = " ".join(val.assess(f))
    assert "revision" in flags.lower()        # the factor-backed line present
    assert "ROE" in flags                       # ROE 1.4 > 0.20 -> quality flag
    assert "net debt" in flags or "net cash" in flags


def test_assess_negative_fcf_warns():
    f = val.fetch_fundamentals("X", info={"freeCashflow": -1e8, "marketCap": 1e9})
    assert any("DCF not meaningful" in x for x in val.assess(f))


def test_run_dcf_end_to_end_injected():
    f = val.fetch_fundamentals("AAPL", info=_info(), growth_df=_growth(),
                               revisions_df=_revisions())
    r = dcf.run_dcf("AAPL", f=f, rf=0.04)      # rf fixed -> no network
    assert isinstance(r, dcf.DCFResult)
    assert r.intrinsic_per_share > 0
    assert r.assumptions["growth_src"].startswith("analyst LTG")
