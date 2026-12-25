"""DCF, reverse DCF, TTM and comps from synthetic filings with hand-computed answers."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.research import dcf
from jarvis.research.fundamentals import CompanyFacts, XbrlFact

D = dt.date


def fact(concept, value, end, *, start=None, unit="USD", form="10-K", filed=None, acc="A-1"):
    return XbrlFact(concept, unit, value, end, filed or end + dt.timedelta(days=40), form, acc,
                    period_start=start)


def company(*facts):
    return CompanyFacts("1", list(facts), name="TEST CO")


# --- the model ----------------------------------------------------------------


def test_one_year_no_growth_is_a_hand_computable_perpetuity():
    # years=1: FCF grows once at g, then Gordon terminal at 2.5%.
    v = dcf.dcf_value(100.0, 0.0, 0.10, years=1, terminal_growth=0.025, net_debt=0, shares=1)
    fcf1 = 100.0
    terminal = fcf1 * 1.025 / (0.10 - 0.025)
    assert v == pytest.approx((fcf1 + terminal) / 1.10)


def test_net_debt_and_shares_scale_the_equity_value():
    ev = dcf.dcf_value(100.0, 0.05, 0.10, net_debt=0, shares=1)
    assert dcf.dcf_value(100.0, 0.05, 0.10, net_debt=200, shares=4) == pytest.approx((ev - 200) / 4)


@pytest.mark.parametrize("fcf", [0.0, -5.0])
def test_non_positive_fcf_refuses(fcf):
    with pytest.raises(ValueError):
        dcf.dcf_value(fcf, 0.05, 0.10)


def test_discount_must_exceed_terminal_growth():
    with pytest.raises(ValueError):
        dcf.dcf_value(100.0, 0.05, 0.02)


def test_reverse_dcf_recovers_the_growth_that_made_the_price():
    price = dcf.dcf_value(50.0, 0.12, 0.09, net_debt=100, shares=10)
    g = dcf.implied_growth(price, 50.0, 0.09, net_debt=100, shares=10)
    assert g == pytest.approx(0.12, abs=1e-6)


def test_reverse_dcf_returns_none_outside_the_range_instead_of_clamping():
    assert dcf.implied_growth(1e12, 1.0, 0.09, net_debt=0, shares=1) is None


def test_grid_is_monotone_in_both_assumptions():
    _, _, cells = dcf.sensitivity_grid(100.0, 0.05, 0.10, net_debt=0, shares=1)
    arr = np.array(cells, dtype=float)
    assert (np.diff(arr, axis=0) > 0).all()  # more growth, more value
    assert (np.diff(arr, axis=1) < 0).all()  # higher discount, less value


# --- TTM from filings ---------------------------------------------------------

FY = (D(2025, 1, 1), D(2025, 12, 31))
REV = "us-gaap:Revenues"


def test_ttm_rolls_the_year_forward_with_year_to_date():
    facts = [
        fact(REV, 1000.0, FY[1], start=FY[0]),
        fact(REV, 800.0, D(2026, 9, 30), start=D(2026, 1, 1), form="10-Q"),
        fact(REV, 700.0, D(2025, 9, 30), start=D(2025, 1, 1), form="10-Q"),
    ]
    s = dcf.ttm(company(*facts), (REV,))
    assert s.value == pytest.approx(1100.0)  # 1000 + 800 - 700
    assert s.source.startswith("TTM to 2026-09-30")
    assert dcf.latest_period_end(s) == D(2026, 9, 30)


def test_ttm_falls_back_to_the_year_and_says_so():
    s = dcf.ttm(company(fact(REV, 1000.0, FY[1], start=FY[0])), (REV,))
    assert s.value == 1000.0 and s.source.startswith("FY to 2025-12-31")


def test_ttm_takes_the_concept_reaching_the_latest_period():
    old = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
    facts = [
        fact(old, 900.0, FY[1], start=FY[0]),
        fact(old, 200.0, D(2026, 3, 31), start=D(2026, 1, 1), form="10-Q"),
        fact(old, 180.0, D(2025, 3, 31), start=D(2025, 1, 1), form="10-Q"),
        fact(REV, 1000.0, FY[1], start=FY[0]),
        fact(REV, 800.0, D(2026, 9, 30), start=D(2026, 1, 1), form="10-Q"),
        fact(REV, 700.0, D(2025, 9, 30), start=D(2025, 1, 1), form="10-Q"),
    ]
    s = dcf.ttm(company(*facts), (old, REV))
    assert s.value == pytest.approx(1100.0) and REV in s.source


def test_ttm_unknown_when_nothing_filed():
    assert not dcf.ttm(company(), (REV,)).known


# --- balance sheet ------------------------------------------------------------

BS = D(2026, 9, 30)


def bs(concept, value, end=BS, form="10-Q", filed=None):
    return fact(concept, value, end, form=form, filed=filed)


def test_debt_and_cash_use_one_balance_sheet_date_only():
    facts = [
        bs("us-gaap:Assets", 1e4),
        # A total last tagged on an older balance sheet must not be used...
        bs("us-gaap:LongTermDebt", 49.0, end=D(2025, 12, 31), form="10-K"),
        # ...the parts on the current one are.
        bs("us-gaap:LongTermDebtNoncurrent", 125.0),
        bs("us-gaap:LongTermDebtCurrent", 1.0),
        bs("us-gaap:CashAndCashEquivalentsAtCarryingValue", 50.0),
        bs("us-gaap:DebtSecuritiesCurrent", 30.0),
    ]
    debt, cash, date = dcf.debt_and_cash(company(*facts), "USD")
    assert date == BS
    assert debt.value == pytest.approx(126.0)
    assert cash.value == pytest.approx(80.0)


def test_untagged_debt_is_an_unverified_zero_not_a_silent_one():
    facts = [bs("us-gaap:Assets", 1e4), bs("us-gaap:CashAndCashEquivalentsAtCarryingValue", 5.0)]
    debt, _, _ = dcf.debt_and_cash(company(*facts), "USD")
    assert debt.value == 0.0 and debt.source.startswith("UNVERIFIED")


def test_diluted_shares_are_the_latest_period():
    facts = [
        fact("us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding", 100.0, FY[1], start=FY[0],
             unit="shares"),
        fact("us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding", 98.0, BS,
             start=D(2026, 7, 1), unit="shares", form="10-Q"),
    ]
    assert dcf.diluted_shares(company(*facts)).value == 98.0


def test_revenue_cagr_over_three_years():
    facts = [fact(REV, v, D(y, 12, 31), start=D(y, 1, 1)) for y, v in
             [(2022, 1000.0), (2023, 1100.0), (2024, 1210.0), (2025, 1331.0)]]
    assert dcf.revenue_cagr(company(*facts), "USD").value == pytest.approx(0.10)


# --- beta and comps -----------------------------------------------------------


def test_weekly_beta_recovers_a_known_multiple():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2024-11-01", periods=560)
    bench_r = rng.normal(0.0005, 0.01, len(idx))
    bench = pd.Series(100 * np.cumprod(1 + bench_r), index=idx)
    # Weekly compounding is not linear in daily returns, so build the stock from
    # the benchmark's weekly returns directly: beta is then exactly 1.5.
    bench_w = dcf._week_ends(bench.to_frame("b"))["b"]
    weekly = bench_w.pct_change().dropna()
    stock_w = pd.Series(50 * np.cumprod(1 + 1.5 * weekly.values), index=weekly.index)
    b = dcf.weekly_beta(stock_w, bench_w)
    assert b.value == pytest.approx(1.5, abs=1e-9)


def test_weekly_beta_unknown_on_short_history():
    idx = pd.bdate_range("2026-06-01", periods=60)
    s = pd.Series(np.linspace(1, 2, 60), index=idx)
    assert not dcf.weekly_beta(s, s).known


def _inputs(ni=50.0, fcf_ocf=(120.0, 20.0), debt=30.0, cash=10.0):
    S = dcf.Sourced
    return dcf.DcfInputs(
        symbol="TST", company="TEST", currency="USD", price=S(20.0, "p"), shares=S(10.0, "s"),
        revenue_ttm=S(500.0, "TTM to 2026-09-30 = ..."), net_income_ttm=S(ni, "n"),
        ocf_ttm=S(fcf_ocf[0], "o"), capex_ttm=S(fcf_ocf[1], "c"), debt=S(debt, "d"),
        cash=S(cash, "c"), balance_date=BS, revenue_cagr=S(0.1, "g"))


def test_multiples_by_hand():
    c = dcf.multiples(_inputs())
    assert c.market_cap == 200.0
    assert c.ev_revenue == pytest.approx((200 + 30 - 10) / 500)
    assert c.pe == pytest.approx(200 / 50)
    assert c.fcf_yield == pytest.approx(100 / 200)
    assert c.net_margin == pytest.approx(0.1)
    assert c.period == "TTM to 2026-09-30"


def test_loss_maker_gets_no_pe():
    assert dcf.multiples(_inputs(ni=-5.0)).pe is None


def test_median_ignores_unknowns():
    assert dcf.median([3.0, None, 1.0, 2.0]) == 2.0
    assert dcf.median([None]) is None


def test_noncurrent_debt_tagged_with_leases_is_counted():
    # Verizon's shape: no LongTermDebt total, no LongTermDebtNoncurrent.
    facts = [
        bs("us-gaap:Assets", 1e4),
        bs("us-gaap:LongTermDebtAndCapitalLeaseObligations", 142.34),
        bs("us-gaap:LongTermDebtCurrent", 23.89),
        bs("us-gaap:CashAndCashEquivalentsAtCarryingValue", 4.0),
    ]
    debt, _, _ = dcf.debt_and_cash(company(*facts), "USD")
    assert debt.value == pytest.approx(166.23)
