"""Two-source fundamentals cross-check, on synthetic filings with known answers."""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.providers.free_stack import ProviderUnavailable
from jarvis.research import crosscheck as cc
from jarvis.research.fundamentals import CompanyFacts, XbrlFact

D = dt.date
FY_START, FY_END = D(2025, 1, 1), D(2025, 12, 31)
TODAY = D(2026, 3, 15)


def fact(concept, value, end, *, start=None, unit="USD", form="10-K", filed=D(2026, 2, 20),
         acc="0000000001-26-000001"):
    return XbrlFact(concept, unit, value, end, filed, form, acc, period_start=start)


def company(*facts):
    return CompanyFacts("1", list(facts), name="TEST CO")


def fy(concept, value, **kw):
    return fact(concept, value, FY_END, start=FY_START, **kw)


BASE = [
    fy("us-gaap:Revenues", 1_000_000_000.0),
    fy("us-gaap:NetIncomeLoss", 120_000_000.0),
    fy("us-gaap:EarningsPerShareDiluted", 1.20, unit="USD/shares"),
    fy("us-gaap:NetCashProvidedByUsedInOperatingActivities", 150_000_000.0),
    fact("dei:EntityCommonStockSharesOutstanding", 100_000_000.0, D(2026, 2, 10), unit="shares"),
]


def vendor_fy(**values):
    return cc.VendorPeriod("FY", FY_END, values, "TEST vendor FY", "FY")


def by_metric(result):
    return {c.metric: c for c in result.checks}


def test_exact_match_agrees_on_every_metric():
    r = cc.cross_check("TST", company(*BASE), [vendor_fy(
        revenue=1e9, net_income=1.2e8, eps_diluted=1.20, operating_cash_flow=1.5e8)],
        vendor_shares=(100.4e6, "TEST shares"), as_of=TODAY)
    assert {c.status for c in r.checks} == {cc.AGREE}
    assert not r.disagreements
    assert "5 of 5" in r.verdict()


def test_sec_value_is_reported_even_when_vendor_differs():
    r = cc.cross_check("TST", company(*BASE), [vendor_fy(revenue=1.05e9)], as_of=TODAY)
    rev = by_metric(r)["revenue"]
    assert rev.status == cc.DISAGREE
    assert rev.sec == 1e9 and rev.vendor == 1.05e9  # never swapped, never averaged
    assert "DISAGREEMENT" in r.verdict()


def test_disagreement_names_the_concept_that_matches():
    facts = [*BASE, fy("us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", 0.98e9)]
    r = cc.cross_check("TST", company(*facts), [vendor_fy(revenue=1e9)], as_of=TODAY)
    rev = by_metric(r)["revenue"]
    # The chain prefers the narrower ASC 606 concept, so SEC reports 0.98B...
    assert rev.sec == 0.98e9 and rev.status == cc.DISAGREE
    # ...and the note says the broader one in the same filing is the match.
    assert "us-gaap:Revenues" in rev.note and "matches the vendor" in rev.note


def test_proxy_statement_is_never_the_cited_source():
    proxy = fy("us-gaap:NetIncomeLoss", 120_000_000.0, form="DEF 14A", filed=D(2026, 4, 1),
               acc="0000000001-26-000009")
    r = cc.cross_check("TST", company(*BASE, proxy), [vendor_fy(net_income=1.2e8)], as_of=TODAY)
    ni = by_metric(r)["net_income"]
    assert "10-K" in ni.sec_source and "DEF 14A" not in ni.sec_source


def test_vendor_matching_an_earlier_version_is_flagged_not_hidden():
    restated = fy("us-gaap:Revenues", 1.1e9, form="10-K/A", filed=D(2026, 3, 1), acc="0000000001-26-000005")
    r = cc.cross_check("TST", company(*BASE, restated), [vendor_fy(revenue=1e9)], as_of=TODAY)
    rev = by_metric(r)["revenue"]
    assert rev.sec == 1.1e9  # the latest filing is the SEC value
    assert rev.status == cc.AGREE and "earlier filed version" in rev.note


def test_eps_gets_a_cent_of_rounding():
    r = cc.cross_check("TST", company(*BASE), [vendor_fy(eps_diluted=1.21)], as_of=TODAY)
    assert by_metric(r)["eps_diluted"].status == cc.AGREE
    r = cc.cross_check("TST", company(*BASE), [vendor_fy(eps_diluted=1.25)], as_of=TODAY)
    assert by_metric(r)["eps_diluted"].status == cc.DISAGREE


def test_vendor_ahead_of_edgar_says_so_instead_of_guessing():
    q = cc.VendorPeriod("Q", D(2026, 3, 31), {"revenue": 3e8}, "TEST vendor Q", "Q1")
    r = cc.cross_check("TST", company(*BASE), [q], as_of=D(2026, 4, 20))
    rev = by_metric(r)["revenue"]
    assert rev.status == cc.VENDOR_ONLY and rev.sec is None
    assert "earnings release" in rev.note


def test_q4_is_derived_from_the_year_less_nine_months():
    nine = fact("us-gaap:Revenues", 700_000_000.0, D(2025, 9, 30), start=FY_START, form="10-Q",
                filed=D(2025, 11, 1))
    q4 = cc.VendorPeriod("Q", FY_END, {"revenue": 3e8, "eps_diluted": 0.4}, "TEST vendor Q", "Q4")
    r = cc.cross_check("TST", company(*BASE, nine), [q4], as_of=TODAY)
    checks = {(c.metric, c.period): c for c in r.checks}
    rev = checks[("revenue", f"Q4 {FY_END}")]
    assert rev.sec == pytest.approx(3e8) and rev.status == cc.AGREE
    assert rev.sec_source.startswith("derived Q4")
    # EPS does not subtract; no figure is invented for it.
    assert checks[("eps_diluted", f"Q4 {FY_END}")].sec is None


def test_old_vendor_period_is_ignored_and_sec_stands_alone():
    old = cc.VendorPeriod("FY", D(2015, 12, 31), {"revenue": 5e8}, "TEST vendor 2015", "FY")
    r = cc.cross_check("TST", company(*BASE), [old], as_of=TODAY)
    assert any("too old" in n for n in r.notes)
    statuses = {c.metric: c.status for c in r.checks}
    assert statuses["revenue"] == cc.SEC_ONLY
    assert "NOT CROSS-CHECKED" in r.verdict()


def test_shares_disagreement_warns_about_share_classes():
    r = cc.cross_check("TST", company(*BASE), [], vendor_shares=(300e6, "TEST shares"), as_of=TODAY)
    sh = by_metric(r)["shares_outstanding"]
    assert sh.status == cc.DISAGREE and "multi-class" in sh.note


def test_foreign_reporter_is_flagged():
    facts = [fy("ifrs-full:Revenue", 5e9, unit="CNY", form="20-F"),
             fy("ifrs-full:ProfitLoss", 4e8, unit="CNY", form="20-F")]
    r = cc.cross_check("TST", company(*facts), [vendor_fy(revenue=5e9)], as_of=TODAY)
    assert r.currency == "CNY"
    assert any("FX" in n for n in r.notes)
    assert by_metric(r)["revenue"].status == cc.AGREE  # compared in the filer's own currency


# --- vendor adapters, against canned payloads (no network)


class FakeStack:
    def __init__(self, payloads):
        self.payloads = payloads
        self.keys = {"fmp": "k", "finnhub": "k"}

    def _get(self, provider, url, *, ttl, cache_key=None, headers=None):
        for marker, payload in self.payloads.items():
            if marker in (cache_key or url):
                if isinstance(payload, Exception):
                    raise payload
                return payload
        raise ProviderUnavailable(f"{provider}: HTTP 402")


def test_fmp_adapter_reads_latest_year_and_quarter():
    stack = FakeStack({
        "fmp:is:FY": [{"date": "2025-12-31", "revenue": 1e9, "netIncome": 1.2e8, "epsDiluted": 1.2,
                       "fiscalYear": "2025", "filingDate": "2026-02-20"},
                      {"date": "2024-12-31", "revenue": 9e8, "netIncome": 1e8, "epsDiluted": 1.0}],
        "fmp:is:Q": [{"date": "2025-12-31", "period": "Q4", "revenue": 3e8, "netIncome": 4e7,
                      "epsDiluted": 0.4, "fiscalYear": "2025", "filingDate": "2026-02-20"}],
        "fmp:cf:FY": [{"date": "2025-12-31", "netCashProvidedByOperatingActivities": 1.5e8}],
    })
    fy_, q = cc.fmp_periods(stack, "TST")
    assert fy_.kind == "FY" and fy_.period_end == FY_END and fy_.values["operating_cash_flow"] == 1.5e8
    assert q.label == "Q4" and q.values["revenue"] == 3e8


def test_fmp_paywall_raises_so_the_chain_can_fall_through():
    with pytest.raises(ProviderUnavailable):
        cc.fmp_periods(FakeStack({}), "TST")


def test_finnhub_adapter_reads_concepts_and_records_them():
    stack = FakeStack({"finnhub:fr:annual": {"data": [{
        "endDate": "2025-12-31 00:00:00", "form": "10-K", "accessNumber": "0000000001-26-000001",
        "report": {"ic": [{"concept": "us-gaap_Revenues", "value": 1e9},
                          {"concept": "us-gaap_EarningsPerShareDiluted", "value": 1.2}],
                   "cf": [{"concept": "us-gaap_NetCashProvidedByUsedInOperatingActivities", "value": 1.5e8}]},
    }]}})
    (p,) = cc.finnhub_annual_periods(stack, "TST")
    assert p.values == {"revenue": 1e9, "eps_diluted": 1.2, "operating_cash_flow": 1.5e8}
    assert p.concepts["revenue"] == "us-gaap:Revenues"
    assert "0000000001-26-000001" in p.source


def test_finnhub_shares_are_converted_from_millions():
    stack = FakeStack({"finnhub:profile2": {"shareOutstanding": 24100}})
    assert cc.finnhub_shares(stack, "TST")[0] == pytest.approx(24.1e9)
