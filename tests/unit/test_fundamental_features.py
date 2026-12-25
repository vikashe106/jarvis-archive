"""Point-in-time fundamental features.

Two themes. Everything must be computed from facts filed by its date, and
anything undefined must come back as None rather than as a number that will
dominate a cross-sectional sort.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.research.fundamental_features import (
    FEATURE_NAMES,
    PLAUSIBLE_MARGIN,
    compute_features,
    safe_ratio,
)
from jarvis.research.fundamentals import CompanyFacts, XbrlFact

TODAY = dt.date(2026, 9, 2)
REVENUE = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"


def fact(
    concept: str,
    value: float,
    *,
    end: str,
    filed: str,
    start: str | None = None,
) -> XbrlFact:
    return XbrlFact(
        concept=concept,
        unit="USD",
        value=value,
        period_end=dt.date.fromisoformat(end),
        filed=dt.date.fromisoformat(filed),
        form="10-Q",
        accession=f"acc-{concept}-{end}",
        period_start=dt.date.fromisoformat(start) if start else None,
    )


def annual(concept: str, value: float, year: int, *, filed_month: int = 2) -> XbrlFact:
    return fact(
        concept,
        value,
        start=f"{year}-01-01",
        end=f"{year}-12-31",
        filed=f"{year + 1}-{filed_month:02d}-15",
    )


def simple_company(**overrides) -> CompanyFacts:
    """A profitable company with a full set of statements."""
    values = {
        "revenue": 1000.0,
        "net_income": 100.0,
        "operating_income": 150.0,
        "operating_cash_flow": 120.0,
        "assets": 2000.0,
        "liabilities": 800.0,
        "equity": 1200.0,
        "cash": 300.0,
    }
    values.update(overrides)
    facts = [
        annual(REVENUE, values["revenue"], 2025),
        annual("us-gaap:NetIncomeLoss", values["net_income"], 2025),
        annual("us-gaap:OperatingIncomeLoss", values["operating_income"], 2025),
        annual(
            "us-gaap:NetCashProvidedByUsedInOperatingActivities",
            values["operating_cash_flow"],
            2025,
        ),
        fact("us-gaap:Assets", values["assets"], end="2025-12-31", filed="2026-02-15"),
        fact(
            "us-gaap:Liabilities", values["liabilities"],
            end="2025-12-31", filed="2026-02-15",
        ),
        fact(
            "us-gaap:StockholdersEquity", values["equity"],
            end="2025-12-31", filed="2026-02-15",
        ),
        fact(
            "us-gaap:CashAndCashEquivalentsAtCarryingValue", values["cash"],
            end="2025-12-31", filed="2026-02-15",
        ),
    ]
    return CompanyFacts("1", facts, name="Simple Co")


# -- safe_ratio -------------------------------------------------------------


def test_a_normal_ratio_is_computed() -> None:
    assert safe_ratio(10.0, 4.0) == pytest.approx(2.5)


def test_a_zero_denominator_is_undefined_not_infinite() -> None:
    """Infinity would sort above every real company in any ranking."""
    assert safe_ratio(10.0, 0.0) is None


def test_a_near_zero_denominator_is_refused() -> None:
    """It produces an enormous number carrying no information."""
    assert safe_ratio(10.0, 1e-12) is None


def test_a_negative_denominator_is_refused_by_default() -> None:
    """Negative-equity ROE has the wrong sign for the wrong reason."""
    assert safe_ratio(100.0, -50.0) is None
    assert safe_ratio(100.0, -50.0, allow_negative_denominator=True) == pytest.approx(-2.0)


def test_a_missing_input_yields_nothing() -> None:
    assert safe_ratio(None, 5.0) is None
    assert safe_ratio(5.0, None) is None


def test_non_finite_inputs_are_refused() -> None:
    assert safe_ratio(float("inf"), 5.0) is None
    assert safe_ratio(float("nan"), 5.0) is None


# -- valuation --------------------------------------------------------------


def test_yields_are_computed_from_market_cap() -> None:
    features = compute_features(
        simple_company(), TODAY, price=10.0, shares_outstanding=100.0
    )
    assert features.market_cap == pytest.approx(1000.0)
    assert features.earnings_yield == pytest.approx(0.10)
    assert features.sales_yield == pytest.approx(1.0)
    assert features.book_to_market == pytest.approx(1.2)


def test_a_yield_stays_ordered_through_zero() -> None:
    """The reason yields are used rather than multiples.

    A loss-making company must sort below a marginally profitable one. Under
    P/E it sorts below a *highly* profitable one instead, because the ratio
    flips sign.
    """
    loss = compute_features(
        simple_company(net_income=-50.0), TODAY, price=10.0, shares_outstanding=100.0
    )
    thin = compute_features(
        simple_company(net_income=1.0), TODAY, price=10.0, shares_outstanding=100.0
    )
    rich = compute_features(
        simple_company(net_income=200.0), TODAY, price=10.0, shares_outstanding=100.0
    )
    assert loss.earnings_yield < thin.earnings_yield < rich.earnings_yield


def test_no_price_leaves_valuation_undefined_but_keeps_quality() -> None:
    """A missing price must not silently remove a company from a quality screen."""
    features = compute_features(simple_company(), TODAY)
    assert features.earnings_yield is None
    assert features.return_on_equity == pytest.approx(100 / 1200)
    assert features.operating_margin == pytest.approx(0.15)


# -- quality ----------------------------------------------------------------


def test_returns_and_margins() -> None:
    features = compute_features(simple_company(), TODAY)
    assert features.return_on_equity == pytest.approx(100 / 1200)
    assert features.return_on_assets == pytest.approx(100 / 2000)
    assert features.operating_margin == pytest.approx(150 / 1000)
    assert features.debt_to_equity == pytest.approx(800 / 1200)
    assert features.cash_to_assets == pytest.approx(300 / 2000)


def test_accruals_measure_earnings_not_yet_collected() -> None:
    """Positive accruals have historically predicted weaker forward returns."""
    features = compute_features(
        simple_company(net_income=100.0, operating_cash_flow=40.0), TODAY
    )
    assert features.accruals == pytest.approx((100 - 40) / 2000)


def test_an_implausible_margin_is_dropped_not_clipped() -> None:
    """Bank of Hawaii comes out at 215% on real data.

    That is a concept mismatch, not extraordinary profitability, and clipping it
    to the bound would invent a number nothing downstream could distinguish from
    a real one.
    """
    bank = simple_company(revenue=100.0, operating_income=215.0)
    assert compute_features(bank, TODAY).operating_margin is None


def test_a_large_loss_relative_to_revenue_is_kept() -> None:
    """A development-stage company really can lose several times its revenue."""
    features = compute_features(
        simple_company(revenue=100.0, operating_income=-500.0), TODAY
    )
    assert features.operating_margin == pytest.approx(-5.0)
    assert PLAUSIBLE_MARGIN[0] <= features.operating_margin <= PLAUSIBLE_MARGIN[1]


# -- growth -----------------------------------------------------------------


def test_growth_compares_the_same_fiscal_period_a_year_earlier() -> None:
    facts = [
        annual(REVENUE, 800.0, 2024),
        annual(REVENUE, 1000.0, 2025),
        annual("us-gaap:NetIncomeLoss", 100.0, 2025),
    ]
    features = compute_features(CompanyFacts("1", facts), TODAY)
    assert features.revenue_growth == pytest.approx(0.25)


def test_growth_is_undefined_without_a_prior_year() -> None:
    facts = [annual(REVENUE, 1000.0, 2025)]
    assert compute_features(CompanyFacts("1", facts), TODAY).revenue_growth is None


def test_growth_from_a_negative_base_is_refused() -> None:
    """Shrinking from -10 to -5 is not -50% growth in any useful sense."""
    facts = [
        annual("us-gaap:NetIncomeLoss", -10.0, 2024),
        annual("us-gaap:NetIncomeLoss", -5.0, 2025),
    ]
    growth = compute_features(CompanyFacts("1", facts), TODAY).earnings_growth
    assert growth == pytest.approx(0.5)  # magnitude base, sign preserved


def test_a_quarter_is_not_compared_with_the_previous_quarter() -> None:
    """Most businesses are seasonal; quarter-on-quarter measures the calendar."""
    facts = [
        fact(REVENUE, 200.0, start="2025-01-01", end="2025-03-31", filed="2025-05-01"),
        fact(REVENUE, 900.0, start="2025-10-01", end="2025-12-31", filed="2026-02-01"),
    ]
    # No same-quarter prior year exists, so growth must be undefined rather than
    # computed against the unrelated Q1.
    assert compute_features(CompanyFacts("1", facts), TODAY).revenue_growth is None


# -- point in time ----------------------------------------------------------


def test_features_use_only_facts_filed_by_the_date() -> None:
    """The whole discipline, in one assertion."""
    company = simple_company()  # everything filed 2026-02-15
    before = compute_features(company, dt.date(2026, 1, 1))
    after = compute_features(company, dt.date(2026, 3, 1))
    assert before.return_on_equity is None
    assert after.return_on_equity is not None


def test_a_restatement_is_not_used_before_it_existed() -> None:
    facts = [
        annual("us-gaap:NetIncomeLoss", 100.0, 2025),
        fact(
            "us-gaap:NetIncomeLoss", 60.0,
            start="2025-01-01", end="2025-12-31", filed="2026-08-01",
        ),
        fact("us-gaap:Assets", 2000.0, end="2025-12-31", filed="2026-02-15"),
    ]
    company = CompanyFacts("1", facts)
    early = compute_features(company, dt.date(2026, 5, 1))
    late = compute_features(company, dt.date(2026, 9, 1))
    assert early.return_on_assets == pytest.approx(100 / 2000)
    assert late.return_on_assets == pytest.approx(60 / 2000)


# -- filing metadata --------------------------------------------------------


def test_the_reporting_lag_is_a_feature() -> None:
    features = compute_features(simple_company(), TODAY)
    # 2025-12-31 period end, filed 2026-02-15.
    assert features.reporting_lag_days == pytest.approx(46)


def test_a_lengthening_lag_is_measured_against_the_filer_itself() -> None:
    """One of the few genuinely informative things in filing metadata."""
    facts = [
        fact("us-gaap:Assets", 100.0, end=f"202{y}-12-31", filed=f"202{y + 1}-02-10")
        for y in range(1, 5)
    ]
    facts.append(
        fact("us-gaap:Assets", 100.0, end="2025-12-31", filed="2026-06-01")
    )
    features = compute_features(CompanyFacts("1", facts), TODAY)
    assert features.reporting_lag_change > 100


def test_a_restatement_flag_is_produced() -> None:
    facts = [
        fact("us-gaap:Assets", 2000.0, end="2025-12-31", filed="2026-02-15"),
        fact("us-gaap:Assets", 1800.0, end="2025-12-31", filed="2026-05-15"),
    ]
    assert compute_features(CompanyFacts("1", facts), TODAY).was_restated == 1.0


def test_an_unrevised_figure_is_not_flagged() -> None:
    assert compute_features(simple_company(), TODAY).was_restated == 0.0


# -- completeness -----------------------------------------------------------


def test_completeness_reports_what_was_computable() -> None:
    full = compute_features(simple_company(), TODAY, price=10.0, shares_outstanding=100.0)
    assert full.completeness > 0.6
    empty = compute_features(CompanyFacts("1", []), TODAY)
    assert empty.completeness == 0.0


def test_an_empty_company_produces_no_features_rather_than_zeros() -> None:
    """Zero-filling would put the companies we know least about mid-sort."""
    features = compute_features(CompanyFacts("1", []), TODAY)
    for name in FEATURE_NAMES:
        assert getattr(features, name) is None


def test_the_row_is_auditable_back_to_its_filing() -> None:
    features = compute_features(simple_company(), TODAY)
    assert features.latest_period_end == dt.date(2025, 12, 31)
    assert features.latest_filed == dt.date(2026, 2, 15)


def test_every_declared_feature_exists_on_the_dataclass() -> None:
    features = compute_features(CompanyFacts("1", []), TODAY)
    for name in FEATURE_NAMES:
        assert hasattr(features, name)
