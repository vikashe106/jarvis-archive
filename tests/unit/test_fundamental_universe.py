"""The operating-company screen.

The tests that matter are the false positives. A screen that excludes real
companies is worse than no screen, because the exclusions are invisible in every
downstream result -- a strategy simply never sees them and nobody notices.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.research.fundamental_universe import (
    FilerClass,
    UniverseScreen,
    classify,
    screen_universe,
)
from jarvis.research.fundamentals import CompanyFacts, XbrlFact

TODAY = dt.date(2026, 9, 2)


def fact(
    concept: str,
    *,
    value: float = 100.0,
    end: str = "2026-06-30",
    filed: str = "2026-08-01",
    start: str | None = "2026-04-01",
) -> XbrlFact:
    return XbrlFact(
        concept=concept,
        unit="USD",
        value=value,
        period_end=dt.date.fromisoformat(end),
        filed=dt.date.fromisoformat(filed),
        form="10-Q",
        accession="0000000000-26-000001",
        period_start=dt.date.fromisoformat(start) if start else None,
    )


def company(concepts: list[str], name: str = "Test Co", **kw) -> CompanyFacts:
    """A filer reporting each concept once, padded to look like real statements."""
    facts = [fact(c, **kw) for c in concepts]
    # Real filers report hundreds of concepts; the padding keeps the
    # minimum-concept heuristic from firing on every fixture.
    facts += [fact(f"us-gaap:Filler{i}", **kw) for i in range(200)]
    return CompanyFacts("1", facts, name=name)


REVENUE = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"


# -- operating companies ----------------------------------------------------


def test_a_company_with_revenue_is_operating() -> None:
    verdict, _ = classify(company([REVENUE, "us-gaap:Assets"]), TODAY)
    assert verdict is FilerClass.OPERATING
    assert verdict.is_operating


def test_an_ifrs_filer_with_revenue_is_operating() -> None:
    """Foreign private issuers are real companies, not an edge case to drop."""
    verdict, _ = classify(company(["ifrs-full:Revenue"]), TODAY)
    assert verdict is FilerClass.OPERATING


def test_a_company_that_went_public_via_spac_is_not_a_blank_cheque() -> None:
    """The bug this ordering exists to prevent.

    AvePoint went public through a SPAC, so the trust concept sits in its filing
    history permanently. Leading with that concept misclassified it, Enact
    Holdings and Air Industries -- a third of the hits -- as vehicles.
    """
    filer = company([REVENUE, "us-gaap:AssetsHeldInTrustNoncurrent"], name="AvePoint")
    verdict, _ = classify(filer, TODAY)
    assert verdict is FilerClass.OPERATING


def test_an_insurer_holding_assets_in_trust_is_operating() -> None:
    """Holding assets in trust is ordinary business for an insurer."""
    filer = company([REVENUE, "us-gaap:AssetsHeldInTrust"], name="Enact Holdings")
    assert classify(filer, TODAY)[0] is FilerClass.OPERATING


def test_an_acquirer_is_not_mistaken_for_a_vehicle() -> None:
    """`BusinessCombination` was the obvious signal and is useless.

    Amazon, Booking and Apple all report it, because real companies buy things.
    """
    filer = company(
        [REVENUE, "us-gaap:BusinessCombinationConsiderationTransferred"],
        name="Amazon",
    )
    assert classify(filer, TODAY)[0] is FilerClass.OPERATING


def test_a_name_containing_acquisition_is_not_itself_disqualifying() -> None:
    """Names are unreliable in both directions, so they are not consulted."""
    filer = company([REVENUE], name="Acquisition Industries Inc.")
    assert classify(filer, TODAY)[0] is FilerClass.OPERATING


# -- the things being excluded ----------------------------------------------


def test_a_blank_cheque_vehicle_is_excluded() -> None:
    filer = CompanyFacts(
        "1",
        [fact("us-gaap:AssetsHeldInTrustNoncurrent"), fact("us-gaap:Assets")],
        name="Alpha Star Acquisition",
    )
    verdict, reason = classify(filer, TODAY)
    assert verdict is FilerClass.BLANK_CHEQUE
    assert "trust account" in reason


def test_a_closed_end_fund_is_excluded() -> None:
    filer = CompanyFacts("1", [fact("cef:SalesLoadPercent")], name="BlackRock Trust")
    verdict, reason = classify(filer, TODAY)
    assert verdict is FilerClass.CLOSED_END_FUND
    assert "cef" in reason


def test_a_pre_revenue_company_is_identified_not_called_a_shell() -> None:
    """Biohaven is a real biotech with no revenue. Both facts matter."""
    filer = company(["us-gaap:ResearchAndDevelopmentExpense"], name="Biohaven")
    verdict, reason = classify(filer, TODAY)
    assert verdict is FilerClass.PRE_REVENUE
    assert "real operations" in reason


def test_a_shell_is_distinguished_from_a_pre_revenue_company() -> None:
    """A shell has no revenue and no statements; a biotech has statements."""
    filer = CompanyFacts(
        "1", [fact("us-gaap:Assets"), fact("us-gaap:Cash")], name="Shell Co"
    )
    assert classify(filer, TODAY)[0] is FilerClass.SHELL


def test_a_filer_with_only_metadata_has_no_financials() -> None:
    filer = CompanyFacts("1", [fact("dei:EntityCommonStockSharesOutstanding")])
    assert classify(filer, TODAY)[0] is FilerClass.NO_FINANCIAL_FACTS


def test_an_empty_filer_is_handled() -> None:
    assert classify(CompanyFacts("1", []), TODAY)[0] is FilerClass.NO_FINANCIAL_FACTS


# -- dormant versus stale ---------------------------------------------------


def test_a_company_that_stopped_filing_is_dormant() -> None:
    filer = company([REVENUE], end="2019-06-30", filed="2019-08-01", start="2019-04-01")
    verdict, reason = classify(filer, TODAY)
    assert verdict is FilerClass.NOT_CURRENTLY_FILING
    assert "last filed" in reason


def test_still_filing_with_stale_revenue_is_not_called_dormant() -> None:
    """A distinction the first version got wrong.

    A company still filing quarterly whose newest revenue figure is two years
    old has a usable filing cadence and an unusable income statement. Labelling
    that "not currently filing" is plainly false.
    """
    filer = CompanyFacts(
        "1",
        [
            fact(REVENUE, end="2023-06-30", filed="2023-08-01", start="2023-04-01"),
            *[fact(f"us-gaap:F{i}") for i in range(200)],
        ],
        name="American Battery Materials",
    )
    verdict, reason = classify(filer, TODAY)
    assert verdict is FilerClass.STALE_FUNDAMENTALS
    assert "still filing" in reason
    assert "no usable denominator" in reason


def test_recent_revenue_is_what_makes_a_company_current() -> None:
    recent = company([REVENUE])
    assert classify(recent, TODAY)[0] is FilerClass.OPERATING


# -- point in time ----------------------------------------------------------


def test_classification_is_point_in_time() -> None:
    """A vehicle that merged in 2024 was a shell in 2022 and a company after.

    Asking whether it belongs in a 2022 universe must give the 2022 answer, not
    today's.
    """
    filer = CompanyFacts(
        "1",
        [
            fact(
                "us-gaap:AssetsHeldInTrustNoncurrent",
                end="2022-06-30",
                filed="2022-08-01",
                start=None,
            ),
            fact(REVENUE, end="2026-06-30", filed="2026-08-01", start="2026-04-01"),
            *[fact(f"us-gaap:F{i}") for i in range(200)],
        ],
        name="Merged Co",
    )
    assert classify(filer, dt.date(2022, 12, 31))[0] is FilerClass.BLANK_CHEQUE
    assert classify(filer, TODAY)[0] is FilerClass.OPERATING


def test_facts_filed_later_cannot_change_an_earlier_verdict() -> None:
    filer = company([REVENUE], filed="2026-08-01")
    assert classify(filer, dt.date(2026, 7, 1))[0] is FilerClass.NO_FINANCIAL_FACTS


# -- the screen -------------------------------------------------------------


def test_the_screen_partitions_and_accounts_for_everything() -> None:
    filers = [
        company([REVENUE], name="Real Co"),
        CompanyFacts("2", [fact("cef:SalesLoadPercent")], name="Fund"),
        CompanyFacts(
            "3", [fact("us-gaap:AssetsHeldInTrust")], name="Vehicle"
        ),
    ]
    report = screen_universe(filers, TODAY)
    assert len(report.included) == 1
    assert len(report.excluded) == 2
    assert report.total == 3
    assert report.inclusion_rate == pytest.approx(1 / 3)


def test_every_exclusion_carries_its_reason() -> None:
    """An unexplained exclusion is indistinguishable from a bug."""
    filers = [CompanyFacts("1", [fact("cef:SalesLoadPercent")], name="Fund")]
    report = screen_universe(filers, TODAY)
    assert all(e.reason for e in report.excluded)
    assert all(e.name for e in report.excluded)


def test_the_screen_is_configurable() -> None:
    """Whether pre-revenue biotech belongs is a research decision, not a fact."""
    filers = [company(["us-gaap:ResearchAndDevelopmentExpense"], name="Biotech")]
    assert len(screen_universe(filers, TODAY).included) == 0
    permissive = UniverseScreen(require_revenue=False)
    assert len(screen_universe(filers, TODAY, permissive).included) == 1


def test_shells_are_never_admitted_however_permissive_the_screen() -> None:
    """There is nothing to screen on, so admitting them could only add noise."""
    permissive = UniverseScreen(
        require_revenue=False,
        exclude_blank_cheque=False,
        exclude_funds=False,
        exclude_dormant=False,
    )
    assert not permissive.admits(FilerClass.SHELL)
    assert not permissive.admits(FilerClass.NO_FINANCIAL_FACTS)


def test_the_report_renders_each_exclusion_category() -> None:
    filers = [
        company([REVENUE], name="Real Co"),
        CompanyFacts("2", [fact("cef:SalesLoadPercent")], name="Fund"),
    ]
    text = screen_universe(filers, TODAY).render()
    assert "CLOSED_END_FUND" in text
    assert "included" in text


def test_an_empty_universe_does_not_divide_by_zero() -> None:
    report = screen_universe([], TODAY)
    assert report.inclusion_rate == 0.0
    assert report.total == 0
