"""A filed share count must be in the same split units as the price it multiplies.

Found on 2026-12-13: ORLY split 15:1 on 2025-06-10 and its latest cover-page
count at 2025-06-30 was pre-split, so its earnings yield was 15x too large and it
ranked first in a point-in-time replay. Separately, a back-adjusted price
divides out every LATER split while the filed count does not, which is
look-ahead in any historical panel.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from jarvis.research import dcf
from jarvis.research.fundamental_features import compute_features
from jarvis.research.fundamentals import CompanyFacts, XbrlFact
from jarvis.research.share_basis import (
    SplitEvent,
    is_share_split,
    reference_date,
    shares_on_basis,
    split_events_from_frame,
)

D = dt.date.fromisoformat
DEI = "dei:EntityCommonStockSharesOutstanding"
DILUTED = "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding"


def xfact(concept, value, *, end, filed, start=None, unit="shares", form="10-Q"):
    return XbrlFact(concept=concept, unit=unit, value=value, period_end=D(end), filed=D(filed),
                    form=form, accession=f"acc-{concept}-{end}-{filed}",
                    period_start=D(start) if start else None)


# -- which factors are share splits ----------------------------------------


@pytest.mark.parametrize("factor", [2.0, 3.0, 15.0, 1.5, 1.25, 8 / 7, 0.1, 1 / 15, 0.04,
                                    1.499999, 3.000003, 1.1])
def test_small_integer_ratios_are_share_splits(factor):
    assert is_share_split(factor)


@pytest.mark.parametrize("factor", [1.327, 1.323, 1.281, 1.301, 2.499, 1.837, 1.0, 0.0, -2.0,
                                    float("nan")])
def test_spin_off_factors_and_junk_are_not(factor):
    """Measured: odd factors left the SEC share count unchanged 92% of the time."""
    assert not is_share_split(factor)


# -- the reference date ------------------------------------------------------


def test_cover_page_counts_are_dated_by_the_cover_date():
    assert reference_date(DEI, D("2025-04-20"), D("2025-05-09")) == D("2025-04-20")


def test_statement_counts_are_dated_by_filing_because_they_are_restated():
    """ASC 260 / SAB 4C: a split before issuance is applied retroactively."""
    assert reference_date(DILUTED, D("2025-03-31"), D("2025-05-09")) == D("2025-05-09")


# -- the adjustment ----------------------------------------------------------


def test_orly_split_after_filing_and_before_as_of_is_applied():
    adj = shares_on_basis(57e6, concept=DEI, period_end=D("2025-04-20"), filed=D("2025-05-09"),
                          as_of=D("2025-06-30"), events=[SplitEvent(D("2025-06-10"), 15.0)])
    assert adj.value == pytest.approx(855e6)
    assert adj.multiplier == 15.0
    assert "15" in adj.note


def test_a_split_after_as_of_is_ignored_on_a_raw_price():
    adj = shares_on_basis(57e6, concept=DEI, period_end=D("2025-04-20"), filed=D("2025-05-09"),
                          as_of=D("2025-05-30"), events=[SplitEvent(D("2025-06-10"), 15.0)])
    assert adj.value == 57e6 and not adj.applied


def test_a_split_before_the_reference_date_is_already_in_the_count():
    adj = shares_on_basis(855e6, concept=DEI, period_end=D("2025-07-20"), filed=D("2025-08-05"),
                          as_of=D("2025-09-30"), events=[SplitEvent(D("2025-06-10"), 15.0)])
    assert adj.value == 855e6


def test_a_past_spin_off_does_not_change_the_count():
    adj = shares_on_basis(340e6, concept=DEI, period_end=D("2025-04-20"), filed=D("2025-05-01"),
                          as_of=D("2025-07-15"), events=[SplitEvent(D("2025-06-30"), 1.327)])
    assert adj.value == 340e6


def test_a_back_adjusted_price_needs_every_later_factor_including_spin_offs():
    """The price divided by 2 and by 1.327 after as_of, so the count must multiply by both."""
    events = [SplitEvent(D("2024-06-10"), 2.0), SplitEvent(D("2025-06-30"), 1.327)]
    adj = shares_on_basis(100e6, concept=DEI, period_end=D("2023-10-20"), filed=D("2023-11-01"),
                          as_of=D("2023-12-29"), events=events, basis=D("2026-12-11"))
    assert adj.multiplier == pytest.approx(2.0 * 1.327)


def test_statement_count_filed_after_the_split_is_not_adjusted_twice():
    adj = shares_on_basis(855e6, concept=DILUTED, period_end=D("2025-03-31"), filed=D("2025-06-20"),
                          as_of=D("2025-06-30"), events=[SplitEvent(D("2025-06-10"), 15.0)])
    assert adj.value == 855e6


def test_basis_before_as_of_is_refused():
    with pytest.raises(ValueError):
        shares_on_basis(1.0, concept=DEI, period_end=D("2025-01-01"), filed=D("2025-01-05"),
                        as_of=D("2025-06-30"), events=[], basis=D("2025-06-01"))


def test_split_events_read_from_a_raw_bar_frame():
    frame = pd.DataFrame({"date": pd.to_datetime(["2025-06-09", "2025-06-10", "2025-06-11"]),
                          "close": [1500.0, 100.0, 101.0], "split_factor": [1.0, 15.0, None]})
    assert split_events_from_frame(frame) == (SplitEvent(D("2025-06-10"), 15.0),)
    assert split_events_from_frame(pd.DataFrame()) == ()


# -- wired into the market-cap ratios ----------------------------------------


def _orly_like() -> CompanyFacts:
    ni = "us-gaap:NetIncomeLoss"
    quarters = [("2024-04-01", "2024-06-30", "2024-07-25"), ("2024-07-01", "2024-09-30", "2024-10-25"),
                ("2024-10-01", "2024-12-31", "2025-02-10"), ("2025-01-01", "2025-03-31", "2025-05-09")]
    facts = [xfact(ni, 600e6, start=s, end=e, filed=f, unit="USD") for s, e, f in quarters]
    facts.append(xfact(DEI, 57e6, end="2025-04-20", filed="2025-05-09"))
    return CompanyFacts("1", facts, "ORLY-like")


def test_earnings_yield_uses_the_post_split_count():
    company, as_of = _orly_like(), D("2025-06-30")
    events = (SplitEvent(D("2025-06-10"), 15.0),)
    wrong = compute_features(company, as_of, price=90.0)
    right = compute_features(company, as_of, price=90.0, split_events=events)
    assert wrong.earnings_yield == pytest.approx(2400e6 / (90.0 * 57e6))
    assert right.earnings_yield == pytest.approx(wrong.earnings_yield / 15.0)


def test_without_split_events_behaviour_is_unchanged():
    company, as_of = _orly_like(), D("2025-06-30")
    assert (compute_features(company, as_of, price=90.0).earnings_yield
            == compute_features(company, as_of, price=90.0, split_events=()).earnings_yield)


def test_explicit_share_count_is_never_rescaled():
    company, as_of = _orly_like(), D("2025-06-30")
    got = compute_features(company, as_of, price=90.0, shares_outstanding=855e6,
                           split_events=(SplitEvent(D("2025-06-10"), 15.0),))
    assert got.earnings_yield == pytest.approx(2400e6 / (90.0 * 855e6))


def test_dcf_diluted_shares_follow_the_split_and_say_so():
    company = CompanyFacts("1", [xfact(DILUTED, 58e6, start="2025-01-01", end="2025-03-31",
                                       filed="2025-05-09")], "ORLY-like")
    events = (SplitEvent(D("2025-06-10"), 15.0),)
    plain = dcf.diluted_shares(company)
    adjusted = dcf.diluted_shares(company, split_events=events, as_of=D("2025-06-30"))
    assert plain.value == 58e6
    assert adjusted.value == pytest.approx(870e6)
    assert "price basis" in adjusted.source
