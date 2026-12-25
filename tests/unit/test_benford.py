"""Benford first-digit screen: digit extraction, Nigrini bands, refusal, filing scope."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from jarvis.research import benford
from jarvis.research.fundamentals import CompanyFacts, XbrlFact


@pytest.mark.parametrize("value,digit", [(1234.0, 1), (9.9e12, 9), (-45_000, 4), (10, 1), (9.99, None), (0, None),
                                         (float("nan"), None)])
def test_first_digit(value, digit):
    assert benford.first_digit(value) == digit


def test_benford_distributed_data_conforms():
    # A lognormal spanning many orders of magnitude follows Benford closely.
    values = np.exp(np.random.default_rng(1).normal(12, 3.0, 5000))
    r = benford.benford_test(values)
    assert r.mad < 0.006 and r.verdict == "close conformity"
    assert sum(r.observed.values()) == pytest.approx(1.0)


def test_evenly_spread_first_digits_fail():
    values = [d * 10 ** k + 17 for d in range(1, 10) for k in range(3, 9) for _ in range(12)]
    r = benford.benford_test(values)
    assert r.verdict == "NONCONFORMITY" and r.mad > 0.015


def test_small_samples_are_refused_and_thin_ones_flagged():
    assert benford.benford_test([123.0] * 50).verdict.startswith("UNKNOWN")
    values = np.exp(np.random.default_rng(2).normal(12, 3.0, 300))
    assert any("low sample" in n for n in benford.benford_test(values).notes)


def _fact(value, acc, form="10-K", filed=dt.date(2026, 2, 20), concept="us-gaap:Revenues", end=dt.date(2025, 12, 31)):
    return XbrlFact(concept, "USD", value, end, filed, form, acc, period_start=dt.date(2025, 1, 1))


def test_screen_uses_only_the_newest_annual_filing_and_counts_each_value_once():
    rng = np.random.default_rng(3)
    vals = np.exp(rng.normal(14, 3.0, 400))
    new = [_fact(v, "NEW", concept=f"us-gaap:Revenues{i}") for i, v in enumerate(vals)]
    repeated = new[:50]  # the same facts listed twice in one filing must not double-count
    old = [_fact(v, "OLD", filed=dt.date(2025, 2, 20), concept=f"us-gaap:Revenues{i}") for i, v in enumerate(vals[:200])]
    quarterly = [_fact(v, "Q", form="10-Q", concept=f"us-gaap:Q{i}") for i, v in enumerate(vals[:300])]
    company = CompanyFacts("1", new + repeated + old + quarterly, name="TEST")
    result, source = benford.screen_filing(company)
    assert result.n == 400 and "accession NEW" in source


def test_no_annual_filing_is_unknown():
    company = CompanyFacts("1", [_fact(100.0, "Q", form="10-Q")], name="TEST")
    result, _ = benford.screen_filing(company)
    assert result.verdict.startswith("UNKNOWN")
