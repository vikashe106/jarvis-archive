"""The share-count guard, tested on the three behaviours that matter.

The cases are the real ones. IBKR, EE and KNTK are the names measured on
2026-09-19; CINF and AAPL are the controls that proved the method sound. The
figures below are those measurements, so a regression here is a regression
against observed reality rather than against invented numbers.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.apex.sharecount import (
    PLAUSIBLE_BAND,
    ShareCountCheck,
    Verdict,
    audit,
    notes_for,
)

AS_OF = dt.date(2026, 9, 19)

# Measured 2026-09-19. Filing count from dei:EntityCommonStockSharesOutstanding,
# listing count from the profile of the security that actually trades.
FILED = {
    "IBKR": 4.492354e8,
    "EE": 1.09e8,
    "KNTK": 7.144900e7,
    "CINF": 1.534780e8,
    "AAPL": 1.459418e10,
}
LISTED = {
    "IBKR": 1.696220e9,
    "EE": 3.80e8,
    "KNTK": 1.623600e8,
    "CINF": 1.534800e8,
    "AAPL": 1.468736e10,
}


def _sources(filed=None, listed=None):
    filed = FILED if filed is None else filed
    listed = LISTED if listed is None else listed
    return {
        "sec_source": lambda symbols, when: {
            s: filed[s] for s in symbols if s in filed
        },
        "listing_source": lambda symbols: {
            s: listed[s] for s in symbols if s in listed
        },
    }


def _by_symbol(checks):
    return {c.symbol: c for c in checks}


def test_multiclass_filers_are_flagged_and_controls_are_not():
    checks = _by_symbol(
        audit(["IBKR", "EE", "KNTK", "CINF", "AAPL"], as_of=AS_OF, **_sources())
    )

    assert checks["IBKR"].verdict is Verdict.MISMATCH
    assert checks["EE"].verdict is Verdict.MISMATCH
    assert checks["KNTK"].verdict is Verdict.MISMATCH

    # The controls are the whole argument: price * shares is right when the
    # share count is right, so these must stay clean or the guard is noise.
    assert checks["CINF"].verdict is Verdict.AGREES
    assert checks["AAPL"].verdict is Verdict.AGREES


def test_misscale_reports_the_factor_an_operator_acts_on():
    """IBKR's market cap is ~3.9x too small, and that is the number to print."""
    check = _by_symbol(audit(["IBKR"], as_of=AS_OF, **_sources()))["IBKR"]
    assert check.ratio == pytest.approx(0.2648, abs=1e-3)
    assert check.misscale == pytest.approx(3.776, abs=1e-2)


def test_an_uncovered_name_is_unchecked_not_clean():
    """The failure mode that would matter most: silence reading as agreement.

    Both directions of "missing" are exercised, because they take different
    branches and either one silently passing would be the bug this guards.
    """
    filed = {**FILED, "FILEDONLY": 5.0e8}
    checks = _by_symbol(
        audit(
            ["IBKR", "FILEDONLY", "UNKNOWN"],
            as_of=AS_OF,
            **_sources(filed=filed),
        )
    )

    # Known to the filing, absent from the listing source.
    assert checks["FILEDONLY"].verdict is Verdict.UNCHECKED
    assert "not covered by the listing source" in (checks["FILEDONLY"].reason or "")

    # Absent from both.
    assert checks["UNKNOWN"].verdict is Verdict.UNCHECKED
    assert "no filing share count" in (checks["UNKNOWN"].reason or "")

    assert all(c.verdict is not Verdict.AGREES for c in checks.values() if c.symbol != "IBKR")


def test_a_dead_listing_source_does_not_break_the_scan():
    """A provider outage degrades to UNCHECKED for every name, and does not raise."""

    def exploding(symbols):
        raise RuntimeError("finnhub is down")

    checks = audit(
        ["IBKR", "CINF"],
        as_of=AS_OF,
        listing_source=exploding,
        sec_source=_sources()["sec_source"],
    )
    assert [c.verdict for c in checks] == [Verdict.UNCHECKED, Verdict.UNCHECKED]
    assert all("unavailable" in (c.reason or "") for c in checks)


def test_unchecked_names_are_always_announced():
    """An unverified shortlist must say so; an absent note reads as a pass."""
    notes = notes_for(audit(["NEWCO"], as_of=AS_OF, **_sources()))
    assert any("unverified" in n for n in notes)
    assert any("NOT a clean bill" in n for n in notes)


def test_notes_name_the_mismatch_and_say_what_it_costs():
    notes = notes_for(audit(["IBKR", "CINF"], as_of=AS_OF, **_sources()))
    mismatch = [n for n in notes if n.startswith("IBKR")]
    assert len(mismatch) == 1
    text = mismatch[0]
    # The operator needs three things: which name, how wrong, and that it hits
    # every market-cap ratio rather than just the one they happen to be reading.
    assert "3.8x" in text or "3.777" in text or "understated" in text
    assert "E/P" in text and "OCF/P" in text
    # A clean control never generates a line.
    assert not [n for n in notes if n.startswith("CINF")]


def test_a_clean_shortlist_produces_no_notes_at_all():
    notes = notes_for(audit(["CINF", "AAPL"], as_of=AS_OF, **_sources()))
    assert notes == []


def test_band_edges_are_inclusive_on_the_agreeing_side():
    low, high = PLAUSIBLE_BAND
    filed = {"LOW": low * 1e9, "HIGH": high * 1e9, "OUT": (low - 0.01) * 1e9}
    listed = {"LOW": 1e9, "HIGH": 1e9, "OUT": 1e9}
    checks = _by_symbol(
        audit(["LOW", "HIGH", "OUT"], as_of=AS_OF, **_sources(filed, listed))
    )
    assert checks["LOW"].verdict is Verdict.AGREES
    assert checks["HIGH"].verdict is Verdict.AGREES
    assert checks["OUT"].verdict is Verdict.MISMATCH


def test_empty_shortlist_costs_nothing():
    """No surfaced names means no API calls, not an empty request."""

    def must_not_be_called(symbols):  # pragma: no cover - asserts by exploding
        raise AssertionError("the listing source was called for an empty shortlist")

    assert audit([], listing_source=must_not_be_called) == []


def test_ratio_is_none_when_a_count_is_missing():
    check = ShareCountCheck("X", Verdict.UNCHECKED, None, 1.0)
    assert check.ratio is None
    assert check.misscale is None
