"""The research ledger.

The ledger exists to make one dishonesty hard: testing a hypothesis twenty
ways, publishing the best, and forgetting the rest. These tests pin the
properties that make that visible.
"""

from __future__ import annotations

import json

import pytest

from jarvis.research.ledger import ResearchEntry, ResearchLedger


@pytest.fixture
def ledger(tmp_path) -> ResearchLedger:
    return ResearchLedger(tmp_path / "research_ledger.jsonl")


def entry(hypothesis: str, verdict: str = "reject", **kw) -> ResearchEntry:
    return ResearchEntry(hypothesis=hypothesis, verdict=verdict, **kw)


# -- append-only ------------------------------------------------------------


def test_entries_accumulate(ledger) -> None:
    ledger.append(entry("first"))
    ledger.append(entry("second"))
    assert len(ledger.read_all()) == 2


def test_rejections_are_recorded_not_discarded(ledger) -> None:
    """A failed experiment is research and stays visible."""
    ledger.append(entry("momentum works", verdict="reject"))
    assert ledger.read_all()[0]["verdict"] == "reject"


def test_a_missing_ledger_reads_as_empty(tmp_path) -> None:
    assert ResearchLedger(tmp_path / "absent.jsonl").read_all() == []


def test_a_corrupt_line_does_not_destroy_the_history(ledger) -> None:
    """One bad write must not make every prior experiment unreadable."""
    ledger.append(entry("good one"))
    with ledger.path.open("a", encoding="utf-8") as handle:
        handle.write("{ not json\n")
    ledger.append(entry("another good one"))
    assert len(ledger.read_all()) == 2


# -- adoption is gated ------------------------------------------------------


def test_adoption_requires_an_adopt_verdict(ledger) -> None:
    """Marking a rejected result as adopted must be impossible."""
    with pytest.raises(ValueError, match="adopt"):
        ledger.append(entry("looks great", verdict="reject", adopt=True))


def test_untrustworthy_results_cannot_be_adopted(ledger) -> None:
    with pytest.raises(ValueError):
        ledger.append(entry("biased universe", verdict="untrustworthy", adopt=True))


def test_an_adopt_verdict_may_be_adopted(ledger) -> None:
    ledger.append(entry("validated", verdict="adopt", adopt=True))
    assert ledger.read_all()[0]["adopt"] is True


# -- multiple testing -------------------------------------------------------


def test_hypothesis_family_testing_is_counted(ledger) -> None:
    """A family tested thirty times needs a far higher bar than one tested once."""
    for i in range(7):
        ledger.append(entry(f"Cross-sectional momentum variant {i}"))
    ledger.append(entry("Mean reversion"))
    assert ledger.count_tests_of("Cross-sectional momentum") == 7
    assert ledger.count_tests_of("Mean reversion") == 1


def test_verdict_summary_counts_outcomes(ledger) -> None:
    ledger.append(entry("a", verdict="reject"))
    ledger.append(entry("b", verdict="reject"))
    ledger.append(entry("c", verdict="untrustworthy"))
    assert ledger.summary() == {"reject": 2, "untrustworthy": 1}


# -- content ----------------------------------------------------------------


def test_caveats_survive_the_round_trip(ledger) -> None:
    """The reason a result is untrustworthy must outlive the session."""
    ledger.append(
        entry(
            "momentum",
            verdict="untrustworthy",
            caveats=["universe was hand-picked with hindsight"],
        )
    )
    assert "hand-picked" in ledger.read_all()[0]["caveats"][0]


def test_entries_are_valid_jsonl(ledger) -> None:
    ledger.append(entry("a"))
    ledger.append(entry("b"))
    for line in ledger.path.read_text(encoding="utf-8").splitlines():
        json.loads(line)


def test_cost_assumptions_are_recorded(ledger) -> None:
    """A result is only reproducible if the costs charged are known."""
    ledger.append(entry("a", cost_assumptions={"assumed_spread_bps": 10.0}))
    assert ledger.read_all()[0]["cost_assumptions"]["assumed_spread_bps"] == 10.0
