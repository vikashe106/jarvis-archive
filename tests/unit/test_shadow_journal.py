"""The shadow journal.

The properties worth testing are about what the journal refuses to do: rewrite
history, lose a rejection, merge an outcome into the decision that preceded it,
or become a reason a trade does not happen.
"""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

import pytest

from jarvis.core.enums import (
    RegimeLabel,
    SignalDirection,
)
from jarvis.core.pipeline import GateLedger, PipelineStage
from jarvis.core.signals import ExitPlan, TradeProposal, TradeSignal
from jarvis.execution.engine import PipelineOutcome
from jarvis.execution.journal import ShadowJournal

NOW = dt.datetime(2026, 9, 2, 14, 30, tzinfo=dt.UTC)


def signal(symbol: str = "AAA") -> TradeSignal:
    return TradeSignal(
        strategy_id="swing_v1",
        strategy_version="0.1.0",
        symbol=symbol,
        direction=SignalDirection.LONG,
        signal_time=NOW,
        reference_price=Decimal("100.00"),
        expected_downside_bps=Decimal("250"),
        regime_at_signal=RegimeLabel.RISK_ON,
        features={"slope_ma_200": 0.0009},
        exit_plan=ExitPlan(stop_price=Decimal("95"), is_long=True),
        rationale="ranked 1 by slope_ma_200",
    )


def outcome(
    *, blockers: list[str] | None = None, submitted: bool = False, symbol: str = "AAA"
) -> PipelineOutcome:
    proposal = TradeProposal(
        signal=signal(symbol),
        exit_plan=ExitPlan(stop_price=Decimal("95"), is_long=True),
        shadow=not submitted,
    )
    ledger = GateLedger(proposal_id=proposal.proposal_id)
    ledger.record(PipelineStage.STRATEGY_SIGNAL, True, "ok")
    ledger.record(PipelineStage.DATA_FRESHNESS, True, "fresh")
    proposal.ledger = ledger
    result = PipelineOutcome(proposal=proposal, ledger=ledger)
    result.blockers = list(blockers or [])
    if submitted:
        result.submission_state = "SUBMITTED"
        result.final_quantity = Decimal("12")
    return result


# -- it records what happened ------------------------------------------------


def test_a_decision_is_written(tmp_path) -> None:
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome(), "shadow mode: not submitted")
    rows = journal.read_all()
    assert len(rows) == 1
    assert rows[0]["symbol"] == "AAA"
    assert rows[0]["kind"] == "decision"
    assert rows[0]["note"] == "shadow mode: not submitted"


def test_a_rejection_is_recorded_as_fully_as_an_acceptance(tmp_path) -> None:
    """A trades-only log cannot tell a pipeline that blocks everything at stage
    four from one that was never given a signal."""
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome(blockers=["risk_manager: no expected edge"]))
    row = journal.read_all()[0]
    assert row["blockers"] == ["risk_manager: no expected edge"]
    assert row["submission_state"] == "NOT_SENT"


def test_the_gate_path_is_preserved(tmp_path) -> None:
    """The journal should record the most fundamental reason a trade did not
    happen, which means recording the stages that passed before it."""
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome(blockers=["blocked"]))
    gates = journal.read_all()[0]["gates"]
    assert [g["stage"] for g in gates] == ["strategy_signal", "data_freshness"]
    assert all(g["passed"] for g in gates)


def test_the_decision_inputs_are_captured(tmp_path) -> None:
    """A shadow record is only useful later if it says what was known at the
    time, not merely what was decided."""
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome())
    row = journal.read_all()[0]
    assert row["features"] == {"slope_ma_200": 0.0009}
    assert row["regime"] == "risk_on"
    assert row["reference_price"] == "100.00"
    assert row["stop_price"] == "95"


def test_decimals_survive_as_exact_strings(tmp_path) -> None:
    """A position size that round-trips through binary floating point is no
    longer the size that was approved."""
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome(submitted=True))
    row = journal.read_all()[0]
    assert row["final_quantity"] == "12"
    assert isinstance(row["final_quantity"], str)


# -- append-only -------------------------------------------------------------


def test_entries_are_appended_never_replaced(tmp_path) -> None:
    journal = ShadowJournal(tmp_path)
    for symbol in ("AAA", "BBB", "CCC"):
        journal.record_decision(outcome(symbol=symbol))
    assert [r["symbol"] for r in journal.read_all()] == ["AAA", "BBB", "CCC"]


def test_the_journal_exposes_no_way_to_edit_or_delete(tmp_path) -> None:
    """The value of a shadow record is that it was written before the outcome
    was known. A file that can be edited afterwards will be."""
    journal = ShadowJournal(tmp_path)
    for forbidden in ("update", "delete", "remove", "edit", "rewrite", "clear"):
        assert not hasattr(journal, forbidden)


def test_an_outcome_is_a_new_line_not_a_completed_decision(tmp_path) -> None:
    """Merging them would make the decision and its result indistinguishable in
    origin, which is the distinction the record exists to preserve."""
    journal = ShadowJournal(tmp_path)
    result = outcome()
    journal.record_decision(result)
    journal.record_outcome(
        result.proposal.proposal_id,
        "AAA",
        "swing_v1",
        realised_return=-0.031,
        exit_reason="stop_loss",
        held_days=4,
    )

    rows = journal.read_all()
    assert [r["kind"] for r in rows] == ["decision", "outcome"]
    assert rows[0].get("realised_return") is None
    assert rows[1]["realised_return"] == pytest.approx(-0.031)
    # Both refer to the same decision.
    assert rows[0]["proposal_id"] == rows[1]["proposal_id"]
    assert len(journal.decisions_for(result.proposal.proposal_id)) == 2


# -- it can never block a trade ----------------------------------------------


def test_a_write_failure_is_swallowed_not_raised(tmp_path) -> None:
    """Losing a journal line is bad. Refusing to exit a position because the
    journal disk is full is worse."""
    journal = ShadowJournal(tmp_path)
    journal.root = tmp_path / "does" / "not" / "exist" / "and" / "cannot"

    # Must not raise even though the path is unwritable.
    journal.record_decision(outcome())
    journal.record_outcome("id", "AAA", "swing_v1", realised_return=0.0)


def test_a_truncated_line_does_not_poison_the_rest(tmp_path) -> None:
    """An interrupted write leaves a partial final line; the record before it
    is still good."""
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome())
    path = journal.path_for(NOW.date())
    # The month file is named by the write time, not NOW; find whichever exists.
    path = next(iter(tmp_path.glob("*.jsonl")))
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"kind": "decision", "sym')

    rows = journal.read_all()
    assert len(rows) == 1
    assert rows[0]["symbol"] == "AAA"


def test_the_journal_holds_nothing_that_could_trade(tmp_path) -> None:
    journal = ShadowJournal(tmp_path)
    for forbidden in ("submit", "broker", "client", "execution_engine", "place_order"):
        assert not hasattr(journal, forbidden)


# -- statistics --------------------------------------------------------------


def test_stats_count_decisions_and_blocks(tmp_path) -> None:
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome(blockers=["risk_manager: no edge"]))
    journal.record_decision(outcome(blockers=["risk_manager: no edge"]))
    journal.record_decision(outcome(submitted=True))

    stats = journal.stats()
    assert stats.decisions == 3
    assert stats.blocked == 2
    assert stats.submitted == 1
    assert sum(stats.by_stopping_stage.values()) == 2


def test_stats_say_plainly_when_nothing_was_submitted(tmp_path) -> None:
    """For a system with no approved strategy and a zero capital limit that is
    the correct outcome; the note distinguishes it from a broken pipeline."""
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome(blockers=["strategy is RESEARCH"]))
    text = journal.stats().render()
    assert "Nothing was submitted" in text
    assert "correct outcome" in text


def test_stats_on_an_empty_journal_do_not_raise(tmp_path) -> None:
    stats = ShadowJournal(tmp_path).stats()
    assert stats.decisions == 0
    assert stats.days_of_record == 0
    assert "SHADOW JOURNAL" in stats.render()


def test_outcomes_are_counted_separately_from_decisions(tmp_path) -> None:
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome())
    journal.record_outcome("pid", "AAA", "swing_v1", realised_return=0.02)
    stats = journal.stats()
    assert stats.decisions == 1
    assert stats.outcomes == 1


def test_the_file_is_valid_jsonl(tmp_path) -> None:
    journal = ShadowJournal(tmp_path)
    journal.record_decision(outcome())
    journal.record_decision(outcome(symbol="BBB"))
    path = next(iter(tmp_path.glob("*.jsonl")))
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    for line in lines:
        assert json.loads(line)["kind"] == "decision"
