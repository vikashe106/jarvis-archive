"""The shadow journal: what the system decided, and what came of it.

`ExecutionEngine` has always taken a `journal` callback and nothing ever
implemented it, so the seam existed and the record did not. That matters more
than it sounds. The strategy lifecycle requires a real shadow track record
before anything can be promoted, and a track record cannot be reconstructed
afterwards -- by then you know which way the market went, and every judgement
about what the system "would have done" is contaminated by knowing the answer.

Four properties, each of which is the reason for a design decision here rather
than a nicer one.

**Append-only, and never rewritten.** Entries are lines in a dated JSONL file.
There is no update path and no delete path. The entire value of a shadow record
is that it was written before the outcome was known, and a file that can be
edited afterwards is a file that will be, usually with the best of intentions
and a note about fixing a data glitch.

**Rejections are recorded as fully as acceptances.** A journal of the trades a
system took cannot answer the two questions that actually matter -- what the
gates saved it from, and whether the gates are so tight that nothing survives
them. A pipeline that blocks every proposal at stage four looks identical, in a
trades-only log, to a pipeline that was never given a signal.

**Realised outcomes are appended, never merged.** When a shadow position's
horizon completes, the result is written as its own line with its own timestamp,
referencing the decision by id. It does not go back and complete the original
record. Merging them would produce a file where the decision and its outcome are
indistinguishable in origin, which is precisely the distinction a shadow record
exists to preserve.

**The journal cannot influence the decision.** It is written after the pipeline
has finished and holds no reference to anything that could act. A failure to
write is logged and swallowed rather than raised: losing a journal line is bad,
and refusing to exit a position because the journal disk is full is worse.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from jarvis.core.clock import utc_now

__all__ = ["JournalEntry", "JournalStats", "ShadowJournal"]


def _plain(value: Any) -> Any:
    """JSON-safe, and lossless for the types this project decides in."""
    if isinstance(value, Decimal):
        # str, not float: a position size that round-trips through binary
        # floating point is no longer the size that was approved.
        return str(value)
    if isinstance(value, dt.datetime | dt.date):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


@dataclass(frozen=True)
class JournalEntry:
    """One decision, as it was understood at the time it was made."""

    kind: str  # "decision" | "outcome"
    proposal_id: str
    symbol: str
    strategy_id: str
    at: dt.datetime
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "proposal_id": self.proposal_id,
            "symbol": self.symbol,
            "strategy_id": self.strategy_id,
            "at": self.at.isoformat(),
            **_plain(self.payload),
        }


@dataclass
class JournalStats:
    """What the journal says about the decisions made so far."""

    decisions: int = 0
    submitted: int = 0
    blocked: int = 0
    outcomes: int = 0
    by_stopping_stage: dict[str, int] = field(default_factory=dict)
    by_strategy: dict[str, int] = field(default_factory=dict)
    first: dt.datetime | None = None
    last: dt.datetime | None = None

    @property
    def days_of_record(self) -> int:
        if self.first is None or self.last is None:
            return 0
        return (self.last - self.first).days

    def render(self) -> str:
        lines = [
            "SHADOW JOURNAL",
            "=" * 62,
            f"  decisions   {self.decisions:>7,}",
            f"  submitted   {self.submitted:>7,}",
            f"  blocked     {self.blocked:>7,}",
            f"  outcomes    {self.outcomes:>7,}",
            f"  days        {self.days_of_record:>7}",
        ]
        if self.by_stopping_stage:
            lines += ["", "  blocked at:"]
            for stage, count in sorted(
                self.by_stopping_stage.items(), key=lambda kv: -kv[1]
            ):
                lines.append(f"    {stage:<28}{count:>7,}")
        if self.decisions and not self.submitted:
            lines += [
                "",
                "  Nothing was submitted. For a system with no approved strategy",
                "  and a zero capital limit that is the correct outcome, not a",
                "  fault -- but a blocking histogram concentrated at one early",
                "  stage means later stages have never been exercised.",
            ]
        return "\n".join(lines)


class ShadowJournal:
    """Append-only record of pipeline decisions and their realised outcomes."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, date: dt.date) -> Path:
        return self.root / f"{date:%Y-%m}.jsonl"

    # -- writing -----------------------------------------------------------

    def _append(self, entry: JournalEntry) -> None:
        """Write one line. Never raises.

        A failure to journal is logged into the file's own directory as a
        side-note and otherwise swallowed. Losing a line is bad; refusing to
        exit a position because the journal disk is full is worse, and the
        journal is downstream of every decision precisely so it can never
        become a reason one does not happen.
        """
        try:
            path = self.path_for(entry.at.date())
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")
        except Exception as exc:
            # If even the error note cannot be written there is nothing further
            # to do, and raising here would defeat the entire point.
            with contextlib.suppress(Exception):
                (self.root / "_journal_errors.log").open("a", encoding="utf-8").write(
                    f"{utc_now().isoformat()} {type(exc).__name__}: {exc}\n"
                )

    def record_abstention(self, key: str, symbol: str, strategy_id: str, reason: str) -> bool:
        """Single-writer scheduled research only. No executable proposal exists."""
        if self.decisions_for(key):
            return False
        self._append(JournalEntry(
            kind="decision", proposal_id=key, symbol=symbol, strategy_id=strategy_id,
            at=utc_now(), payload={"shadow": True, "is_exit": False, "submission_state": "NOT_SENT",
                                   "note": "scheduled shadow run | synthetic abstention",
                                   "blockers": [reason], "stopped_at": "no_proposal"},
        ))
        if not self.decisions_for(key):
            raise RuntimeError("shadow abstention write failed")
        return True

    def record_decision(self, outcome: Any, note: str = "") -> None:
        """Journal a `PipelineOutcome`, whatever it decided.

        Takes the outcome structurally rather than by import, so this module
        holds no reference to the execution engine and cannot become a path
        back into it.
        """
        proposal = outcome.proposal
        signal = proposal.signal
        ledger = outcome.ledger

        gates = [
            {
                "stage": str(result.stage),
                "passed": bool(result.passed),
                "reason": str(result.reason)[:200],
            }
            for result in getattr(ledger, "results", [])
        ]
        risk = outcome.risk_decision or proposal.risk_decision

        self._append(
            JournalEntry(
                kind="decision",
                proposal_id=proposal.proposal_id,
                symbol=signal.symbol,
                strategy_id=signal.strategy_id,
                at=utc_now(),
                payload={
                    "note": note,
                    "strategy_version": signal.strategy_version,
                    "direction": str(signal.direction),
                    "signal_time": signal.signal_time,
                    "reference_price": signal.reference_price,
                    "expected_edge_bps": signal.expected_edge_bps,
                    "expected_downside_bps": signal.expected_downside_bps,
                    "regime": str(signal.regime_at_signal),
                    "features": signal.features,
                    "rationale": signal.rationale[:300],
                    "shadow": bool(proposal.shadow),
                    "is_exit": bool(outcome.is_exit),
                    "stopped_at": (
                        str(outcome.stopped_at) if outcome.stopped_at else None
                    ),
                    "blockers": list(outcome.blockers),
                    "final_quantity": outcome.final_quantity,
                    "submission_state": outcome.submission_state,
                    "risk_verdict": str(risk.verdict) if risk else None,
                    "stop_price": (
                        proposal.exit_plan.stop_price if proposal.exit_plan else None
                    ),
                    "time_stop": (
                        proposal.exit_plan.time_stop if proposal.exit_plan else None
                    ),
                    "gates": gates,
                },
            )
        )

    def record_outcome(
        self,
        proposal_id: str,
        symbol: str,
        strategy_id: str,
        *,
        realised_return: float | None = None,
        exit_reason: str = "",
        held_days: int | None = None,
        **extra: Any,
    ) -> None:
        """Append what became of a decision. A new line, never an edit.

        Merging the result into the original record would make the decision and
        its outcome indistinguishable in origin, which is exactly the
        distinction a shadow record exists to preserve.
        """
        self._append(
            JournalEntry(
                kind="outcome",
                proposal_id=proposal_id,
                symbol=symbol,
                strategy_id=strategy_id,
                at=utc_now(),
                payload={
                    "realised_return": realised_return,
                    "exit_reason": exit_reason,
                    "held_days": held_days,
                    **extra,
                },
            )
        )

    # -- reading -----------------------------------------------------------

    def read_all(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    # A truncated final line from an interrupted write. Skipped
                    # rather than fatal: the rest of the record is still good.
                    continue
        return sorted(rows, key=lambda r: r.get("at", ""))

    def decisions_for(self, proposal_id: str) -> list[dict[str, Any]]:
        return [r for r in self.read_all() if r.get("proposal_id") == proposal_id]

    def stats(self) -> JournalStats:
        stats = JournalStats()
        for row in self.read_all():
            at = row.get("at")
            when = dt.datetime.fromisoformat(at) if at else None
            if when:
                stats.first = min(stats.first or when, when)
                stats.last = max(stats.last or when, when)

            if row.get("kind") == "outcome":
                stats.outcomes += 1
                continue

            stats.decisions += 1
            strategy = str(row.get("strategy_id", "?"))
            stats.by_strategy[strategy] = stats.by_strategy.get(strategy, 0) + 1

            if row.get("submission_state") not in (None, "NOT_SENT"):
                stats.submitted += 1
            elif row.get("blockers"):
                stats.blocked += 1
                stage = row.get("stopped_at") or str(row["blockers"][0])[:40]
                stats.by_stopping_stage[stage] = (
                    stats.by_stopping_stage.get(stage, 0) + 1
                )
        return stats
