"""Persisted exit plans, so the monitor has something to check against.

`PositionMonitor` evaluates a position against its plan and escalates when there
is none. Run against the real account it escalates everything, because plans
lived only inside a `TradeProposal` and nothing outside a single decision ever
saw them. The positions in that account were opened before JARVIS existed, so it
has no record of why any of them were entered or where they were meant to be
closed -- and a position whose exit was never decided is held because closing it
was never planned.

This is the store that fixes it. It is deliberately small and deliberately
awkward in one specific way.

**Stops may only ratchet.** Every write goes through `ExitPlan.tighten_to`,
which refuses any move that loosens protection. There is no argument that
bypasses it and no method that replaces a plan wholesale while keeping the
symbol -- widening a stop because a trade is losing is the single most reliable
way to turn a small loss into an account-ending one, and it is prohibited at the
type level rather than left to discipline. Removing a plan entirely is possible
only by closing the position it belongs to, which is a different act with a
different record.

**Writes are attributed and timestamped.** Every plan carries who set it and
when, and the history of a symbol's plans is kept rather than overwritten. If a
stop moved, the record says when and in which direction, which is the question
anyone asks afterwards.

**Nothing here can trade.** It stores intentions. Acting on one is the execution
engine's job, and the store holds no broker and no reference to one.

**A plan for a position that no longer exists is not deleted automatically.**
It is reported as orphaned. Silently discarding it would erase the evidence of
how a closed position was managed, and that evidence is the whole point of
keeping the record.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from jarvis.core.clock import ensure_aware, utc_now
from jarvis.core.signals import ExitPlan

__all__ = ["ExitPlanRecord", "ExitPlanStore", "PlanAuthorityError"]


class PlanAuthorityError(PermissionError):
    """An attempt to change a plan in a way that is not permitted."""


@dataclass(frozen=True)
class ExitPlanRecord:
    """One version of one symbol's plan, with who set it and when."""

    symbol: str
    plan: ExitPlan
    actor: str
    at: dt.datetime
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "actor": self.actor,
            "at": self.at.isoformat(),
            "note": self.note,
            "stop_price": (
                str(self.plan.stop_price) if self.plan.stop_price is not None else None
            ),
            "target_price": (
                str(self.plan.target_price)
                if self.plan.target_price is not None
                else None
            ),
            "time_stop": (
                self.plan.time_stop.isoformat() if self.plan.time_stop else None
            ),
            "trailing_pct": (
                str(self.plan.trailing_pct)
                if self.plan.trailing_pct is not None
                else None
            ),
            "is_long": self.plan.is_long,
            "invalidation_note": self.plan.invalidation_note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExitPlanRecord:
        def decimal(key: str) -> Decimal | None:
            raw = data.get(key)
            return Decimal(str(raw)) if raw is not None else None

        time_stop = data.get("time_stop")
        return cls(
            symbol=str(data["symbol"]).upper(),
            plan=ExitPlan(
                stop_price=decimal("stop_price"),
                target_price=decimal("target_price"),
                time_stop=(
                    ensure_aware(dt.datetime.fromisoformat(time_stop))
                    if time_stop
                    else None
                ),
                trailing_pct=decimal("trailing_pct"),
                is_long=bool(data.get("is_long", True)),
                invalidation_note=str(data.get("invalidation_note") or ""),
            ),
            actor=str(data.get("actor") or "unknown"),
            at=ensure_aware(dt.datetime.fromisoformat(data["at"])),
            note=str(data.get("note") or ""),
        )


@dataclass
class ExitPlanStore:
    """Exit plans by symbol, with a kept history and a ratchet-only rule."""

    path: Path
    _records: list[ExitPlanRecord] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self._load()

    # -- persistence -------------------------------------------------------

    def _load(self) -> None:
        self._records = []
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                self._records.append(ExitPlanRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, ValueError):
                # A truncated final line from an interrupted write. The records
                # before it are still good, and losing the newest plan is
                # better than refusing to load any of them.
                continue

    def _append(self, record: ExitPlanRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
        self._records.append(record)

    # -- reading -----------------------------------------------------------

    def current(self, symbol: str) -> ExitPlan | None:
        """The plan in force for a symbol, or None."""
        record = self._current_record(symbol)
        return record.plan if record else None

    def _current_record(self, symbol: str) -> ExitPlanRecord | None:
        key = symbol.strip().upper()
        matches = [r for r in self._records if r.symbol == key]
        return matches[-1] if matches else None

    def all_current(self) -> dict[str, ExitPlan]:
        """Every symbol's plan in force, for handing to the monitor."""
        out: dict[str, ExitPlan] = {}
        for record in self._records:
            out[record.symbol] = record.plan
        return out

    def history(self, symbol: str) -> list[ExitPlanRecord]:
        """Every version of a symbol's plan, oldest first.

        Kept rather than overwritten: if a stop moved, the question anyone asks
        afterwards is when and in which direction.
        """
        key = symbol.strip().upper()
        return [r for r in self._records if r.symbol == key]

    def orphaned(self, held_symbols: set[str]) -> list[str]:
        """Plans for symbols no longer held.

        Reported rather than deleted. Discarding them silently would erase the
        evidence of how a closed position was managed.
        """
        held = {s.strip().upper() for s in held_symbols}
        return sorted({r.symbol for r in self._records} - held)

    def unprotected(self, held_symbols: set[str]) -> list[str]:
        """Held symbols with no plan on record."""
        planned = {r.symbol for r in self._records}
        return sorted({s.strip().upper() for s in held_symbols} - planned)

    # -- writing -----------------------------------------------------------

    def set_plan(
        self,
        symbol: str,
        plan: ExitPlan,
        *,
        actor: str,
        note: str = "",
    ) -> ExitPlanRecord:
        """Record a plan. Refuses to loosen an existing stop.

        `actor` must be `operator`. A strategy or a model may propose an exit
        plan on a new position through the pipeline, where it is gated; changing
        the plan on a position already held is an operator act, because the
        pressure to widen a stop arrives exactly when a trade is going badly and
        that is precisely when no automated system should be able to do it.
        """
        if actor != "operator":
            raise PlanAuthorityError(
                f"only an operator may set an exit plan on a held position; "
                f"actor={actor!r}. The pressure to move a stop arrives when a "
                "trade is going badly, which is when no automated caller should "
                "be able to."
            )

        key = symbol.strip().upper()
        existing = self.current(key)
        if existing is not None and existing.stop_price is not None:
            if plan.stop_price is None:
                raise PlanAuthorityError(
                    f"refusing to remove the stop on {key}: a plan may be "
                    "tightened but never weakened, and removing a stop is the "
                    "weakest possible move"
                )
            # Raises ValueError if this loosens protection. Reusing the type's
            # own rule rather than re-implementing it here means there is one
            # place the ratchet is defined.
            existing.tighten_to(plan.stop_price)

        record = ExitPlanRecord(
            symbol=key, plan=plan, actor=actor, at=utc_now(), note=note
        )
        self._append(record)
        return record

    def render(self, held_symbols: set[str] | None = None) -> str:
        current = self.all_current()
        lines = ["EXIT PLANS", "=" * 66]
        if not current:
            lines.append("  none on record")
        for symbol, plan in sorted(current.items()):
            stop = plan.stop_price if plan.stop_price is not None else "-"
            target = plan.target_price if plan.target_price is not None else "-"
            when = f"{plan.time_stop:%Y-%m-%d}" if plan.time_stop else "-"
            lines.append(
                f"  {symbol:<8}stop {stop!s:>10}  target {target!s:>10}  by {when}"
            )
        if held_symbols is not None:
            missing = self.unprotected(held_symbols)
            orphans = self.orphaned(held_symbols)
            if missing:
                lines += [
                    "",
                    f"  NO PLAN ON RECORD: {', '.join(missing)}",
                    "  The monitor escalates these rather than closing them: a"
                    " fault in",
                    "  plan loading must not be able to liquidate a book.",
                ]
            if orphans:
                lines += ["", f"  plans for names no longer held: {', '.join(orphans)}"]
        return "\n".join(lines)
