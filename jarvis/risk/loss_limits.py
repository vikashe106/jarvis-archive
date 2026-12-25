"""Loss limits: the section of the risk policy that nothing enforced.

`config/risk_policy.yaml` has carried a 3% daily loss limit, a 6% weekly one, a
15% drawdown limit and a five-consecutive-loss rule since the first commit.
`CircuitBreakerReason` has `DAILY_LOSS_LIMIT`, `WEEKLY_LOSS_LIMIT` and
`DRAWDOWN_LIMIT`. `_SELF_EXPIRING` even knows that a daily loss breaker should
clear at the next session and a weekly one at the next Monday.

Every part of the machinery existed except the part that fires it. Across the
whole codebase there were two `.trip()` calls, one for a reconciliation failure
and one for an unreadable state file. Nothing ever measured a loss.

That made four hard limits decorative, in the same way `max_sector_pct` was
before sector data existed and `allow_options` was before anything read it. This
is the third instance of that shape, and the pattern is worth naming: a limit
that is declared, documented and unread is worse than an absent one, because it
is read by a human as a guarantee.

Three decisions about what this does and does not do.

**It only ever trips. It never clears.** Clearing is either the operator's act
or the calendar's -- a daily breaker expires at the next session on its own.
A monitor that could clear a breaker it set would let a portfolio oscillate in
and out of trading during exactly the conditions that tripped it.

**Not being able to measure a loss is a different condition from breaching one.**
Missing P&L returns `UNKNOWN` rather than tripping. Staleness and repeated API
failure already have their own breakers, and a loss monitor that halted on every
transient failure would be turned off within a week -- at which point it
protects nothing. What it must not do is report "no breach" when it means "no
data", so the two are distinct return values and the caller is made to handle
both.

**Equity, not cash.** A daily loss is measured against the account's total value
at the start of the session, so a position sold at a loss and a position held at
a loss count the same. Measuring realised P&L alone would let an unrealised
drawdown grow indefinitely without ever tripping, which is precisely the
behaviour a loss limit exists to prevent.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from pathlib import Path

from jarvis.core.clock import to_et
from jarvis.core.enums import CircuitBreakerReason
from jarvis.risk.breakers import RiskState
from jarvis.risk.policy import LossLimits

__all__ = ["EquityMarks", "LossAssessment", "LossLimitMonitor", "LossStatus"]

ZERO = Decimal("0")


class LossStatus(StrEnum):
    """What could be concluded about the loss limits."""

    WITHIN_LIMITS = "WITHIN_LIMITS"
    BREACHED = "BREACHED"
    # Distinct from WITHIN_LIMITS on purpose. "We did not measure a loss" and
    # "we measured no loss" are different claims, and collapsing them is how a
    # missing data feed becomes a clean bill of health.
    UNKNOWN = "UNKNOWN"


@dataclass
class LossAssessment:
    """What the monitor found, and which breakers it would trip."""

    status: LossStatus
    daily_pct: Decimal | None = None
    weekly_pct: Decimal | None = None
    drawdown_pct: Decimal | None = None
    consecutive_losses: int | None = None
    breaches: tuple[CircuitBreakerReason, ...] = field(default_factory=tuple)
    reasons: tuple[str, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_breached(self) -> bool:
        return self.status is LossStatus.BREACHED

    def render(self) -> str:
        def pct(value: Decimal | None) -> str:
            return f"{float(value) * 100:+.2f}%" if value is not None else "unknown"

        lines = [
            f"LOSS LIMITS: {self.status.value}",
            f"  daily      {pct(self.daily_pct)}",
            f"  weekly     {pct(self.weekly_pct)}",
            f"  drawdown   {pct(self.drawdown_pct)}",
            "  consecutive losses  "
            + (
                str(self.consecutive_losses)
                if self.consecutive_losses is not None
                else "unknown"
            ),
        ]
        lines += [f"  BREACH: {r}" for r in self.reasons]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


@dataclass(frozen=True)
class LossLimitMonitor:
    """Evaluates the loss section of the risk policy and trips breakers.

    Holds no broker and cannot trade. It is handed numbers and returns a
    verdict; applying that verdict to a `RiskState` is a separate, explicit
    call, so a caller cannot trip a breaker by accident simply by asking a
    question.
    """

    limits: LossLimits

    def assess(
        self,
        *,
        equity_now: Decimal | None,
        equity_session_start: Decimal | None = None,
        equity_week_start: Decimal | None = None,
        equity_peak: Decimal | None = None,
        consecutive_losses: int | None = None,
    ) -> LossAssessment:
        """Compare current equity against the reference points.

        Every reference is optional and a missing one produces UNKNOWN for that
        limit rather than a pass. A limit that cannot be evaluated has not been
        satisfied; it has not been checked, and those are different.
        """
        notes: list[str] = []
        breaches: list[CircuitBreakerReason] = []
        reasons: list[str] = []

        if equity_now is None or equity_now <= ZERO:
            return LossAssessment(
                status=LossStatus.UNKNOWN,
                notes=("current equity is unavailable; no limit could be evaluated",),
            )

        def change(reference: Decimal | None, label: str) -> Decimal | None:
            if reference is None or reference <= ZERO:
                notes.append(f"{label} reference unavailable")
                return None
            return (equity_now - reference) / reference

        daily = change(equity_session_start, "session-start equity")
        weekly = change(equity_week_start, "week-start equity")
        drawdown = change(equity_peak, "peak equity")

        def breach(
            value: Decimal | None,
            limit: Decimal,
            reason: CircuitBreakerReason,
            label: str,
        ) -> None:
            # Limits are stated as positive fractions; a loss is negative.
            if value is not None and value <= -abs(limit):
                breaches.append(reason)
                reasons.append(
                    f"{label} {float(value) * 100:+.2f}% breaches the "
                    f"{float(limit) * 100:.2f}% limit"
                )

        breach(daily, self.limits.max_daily_loss_pct,
               CircuitBreakerReason.DAILY_LOSS_LIMIT, "daily")
        breach(weekly, self.limits.max_weekly_loss_pct,
               CircuitBreakerReason.WEEKLY_LOSS_LIMIT, "weekly")
        breach(drawdown, self.limits.max_drawdown_pct,
               CircuitBreakerReason.DRAWDOWN_LIMIT, "drawdown from peak")

        if consecutive_losses is None:
            notes.append("consecutive-loss count unavailable")
        elif consecutive_losses >= self.limits.max_consecutive_losses:
            breaches.append(CircuitBreakerReason.STRATEGY_HEALTH_FAILURE)
            reasons.append(
                f"{consecutive_losses} consecutive losses reaches the limit of "
                f"{self.limits.max_consecutive_losses}"
            )

        if breaches:
            status = LossStatus.BREACHED
        elif daily is None and weekly is None and drawdown is None:
            # Nothing could be checked at all. Reporting WITHIN_LIMITS here
            # would turn a missing data feed into a clean bill of health.
            status = LossStatus.UNKNOWN
        else:
            status = LossStatus.WITHIN_LIMITS

        return LossAssessment(
            status=status,
            daily_pct=daily,
            weekly_pct=weekly,
            drawdown_pct=drawdown,
            consecutive_losses=consecutive_losses,
            breaches=tuple(breaches),
            reasons=tuple(reasons),
            notes=tuple(notes),
        )

    @staticmethod
    def apply(
        assessment: LossAssessment,
        state: RiskState,
        *,
        now: dt.datetime | None = None,
    ) -> int:
        """Trip the breakers the assessment found. Returns how many were new.

        Only ever adds. There is no path here that clears a breaker: a daily
        loss breaker expires at the next session on its own, and everything else
        needs an operator. A monitor that could clear what it set would let a
        portfolio oscillate in and out of trading during exactly the conditions
        that tripped it.

        Already-active breakers are not re-tripped, so a monitor running every
        five minutes does not accumulate ninety identical trips over a bad
        afternoon.
        """
        added = 0
        for reason, detail in zip(
            assessment.breaches, assessment.reasons, strict=False
        ):
            if state.is_tripped(reason, now):
                continue
            state.trip(reason, detail, by="loss_limit_monitor", now=now)
            added += 1
        return added


@dataclass
class EquityMarks:
    """The reference points a loss limit is measured against, persisted.

    A daily loss is a comparison, and the thing it compares to has to survive a
    restart. Holding these in memory would mean a process that restarts at
    lunchtime measures the afternoon's loss from lunchtime -- which is exactly
    the behaviour that makes a loss limit useless on the day it matters.

    Marks move forward only in the directions that cannot hide a loss. The
    session mark is set once per Eastern trading date and then left alone, so a
    falling account cannot quietly re-baseline itself. The peak only ever rises.
    """

    path: Path
    session_date: str = ""
    session_start: Decimal | None = None
    week_start_date: str = ""
    week_start: Decimal | None = None
    peak: Decimal | None = None

    @classmethod
    def load(cls, path: Path) -> EquityMarks:
        """Read marks from disk. A missing or unreadable file starts fresh.

        Unreadable is deliberately not treated as a halt here: the loss monitor
        already reports UNKNOWN when it has no references, which is the honest
        state, and `RiskState.load` covers integrity of the risk state itself.
        """
        marks = cls(path=path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return marks

        def decimal(key: str) -> Decimal | None:
            raw = data.get(key)
            return Decimal(str(raw)) if raw is not None else None

        marks.session_date = str(data.get("session_date") or "")
        marks.session_start = decimal("session_start")
        marks.week_start_date = str(data.get("week_start_date") or "")
        marks.week_start = decimal("week_start")
        marks.peak = decimal("peak")
        return marks

    def save(self) -> None:
        """Persist atomically. Never raises: losing a mark must not stop a run."""
        payload = {
            "session_date": self.session_date,
            "session_start": str(self.session_start) if self.session_start else None,
            "week_start_date": self.week_start_date,
            "week_start": str(self.week_start) if self.week_start else None,
            "peak": str(self.peak) if self.peak else None,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except (OSError, ValueError):
            pass

    def observe(self, equity: Decimal, now: dt.datetime) -> EquityMarks:
        """Fold in the current equity and roll the marks forward if due.

        The session mark is keyed on the Eastern trading date because that is
        what a "daily" limit means. Keying on UTC would roll the day over at
        20:00 ET and reset the limit in the middle of the after-hours session.
        """
        eastern = to_et(now)
        session_key = eastern.date().isoformat()
        # ISO week, so a week rolls at Monday rather than on a floating offset.
        year, week, _ = eastern.date().isocalendar()
        week_key = f"{year}-W{week:02d}"

        if self.session_date != session_key:
            self.session_date = session_key
            self.session_start = equity
        if self.week_start_date != week_key:
            self.week_start_date = week_key
            self.week_start = equity
        self.peak = equity if self.peak is None else max(self.peak, equity)
        return self
