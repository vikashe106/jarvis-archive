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
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path

from jarvis.core.clock import is_regular_hours, monitor_cutoff, to_et
from jarvis.core.enums import CircuitBreakerReason
from jarvis.risk.breakers import RiskState
from jarvis.risk.policy import LossLimits

__all__ = ["EquityMarks", "LossAssessment", "LossLimitMonitor", "LossStatus"]

ZERO = Decimal("0")
MONITORED_ACCOUNT = "Robinhood ****0002"


class LossDataError(ValueError):
    """Only fixed, operator-safe explanations may be shown by readiness."""


def latest_external_flow(real: Path, now: dt.datetime) -> dt.datetime | None:
    """A transfer hint invalidates a raw comparison. Never credit an inferred flow.

    A display override cannot erase a possible transfer from a safety check.
    The recorder is an early warning, not proof of complete cash-flow coverage.
    """
    from jarvis.apex.cashflows import EXTERNAL

    latest = None
    try:
        try:
            overrides = json.loads((real / "flows_overrides.json").read_bytes())
        except FileNotFoundError:
            overrides = {}
        if not isinstance(overrides, dict):
            raise ValueError
        with (real / "flows.jsonl").open(encoding="utf-8") as entries:
            for line in entries:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("account"), str):
                    raise ValueError
                if row["account"] != MONITORED_ACCOUNT:
                    continue
                stamp = dt.datetime.fromisoformat(row["ts"])
                kinds = {row["kind"], overrides.get(row["id"], row["kind"])}
                if (not stamp.tzinfo or stamp > now
                        or not kinds <= EXTERNAL | {"fee", "income", "ignore"}):
                    raise ValueError
                if kinds & EXTERNAL and (latest is None or stamp > latest):
                    latest = stamp
    except (KeyError, OSError, TypeError, ValueError, OverflowError):
        raise LossDataError("Transfer records unavailable or invalid.") from None
    return latest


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

        if equity_now is None or not equity_now.is_finite() or equity_now < ZERO:
            return LossAssessment(
                status=LossStatus.UNKNOWN,
                notes=("current equity is unavailable; no limit could be evaluated",),
            )

        def change(reference: Decimal | None, label: str) -> Decimal | None:
            if reference is None or not reference.is_finite() or reference <= ZERO:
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
    equity: Decimal | None = None
    observed_at: dt.datetime | None = None
    peak_at: dt.datetime | None = None
    account: str = ""
    basis_at: dt.datetime | None = None

    @classmethod
    def load(cls, path: Path) -> EquityMarks:
        """Decode for inspection. Only load_live can admit a production baseline."""
        marks = cls(path=path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return marks

        def decimal(key: str) -> Decimal | None:
            raw = data.get(key)
            return Decimal(str(raw)) if raw is not None else None

        def instant(key: str) -> dt.datetime | None:
            return dt.datetime.fromisoformat(data[key]) if key in data else None

        if not isinstance(data, dict):
            return marks
        try:
            marks.session_date = str(data.get("session_date") or "")
            marks.session_start = decimal("session_start")
            marks.week_start_date = str(data.get("week_start_date") or "")
            marks.week_start = decimal("week_start")
            marks.peak = decimal("peak")
            marks.equity = decimal("equity")
            marks.observed_at = instant("observed_at")
            marks.peak_at = instant("peak_at")
            marks.basis_at = instant("basis_at")
            marks.account = data.get("account", "")
        except (ValueError, TypeError, InvalidOperation, OverflowError):
            return cls(path=path)
        return marks

    @classmethod
    def load_live(cls, path: Path, now: dt.datetime) -> EquityMarks:
        """Never bootstrap from the first observation after a crash or transfer."""
        m = cls.load(path)
        if m.account != MONITORED_ACCOUNT:
            raise LossDataError("No account-verified loss baseline. Reconcile prior marks.")
        times = (m.basis_at, m.peak_at, m.observed_at)
        if any(t is None or t.tzinfo is None for t in times):
            raise LossDataError("Loss history lacks dated references.")
        if not m.basis_at <= m.peak_at <= m.observed_at <= now:
            raise LossDataError("Loss history timestamps disagree.")
        day = to_et(m.observed_at).date()
        year, week, _ = day.isocalendar()
        if (m.session_date != day.isoformat() or m.week_start_date != f"{year}-W{week:02d}"
                or not is_regular_hours(m.observed_at) or not is_regular_hours(m.peak_at)):
            raise LossDataError("Loss history session mismatch.")
        levels = (m.session_start, m.week_start, m.peak)
        if (any(v is None or not v.is_finite() or v <= ZERO for v in levels)
                or m.equity is None or not m.equity.is_finite() or m.equity < ZERO
                or max(*levels, m.equity) != m.peak
                or (m.peak_at == m.observed_at and m.equity != m.peak)):
            raise LossDataError("Loss history has missing or inconsistent balances.")
        flow = latest_external_flow(path.parent.parent / "real", now)
        if flow is not None and flow >= m.basis_at:
            raise LossDataError(f"Possible transfer on {flow.date()} requires reconciliation.")
        if m.observed_at < monitor_cutoff(now):
            raise LossDataError("Gap in monitored equity. Reconcile missing observations.")
        return m

    def assess(self, monitor: LossLimitMonitor) -> LossAssessment:
        assessment = monitor.assess(
            equity_now=self.equity,
            equity_session_start=self.session_start,
            equity_week_start=self.week_start,
            equity_peak=self.peak,
        )
        if assessment.is_breached:
            context = (
                f"{MONITORED_ACCOUNT} raw USD portfolio total {self.equity} at {self.observed_at}, "
                f"day reference {self.session_start}, week reference {self.week_start}, "
                f"peak {self.peak} at {self.peak_at}, basis {self.basis_at}. "
                "No transfer adjustment."
            )
            assessment.reasons = tuple(f"{reason}. {context}" for reason in assessment.reasons)
        return assessment

    def save(self) -> bool:
        """Return false on write failure. A monitor must never report success then."""
        payload = {
            "session_date": self.session_date,
            "session_start": str(self.session_start) if self.session_start else None,
            "week_start_date": self.week_start_date,
            "week_start": str(self.week_start) if self.week_start else None,
            "peak": str(self.peak) if self.peak is not None else None,
            "account": self.account,
            "equity": str(self.equity) if self.equity is not None else None,
            **{k: v.isoformat() for k, v in (
                ("observed_at", self.observed_at), ("peak_at", self.peak_at),
                ("basis_at", self.basis_at),
            ) if v is not None},
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.path)
            return True
        except (OSError, ValueError):
            return False

    def observe(self, equity: Decimal, now: dt.datetime) -> EquityMarks:
        """Fold in the current equity and roll the marks forward if due.

        The session mark is keyed on the Eastern trading date because that is
        what a "daily" limit means. Keying on UTC would roll the day over at
        20:00 ET and reset the limit in the middle of the after-hours session.
        """
        if not equity.is_finite() or equity < ZERO:
            raise LossDataError("Invalid equity observation.")
        if self.basis_at and self.equity == ZERO:
            raise LossDataError("Reconcile the zero balance before continuing the series.")
        if self.observed_at and now < self.observed_at:
            raise LossDataError("Out-of-order equity observation.")
        eastern = to_et(now)
        session_key = eastern.date().isoformat()
        # ISO week, so a week rolls at Monday rather than on a floating offset.
        year, week, _ = eastern.date().isocalendar()
        week_key = f"{year}-W{week:02d}"

        # A verified rolling series carries the previous close across the gap.
        # Without a verified baseline only an isolated research series is possible.
        opening = self.equity if self.basis_at is not None else equity
        if self.session_date != session_key:
            self.session_date = session_key
            self.session_start = opening
        if self.week_start_date != week_key:
            self.week_start_date = week_key
            self.week_start = opening
        if self.peak is None or equity > self.peak:
            self.peak, self.peak_at = equity, now
        self.equity, self.observed_at = equity, now
        return self
