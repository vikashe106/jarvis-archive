"""Circuit breakers and kill switches.

A tripped breaker is a successful risk-control event, not a system failure. It
does not need operator permission to fire, and it never needs permission to
reduce risk.

Two properties matter:

*Trips are sticky and persisted.* A breaker that resets itself when the process
restarts is not a breaker. State lives on disk so a crash-and-restart loop
cannot launder a halt into a fresh start.

*Resetting is a human act.* Automatic re-arming would let a transient condition
oscillate the system in and out of trading during exactly the conditions that
tripped it. Time-based breakers (daily loss) expire on their own schedule;
integrity breakers do not.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from jarvis.core.clock import ensure_aware, to_et, utc_now
from jarvis.core.enums import CircuitBreakerReason

# The one place risk state lives on disk.
#
# It is defined here rather than in each caller because it was previously
# spelled out in the CLI alone, and every other consumer constructed a fresh
# `RiskState()` instead of loading it. That meant an operator running
# `jarvis stop-trading` wrote a halt that nothing else ever read: the CLI
# printed "TRADING HALTED. New entries are blocked", the scheduler's
# circuit-breaker job went on reporting `new risk blocked=False`, and the
# shadow decision pipeline evaluated entries as though no halt existed.
#
# Nothing could have traded through it -- autonomy is off, no strategy is
# approved, and the risk manager refuses every proposal on other grounds. But
# the kill switch is the operator's last resort and it was not connected to the
# code that would have to obey it.
DEFAULT_STATE_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "live" / "risk_state.json"
)

# Breakers that clear on their own once the relevant period rolls over.
# Everything else requires an explicit operator reset.
_SELF_EXPIRING: dict[CircuitBreakerReason, str] = {
    CircuitBreakerReason.DAILY_LOSS_LIMIT: "day",
    CircuitBreakerReason.WEEKLY_LOSS_LIMIT: "week",
    CircuitBreakerReason.PDT_LIMIT: "day",
}


class BreakerTrip(BaseModel):
    """One breaker firing."""

    model_config = ConfigDict(frozen=True)

    reason: CircuitBreakerReason
    detail: str = ""
    tripped_at: dt.datetime = Field(default_factory=utc_now)
    tripped_by: str = "system"

    def expires_at(self) -> dt.datetime | None:
        """When a self-expiring breaker clears, in market time."""
        period = _SELF_EXPIRING.get(self.reason)
        if period is None:
            return None
        et = to_et(self.tripped_at)
        if period == "day":
            nxt = (et + dt.timedelta(days=1)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
        else:  # week: next Monday 00:00 ET
            days_ahead = 7 - et.weekday()
            nxt = (et + dt.timedelta(days=days_ahead)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
        return nxt.astimezone(dt.UTC)

    def is_active(self, now: dt.datetime | None = None) -> bool:
        expiry = self.expires_at()
        if expiry is None:
            return True
        return (ensure_aware(now) if now else utc_now()) < expiry


class RiskState(BaseModel):
    """Live risk posture: which breakers are tripped and whether trading is halted.

    `manual_halt` is the operator kill switch. It is independent of breakers so
    that clearing a breaker never accidentally clears an operator stop.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    trips: list[BreakerTrip] = Field(default_factory=list)
    manual_halt: bool = False
    manual_halt_reason: str = ""
    updated_at: dt.datetime = Field(default_factory=utc_now)

    # ---- queries ---------------------------------------------------------

    def active_trips(self, now: dt.datetime | None = None) -> tuple[BreakerTrip, ...]:
        return tuple(t for t in self.trips if t.is_active(now))

    def is_tripped(
        self, reason: CircuitBreakerReason, now: dt.datetime | None = None
    ) -> bool:
        return any(t.reason is reason for t in self.active_trips(now))

    def new_risk_blocked(self, now: dt.datetime | None = None) -> bool:
        """Any active breaker or a manual halt blocks opening new exposure."""
        return self.manual_halt or bool(self.active_trips(now))

    def blocking_reasons(self, now: dt.datetime | None = None) -> tuple[str, ...]:
        reasons: list[str] = []
        if self.manual_halt:
            reasons.append(f"manual halt: {self.manual_halt_reason or 'operator stop'}")
        for t in self.active_trips(now):
            reasons.append(f"{t.reason}: {t.detail}" if t.detail else str(t.reason))
        return tuple(reasons)

    def exits_allowed(self) -> bool:
        """Exits and risk reduction are always permitted.

        A halt that also blocked exits would trap the portfolio in exactly the
        conditions that caused the halt.
        """
        return True

    # ---- mutation --------------------------------------------------------

    def trip(
        self,
        reason: CircuitBreakerReason,
        detail: str = "",
        *,
        by: str = "system",
        now: dt.datetime | None = None,
    ) -> BreakerTrip:
        trip = BreakerTrip(
            reason=reason,
            detail=detail,
            tripped_by=by,
            tripped_at=ensure_aware(now) if now else utc_now(),
        )
        self.trips.append(trip)
        self.updated_at = utc_now()
        return trip

    def halt(self, reason: str, *, by: str = "operator") -> None:
        self.manual_halt = True
        self.manual_halt_reason = f"{reason} (by {by})"
        self.updated_at = utc_now()

    def resume(self, *, actor: str) -> None:
        """Lift a manual halt. Operator-only by design."""
        if actor != "operator":
            raise PermissionError(
                "only the operator may lift a manual trading halt; "
                f"actor={actor!r} refused"
            )
        self.manual_halt = False
        self.manual_halt_reason = ""
        self.updated_at = utc_now()

    def reset(
        self, reason: CircuitBreakerReason, *, actor: str
    ) -> int:
        """Clear a non-expiring breaker. Operator-only."""
        if actor != "operator":
            raise PermissionError(
                f"only the operator may reset circuit breaker {reason}; "
                f"actor={actor!r} refused"
            )
        before = len(self.trips)
        self.trips = [t for t in self.trips if t.reason is not reason]
        self.updated_at = utc_now()
        return before - len(self.trips)

    def prune_expired(self, now: dt.datetime | None = None) -> int:
        """Drop trips that have aged out of their period."""
        before = len(self.trips)
        self.trips = [t for t in self.trips if t.is_active(now)]
        return before - len(self.trips)

    # ---- persistence -----------------------------------------------------

    def save(self, path: Path) -> None:
        """Persist atomically so a crash mid-write cannot corrupt the halt state."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load_default(cls) -> RiskState:
        """Load the operator's risk state from the canonical path.

        The method production code should call. A caller that constructs a bare
        `RiskState()` gets a clean slate and will not see a halt the operator
        set, which is the failure this exists to prevent -- and it is a silent
        one, because a clean state looks exactly like a healthy one.
        """
        return cls.load(DEFAULT_STATE_PATH)

    @classmethod
    def load(cls, path: Path) -> RiskState:
        """Load persisted state.

        A corrupt or unreadable state file is itself a reason to halt: JARVIS
        cannot prove it is safe to trade, so it assumes it is not.
        """
        if not path.exists():
            return cls()
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            state = cls()
            state.trip(
                CircuitBreakerReason.STATE_INTEGRITY_UNCERTAIN,
                f"could not read risk state at {path}: {type(exc).__name__}",
            )
            return state
