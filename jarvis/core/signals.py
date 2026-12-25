"""Signals, proposals, and risk decisions.

A `TradeSignal` is a strategy's opinion. A `TradeProposal` is that opinion after
sizing, gating, and risk review. Only a proposal can become an order, and only
through the Execution Engine.

Every signal must state its expected edge *and* its expected downside before it
is allowed to compete for capital. A strategy that cannot say what it expects to
lose has not finished thinking, and it cannot be compared against holding cash.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from jarvis.core.clock import ensure_aware, utc_now
from jarvis.core.enums import (
    RegimeLabel,
    RiskVerdict,
    SignalDirection,
    StrEnum,
)
from jarvis.core.orders import OrderIntent
from jarvis.core.pipeline import GateLedger

ZERO = Decimal("0")


class ExitReason(StrEnum):
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    TIME_STOP = "time_stop"
    THESIS_INVALIDATED = "thesis_invalidated"
    REGIME_DETERIORATION = "regime_deterioration"
    CATALYST_EXPIRED = "catalyst_expired"
    TRAILING_STOP = "trailing_stop"
    RISK_REDUCTION = "risk_reduction"
    STRATEGY_PAUSED = "strategy_paused"
    CIRCUIT_BREAKER = "circuit_breaker"
    MANUAL = "manual"


class ExitPlan(BaseModel):
    """The predetermined way out of a position, decided before entering it.

    Stops may only ratchet toward the entry-favourable direction. `tighten_to`
    enforces that, so a trailing rule cannot become a way of giving a losing
    trade more room.
    """

    model_config = ConfigDict(frozen=True)

    stop_price: Decimal | None = None
    target_price: Decimal | None = None
    time_stop: dt.datetime | None = None
    trailing_pct: Decimal | None = None
    invalidation_note: str = ""
    is_long: bool = True

    @field_validator("time_stop")
    @classmethod
    def _aware(cls, v: dt.datetime | None) -> dt.datetime | None:
        return None if v is None else ensure_aware(v)

    def tighten_to(self, new_stop: Decimal) -> ExitPlan:
        """Move the stop, refusing any move that loosens protection.

        For a long position a stop may only move up. Widening a stop because a
        trade is losing is the single most reliable way to convert a small loss
        into an account-ending one, so it is prohibited at the type level rather
        than left to strategy discipline.
        """
        if self.stop_price is not None:
            loosening = (
                new_stop < self.stop_price if self.is_long else new_stop > self.stop_price
            )
            if loosening:
                raise ValueError(
                    f"refusing to widen stop from {self.stop_price} to {new_stop} "
                    f"on a {'long' if self.is_long else 'short'} position"
                )
        return self.model_copy(update={"stop_price": new_stop})

    def risk_per_share(self, entry: Decimal) -> Decimal | None:
        if self.stop_price is None:
            return None
        return abs(entry - self.stop_price)

    def reward_risk(self, entry: Decimal) -> Decimal | None:
        risk = self.risk_per_share(entry)
        if risk is None or risk == ZERO or self.target_price is None:
            return None
        return abs(self.target_price - entry) / risk


class TradeSignal(BaseModel):
    """A strategy's opinion about one symbol at one point in time."""

    model_config = ConfigDict(frozen=True)

    signal_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    strategy_id: str
    strategy_version: str
    symbol: str
    direction: SignalDirection

    # When the information the signal is based on was complete. This is the
    # timestamp point-in-time correctness is judged against, and it is NOT the
    # time the signal object happened to be constructed.
    signal_time: dt.datetime = Field(default_factory=utc_now)

    # Net of expected costs. A gross-edge number is not decision-relevant.
    expected_edge_bps: Decimal | None = None
    expected_downside_bps: Decimal | None = None
    win_probability: Decimal | None = None
    confidence: Decimal = Decimal("0.5")
    horizon: dt.timedelta | None = None

    reference_price: Decimal | None = None
    exit_plan: ExitPlan | None = None

    regime_at_signal: RegimeLabel = RegimeLabel.UNKNOWN
    catalyst_event_ids: tuple[str, ...] = ()
    features: dict[str, float] = Field(default_factory=dict)
    model_version: str | None = None
    rationale: str = ""

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("signal_time")
    @classmethod
    def _aware(cls, v: dt.datetime) -> dt.datetime:
        return ensure_aware(v)

    @field_validator("confidence")
    @classmethod
    def _unit(cls, v: Decimal) -> Decimal:
        if not (ZERO <= v <= Decimal(1)):
            raise ValueError(f"confidence must be in [0, 1], got {v}")
        return v

    @model_validator(mode="after")
    def _entries_state_downside(self) -> TradeSignal:
        """An entry signal must quantify what it expects to lose."""
        is_entry = self.direction in {SignalDirection.LONG, SignalDirection.HEDGE}
        if is_entry and self.expected_downside_bps is None and self.exit_plan is None:
            raise ValueError(
                f"entry signal {self.strategy_id}/{self.symbol} must specify "
                "expected_downside_bps or an exit_plan; a trade whose loss is "
                "unquantified cannot be sized or compared against cash"
            )
        return self

    @property
    def is_entry(self) -> bool:
        return self.direction in {SignalDirection.LONG, SignalDirection.HEDGE}

    @property
    def is_exit(self) -> bool:
        return self.direction in {SignalDirection.EXIT, SignalDirection.REDUCE}

    @property
    def edge_to_downside_ratio(self) -> Decimal | None:
        if self.expected_edge_bps is None or not self.expected_downside_bps:
            return None
        return self.expected_edge_bps / abs(self.expected_downside_bps)


class RiskDecision(BaseModel):
    """The RiskManager's verdict. Its rejection is final and unappealable."""

    model_config = ConfigDict(frozen=True)

    verdict: RiskVerdict
    reasons: tuple[str, ...] = ()
    approved_quantity: Decimal | None = None
    approved_notional: Decimal | None = None
    limits_consulted: tuple[str, ...] = ()
    at: dt.datetime = Field(default_factory=utc_now)

    @property
    def is_approved(self) -> bool:
        return self.verdict in {RiskVerdict.APPROVED, RiskVerdict.RESIZED}

    @property
    def is_rejected(self) -> bool:
        return self.verdict is RiskVerdict.REJECTED


class TradeProposal(BaseModel):
    """A signal carried through sizing and gating toward possible execution."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    proposal_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    signal: TradeSignal
    intent: OrderIntent | None = None
    risk_decision: RiskDecision | None = None
    ledger: GateLedger | None = None
    exit_plan: ExitPlan | None = None
    created_at: dt.datetime = Field(default_factory=utc_now)
    shadow: bool = True
    notes: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if self.ledger is None:
            self.ledger = GateLedger(proposal_id=self.proposal_id)

    @property
    def symbol(self) -> str:
        return self.signal.symbol

    @property
    def is_executable(self) -> bool:
        """Cheap pre-check. The authoritative gate is ledger.assert_ready()."""
        if self.intent is None or self.risk_decision is None:
            return False
        if not self.risk_decision.is_approved:
            return False
        if self.ledger is None:
            return False
        return not self.ledger.missing_pre_submission_stages()
