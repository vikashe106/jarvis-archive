"""Order intents, broker orders, and fills.

An `OrderIntent` is what JARVIS wants to do. It is deliberately not executable
on its own: only the Execution Engine turns an intent into a broker call, and
only after every gate in the pipeline has passed. Constructing an intent has no
side effects, which is what lets the research and shadow layers exercise the
full decision path without touching money.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic import ValidationError as PydanticValidationError

from jarvis.core.clock import ensure_aware, utc_now
from jarvis.core.enums import (
    MarketSession,
    OrderSide,
    OrderState,
    OrderType,
    TimeInForce,
)
from jarvis.core.provenance import Provenanced

ZERO = Decimal("0")

# Sessions in which the broker will accept each order type. Market and stop
# orders are regular-hours only; extended and overnight sessions accept limit
# orders exclusively. Tagging a market order to an extended session is rejected
# upstream, and tagging it `regular_hours` after close silently queues it to the
# next open -- an execution surprise JARVIS must never create by accident.
SESSION_ORDER_TYPES: dict[MarketSession, frozenset[OrderType]] = {
    MarketSession.REGULAR: frozenset(
        {
            OrderType.MARKET,
            OrderType.LIMIT,
            OrderType.STOP_MARKET,
            OrderType.STOP_LIMIT,
        }
    ),
    MarketSession.PRE_MARKET: frozenset({OrderType.LIMIT}),
    MarketSession.AFTER_HOURS: frozenset({OrderType.LIMIT}),
    MarketSession.OVERNIGHT: frozenset({OrderType.LIMIT}),
    MarketSession.CLOSED: frozenset(),
}


class OrderValidationError(ValueError):
    """An intent that the broker would reject, caught before it is sent.

    Every invalid-order path raises exactly this type. Pydantic would otherwise
    wrap field validators in its own `ValidationError`, which would force the
    execution engine to catch a library exception to handle a domain rule.
    """


class OrderIntent(BaseModel):
    """A fully specified, not-yet-submitted order."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: Decimal | None = None
    dollar_amount: Decimal | None = None
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    time_in_force: TimeInForce = TimeInForce.GFD
    session: MarketSession = MarketSession.REGULAR

    # Idempotency key. Re-sent unchanged on transport retries so a timeout
    # cannot become a duplicate position.
    client_ref_id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    # Attribution, carried all the way to the journal.
    strategy_id: str | None = None
    strategy_version: str | None = None
    signal_id: str | None = None
    reason: str = ""
    created_at: dt.datetime = Field(default_factory=utc_now)

    def __init__(self, **data: Any) -> None:
        """Surface every construction failure as `OrderValidationError`."""
        try:
            super().__init__(**data)
        except PydanticValidationError as exc:
            messages = "; ".join(
                str(err.get("msg", "")).removeprefix("Value error, ")
                for err in exc.errors()
            )
            raise OrderValidationError(messages or str(exc)) from exc

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("created_at")
    @classmethod
    def _aware(cls, v: dt.datetime) -> dt.datetime:
        return ensure_aware(v)

    @model_validator(mode="after")
    def _validate(self) -> OrderIntent:
        if (self.quantity is None) == (self.dollar_amount is None):
            raise OrderValidationError(
                "exactly one of quantity or dollar_amount must be set"
            )
        if self.quantity is not None and self.quantity <= ZERO:
            raise OrderValidationError(f"quantity must be positive, got {self.quantity}")
        if self.dollar_amount is not None:
            if self.dollar_amount <= ZERO:
                raise OrderValidationError(
                    f"dollar_amount must be positive, got {self.dollar_amount}"
                )
            if self.order_type is not OrderType.MARKET:
                raise OrderValidationError(
                    "dollar_amount orders must be type=market"
                )
        needs_limit = self.order_type in {OrderType.LIMIT, OrderType.STOP_LIMIT}
        if needs_limit and (self.limit_price is None or self.limit_price <= ZERO):
            raise OrderValidationError(
                f"{self.order_type} requires a positive limit_price"
            )
        needs_stop = self.order_type in {OrderType.STOP_MARKET, OrderType.STOP_LIMIT}
        if needs_stop and (self.stop_price is None or self.stop_price <= ZERO):
            raise OrderValidationError(
                f"{self.order_type} requires a positive stop_price"
            )

        allowed = SESSION_ORDER_TYPES.get(self.session, frozenset())
        if self.order_type not in allowed:
            raise OrderValidationError(
                f"{self.order_type} is not accepted in session {self.session}; "
                f"allowed: {sorted(t.value for t in allowed) or 'none'}"
            )

        # Fractional and notional orders are regular-hours only, regardless of
        # what the symbol's extended-hours fractional flag says.
        if self.session is not MarketSession.REGULAR:
            if self.dollar_amount is not None:
                raise OrderValidationError(
                    "notional (dollar_amount) orders are regular-hours only"
                )
            if self.quantity is not None and self.is_fractional:
                raise OrderValidationError(
                    "fractional-share orders are regular-hours only"
                )

        # Fractional quantities require a market order at this broker.
        if self.is_fractional and self.order_type is not OrderType.MARKET:
            raise OrderValidationError(
                "fractional quantities are only supported on market orders; "
                "a fractional position therefore cannot carry a broker-side "
                "protective stop"
            )
        return self

    @property
    def is_fractional(self) -> bool:
        if self.quantity is None:
            return False
        return self.quantity != self.quantity.to_integral_value()

    @property
    def is_protective(self) -> bool:
        return self.order_type in {OrderType.STOP_MARKET, OrderType.STOP_LIMIT}

    def notional_estimate(self, reference_price: Decimal | None) -> Decimal | None:
        """Best estimate of cash at risk, for sizing and capital-limit checks."""
        if self.dollar_amount is not None:
            return self.dollar_amount
        if self.quantity is None:
            return None
        price = self.limit_price or self.stop_price or reference_price
        return None if price is None else self.quantity * price

    def dedupe_key(self) -> tuple[str, str, str, str]:
        """Identity used to detect a functionally duplicate working order."""
        return (
            self.symbol,
            str(self.side),
            str(self.order_type),
            self.strategy_id or "",
        )


class Execution(BaseModel):
    """A single fill against an order."""

    model_config = ConfigDict(frozen=True)

    quantity: Decimal
    price: Decimal
    timestamp: dt.datetime

    @field_validator("timestamp")
    @classmethod
    def _aware(cls, v: dt.datetime) -> dt.datetime:
        return ensure_aware(v)


class BrokerOrder(Provenanced):
    """An order as the broker reports it. The broker is authoritative."""

    model_config = ConfigDict(frozen=True)

    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    state: OrderState
    quantity: Decimal | None = None
    cumulative_quantity: Decimal = ZERO
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    average_price: Decimal | None = None
    fees: Decimal = ZERO
    time_in_force: TimeInForce = TimeInForce.GFD
    session: MarketSession = MarketSession.REGULAR
    placed_agent: str | None = None
    created_at: dt.datetime | None = None
    last_transaction_at: dt.datetime | None = None
    executions: tuple[Execution, ...] = ()
    client_ref_id: str | None = None

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("created_at", "last_transaction_at")
    @classmethod
    def _aware(cls, v: dt.datetime | None) -> dt.datetime | None:
        return None if v is None else ensure_aware(v)

    @property
    def is_open(self) -> bool:
        return self.state.is_open

    @property
    def is_stop(self) -> bool:
        return self.stop_price is not None

    @property
    def remaining_quantity(self) -> Decimal | None:
        if self.quantity is None:
            return None
        return max(ZERO, self.quantity - self.cumulative_quantity)

    @property
    def is_partially_filled(self) -> bool:
        return (
            self.cumulative_quantity > ZERO
            and self.remaining_quantity is not None
            and self.remaining_quantity > ZERO
        )

    @property
    def placed_by_jarvis(self) -> bool:
        """Orders JARVIS may manage. Operator orders are observed, not touched."""
        return self.placed_agent == "agentic"

    def realized_notional(self) -> Decimal:
        if self.average_price is not None:
            return self.cumulative_quantity * self.average_price
        return sum((e.quantity * e.price for e in self.executions), ZERO)
