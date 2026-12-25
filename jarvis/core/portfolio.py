"""Portfolio state: positions, exposures, and the capital JARVIS may deploy.

The broker is authoritative for everything in this module. JARVIS never infers
a position from its own order history -- it reads the account and reconciles.
Positions can change outside JARVIS (the operator trades in the app, a stop
fills overnight, a corporate action restates a quantity), so believing local
state over the broker is how a system ends up double-selling.
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import ConfigDict, Field, field_validator

from jarvis.core.provenance import Provenanced

ZERO = Decimal("0")


class Position(Provenanced):
    """One open equity position as the broker reports it."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    quantity: Decimal
    average_buy_price: Decimal | None = None

    # Robinhood splits quantity into what is actually sellable right now versus
    # what is encumbered by resting sell orders, grants, or transfers. Sizing an
    # exit off `quantity` instead of `shares_available_for_sells` produces a
    # rejected order.
    shares_available_for_sells: Decimal | None = None
    shares_held_for_sells: Decimal = ZERO
    shares_held_for_grants: Decimal = ZERO
    shares_held_for_options: Decimal = ZERO
    shares_held_for_transfer: Decimal = ZERO
    intraday_quantity: Decimal = ZERO
    side: str = "long"

    # Enrichment (not broker-sourced).
    last_price: Decimal | None = None
    sector: str | None = None
    industry: str | None = None
    strategy_id: str | None = None

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @property
    def sellable_quantity(self) -> Decimal:
        """Shares that can actually be sold right now."""
        held = (
            self.shares_held_for_sells, self.shares_held_for_grants,
            self.shares_held_for_options, self.shares_held_for_transfer,
        )
        if any(q < ZERO for q in held):
            return ZERO
        remaining = self.quantity - sum(held, ZERO)
        if self.shares_available_for_sells is not None:
            remaining = min(remaining, self.shares_available_for_sells)
        return max(ZERO, remaining)

    @property
    def is_fractional(self) -> bool:
        return self.quantity != self.quantity.to_integral_value()

    @property
    def cost_basis(self) -> Decimal | None:
        if self.average_buy_price is None:
            return None
        return self.quantity * self.average_buy_price

    @property
    def market_value(self) -> Decimal | None:
        if self.last_price is None:
            return None
        return self.quantity * self.last_price

    @property
    def unrealized_pnl(self) -> Decimal | None:
        mv, cb = self.market_value, self.cost_basis
        if mv is None or cb is None:
            return None
        return mv - cb

    @property
    def unrealized_pnl_pct(self) -> Decimal | None:
        pnl, cb = self.unrealized_pnl, self.cost_basis
        if pnl is None or cb is None or cb == ZERO:
            return None
        return pnl / cb

    @property
    def overnight_quantity(self) -> Decimal:
        """Shares held from prior sessions; relevant to PDT day-trade counting."""
        return self.quantity - self.intraday_quantity


class PortfolioState(Provenanced):
    """A complete snapshot of the tradable account at a point in time."""

    model_config = ConfigDict(frozen=True)

    account_number: str
    total_value: Decimal
    equity_value: Decimal = ZERO
    cash: Decimal = ZERO
    buying_power: Decimal = ZERO
    unleveraged_buying_power: Decimal | None = None
    crypto_value: Decimal = ZERO
    options_value: Decimal = ZERO
    unsettled_funds: Decimal = ZERO
    pending_deposits: Decimal = ZERO
    positions: tuple[Position, ...] = ()
    currency: str = "USD"

    # Set by the reconciler. False means broker state could not be trusted and
    # every downstream risk gate must treat exposure as unknown.
    reconciled: bool = Field(
        default=False,
        description="True only after broker positions and orders were verified.",
    )

    def position(self, symbol: str) -> Position | None:
        target = symbol.strip().upper()
        for p in self.positions:
            if p.symbol == target:
                return p
        return None

    def has_position(self, symbol: str) -> bool:
        pos = self.position(symbol)
        return pos is not None and pos.quantity != ZERO

    @property
    def long_market_value(self) -> Decimal:
        return sum(
            (p.market_value or ZERO for p in self.positions if p.quantity > ZERO),
            ZERO,
        )

    @property
    def short_market_value(self) -> Decimal:
        """Short exposure. Structurally zero: agentic accounts cannot short."""
        return sum(
            (
                abs(p.market_value or ZERO)
                for p in self.positions
                if p.quantity < ZERO
            ),
            ZERO,
        )

    @property
    def gross_exposure(self) -> Decimal:
        return self.long_market_value + self.short_market_value

    @property
    def net_exposure(self) -> Decimal:
        return self.long_market_value - self.short_market_value

    @property
    def gross_exposure_pct(self) -> Decimal | None:
        if self.total_value == ZERO:
            return None
        return self.gross_exposure / self.total_value

    @property
    def net_exposure_pct(self) -> Decimal | None:
        if self.total_value == ZERO:
            return None
        return self.net_exposure / self.total_value

    @property
    def cash_pct(self) -> Decimal | None:
        if self.total_value == ZERO:
            return None
        return self.cash / self.total_value

    def weight(self, symbol: str) -> Decimal | None:
        pos = self.position(symbol)
        if pos is None or self.total_value == ZERO:
            return None
        mv = pos.market_value
        return None if mv is None else mv / self.total_value

    def exposure_by(self, attribute: str) -> dict[str, Decimal]:
        """Aggregate market value by a position attribute, e.g. 'sector'."""
        out: dict[str, Decimal] = {}
        for p in self.positions:
            key = getattr(p, attribute, None) or "unknown"
            out[key] = out.get(key, ZERO) + (p.market_value or ZERO)
        return out

    @property
    def unpriced_positions(self) -> tuple[str, ...]:
        """Missing marks cannot provide evidence of unused capacity."""
        return tuple(
            p.symbol for p in self.positions if p.quantity != ZERO
            and (p.last_price is None or not p.last_price.is_finite() or p.last_price <= ZERO)
        )

    def deployable_capital(self, live_capital_limit: Decimal | None) -> Decimal:
        """Capital JARVIS may actually put to work.

        The broker's buying power is a ceiling, not a permission. The operator's
        `LIVE_CAPITAL_LIMIT_USD` binds independently and is measured against
        capital already deployed, so extra buying power appearing in the account
        never widens JARVIS's mandate. An unset limit means zero, not unlimited.
        """
        if live_capital_limit is None or self.unpriced_positions:
            return ZERO
        remaining_mandate = live_capital_limit - self.gross_exposure
        return max(ZERO, min(self.buying_power, remaining_mandate))


def with_reservations(
    portfolio: PortfolioState,
    reservations: list[tuple[str, Decimal, Decimal]],
) -> PortfolioState:
    """The portfolio as COMMITTED: held positions plus opening orders that are
    resting or were sent in this run but have not filled yet.

    `reservations` are (symbol, unfilled quantity, limit price). Each becomes
    (or tops up) a position valued at its limit, and its notional is taken out
    of cash, so every entry check -- position count, cash, sector, cluster,
    beta -- sees capacity that is already spoken for. On 2026-09-24 a buy sent
    earlier in the same pass was still unfilled when the next name was gated,
    so the count read 7/8 and a ninth position was opened.

    Entry gating only. Exits must see the real book; a reservation must never
    make a risk-reducing sale look impossible. Over-counting (an order that
    filled between reads, counted twice) is deliberate: it can only refuse more.
    """
    agg: dict[str, tuple[Decimal, Decimal]] = {}
    for symbol, qty, price in reservations:
        if qty <= 0 or price is None or price <= 0:
            continue
        sym = symbol.strip().upper()
        q, notional = agg.get(sym, (Decimal("0"), Decimal("0")))
        agg[sym] = (q + qty, notional + qty * price)
    if not agg:
        return portfolio
    from jarvis.core.enums import DataType

    positions = {p.symbol: p for p in portfolio.positions}
    reserved = Decimal("0")
    for sym, (qty, notional) in agg.items():
        px = notional / qty
        held = positions.get(sym)
        if held is not None:
            positions[sym] = held.model_copy(update={"quantity": held.quantity + qty})
        else:
            positions[sym] = Position(
                provenance=portfolio.provenance.model_copy(
                    update={"data_type": DataType.POSITION, "symbol": sym}),
                symbol=sym, quantity=qty, average_buy_price=px, last_price=px,
            )
        reserved += notional
    return portfolio.model_copy(update={
        "positions": tuple(positions.values()),
        "cash": portfolio.cash - reserved,
        "equity_value": portfolio.equity_value + reserved,
    })
