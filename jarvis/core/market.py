"""Market data domain objects: quotes, bars, books, tradability.

Prices and quantities are `Decimal`, never `float`. Robinhood returns decimal
strings and fractional share quantities to six places; binary floating point
silently loses money at that precision and the errors accumulate in P&L
attribution.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from pydantic import ConfigDict, field_validator, model_validator

from jarvis.core.clock import ensure_aware
from jarvis.core.enums import QualityFlag
from jarvis.core.provenance import Provenanced

ZERO = Decimal("0")


class Quote(Provenanced):
    """A point-in-time NBBO-ish snapshot for one symbol.

    Robinhood exposes both a regular-session last trade and a non-regular
    (extended-hours) last trade with separate timestamps. Which one is "the"
    current price depends on the session, so both are kept and
    `effective_price` resolves it rather than making callers guess.
    """

    model_config = ConfigDict(frozen=True)

    symbol: str
    bid: Decimal | None = None
    ask: Decimal | None = None
    last_trade_price: Decimal | None = None
    last_trade_time: dt.datetime | None = None
    last_extended_price: Decimal | None = None
    last_extended_time: dt.datetime | None = None
    previous_close: Decimal | None = None
    adjusted_previous_close: Decimal | None = None
    has_traded: bool = True
    state: str = "active"

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("last_trade_time", "last_extended_time")
    @classmethod
    def _aware(cls, v: dt.datetime | None) -> dt.datetime | None:
        return None if v is None else ensure_aware(v)

    @property
    def effective_price(self) -> Decimal | None:
        """Most recent trade price across regular and extended sessions."""
        candidates = [
            (self.last_trade_time, self.last_trade_price),
            (self.last_extended_time, self.last_extended_price),
        ]
        dated = [(t, p) for t, p in candidates if t is not None and p is not None]
        if dated:
            return max(dated, key=lambda pair: pair[0])[1]
        return self.last_trade_price or self.last_extended_price

    @property
    def mid(self) -> Decimal | None:
        if self.bid is None or self.ask is None:
            return None
        if self.bid <= ZERO or self.ask <= ZERO:
            return None
        return (self.bid + self.ask) / Decimal(2)

    @property
    def spread(self) -> Decimal | None:
        if self.bid is None or self.ask is None:
            return None
        if self.bid <= ZERO or self.ask <= ZERO:
            return None
        return self.ask - self.bid

    @property
    def spread_bps(self) -> Decimal | None:
        """Spread in basis points of the mid. The core liquidity gate."""
        spread, mid = self.spread, self.mid
        if spread is None or mid is None or mid == ZERO:
            return None
        return (spread / mid) * Decimal(10_000)

    @property
    def is_crossed(self) -> bool:
        """Bid above ask: a broken or racing book. Never trade through it."""
        if self.bid is None or self.ask is None:
            return False
        return self.bid > self.ask > ZERO

    def quality_issues(self, max_spread_bps: Decimal) -> tuple[QualityFlag, ...]:
        """Defects that should block or downgrade use of this quote."""
        issues: list[QualityFlag] = []
        if not self.has_traded:
            issues.append(QualityFlag.NOT_TRADED_TODAY)
        if self.state and self.state.lower() != "active":
            issues.append(QualityFlag.HALTED)
        if self.is_crossed:
            issues.append(QualityFlag.CROSSED_BOOK)
        bps = self.spread_bps
        if bps is not None and bps > max_spread_bps:
            issues.append(QualityFlag.WIDE_SPREAD)
        if self.bid is None or self.ask is None:
            issues.append(QualityFlag.MISSING_FIELD)
        return tuple(issues)

    def is_tradeable_now(self, max_spread_bps: Decimal) -> bool:
        return not self.quality_issues(max_spread_bps)


class Bar(Provenanced):
    """One OHLCV bar.

    `interpolated` mirrors Robinhood's flag for synthesised gap-fill bars. Those
    carry no information and must be excluded from feature computation rather
    than treated as real observations.
    """

    model_config = ConfigDict(frozen=True)

    symbol: str
    start: dt.datetime
    interval: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal = ZERO
    interpolated: bool = False
    adjustment: str = "split"

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("start")
    @classmethod
    def _aware(cls, v: dt.datetime) -> dt.datetime:
        return ensure_aware(v)

    @model_validator(mode="after")
    def _coherent(self) -> Bar:
        if self.high < self.low:
            raise ValueError(
                f"{self.symbol} bar at {self.start.isoformat()}: high "
                f"{self.high} below low {self.low}"
            )
        if not (self.low <= self.open <= self.high):
            raise ValueError(
                f"{self.symbol} bar at {self.start.isoformat()}: open "
                f"{self.open} outside [{self.low}, {self.high}]"
            )
        if not (self.low <= self.close <= self.high):
            raise ValueError(
                f"{self.symbol} bar at {self.start.isoformat()}: close "
                f"{self.close} outside [{self.low}, {self.high}]"
            )
        if self.volume < ZERO:
            raise ValueError(f"{self.symbol}: negative volume {self.volume}")
        return self

    @property
    def typical_price(self) -> Decimal:
        return (self.high + self.low + self.close) / Decimal(3)

    @property
    def dollar_volume(self) -> Decimal:
        return self.typical_price * self.volume

    @property
    def is_usable(self) -> bool:
        """Synthetic bars are not observations."""
        return not self.interpolated


class BookLevel(Provenanced):
    model_config = ConfigDict(frozen=True)

    price: Decimal
    size: Decimal


class PriceBook(Provenanced):
    """Level 2 depth snapshot used for liquidity and market-impact checks."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    bids: tuple[tuple[Decimal, Decimal], ...] = ()
    asks: tuple[tuple[Decimal, Decimal], ...] = ()

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @property
    def best_bid(self) -> Decimal | None:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return self.asks[0][0] if self.asks else None

    def depth_within(self, side: str, pct: Decimal) -> Decimal:
        """Shares resting within `pct` of the touch on one side.

        This is the honest ceiling on how much size can be worked without
        walking the book, and it feeds the position-size liquidity cap.
        """
        levels = self.bids if side == "buy" else self.asks
        if not levels:
            return ZERO
        touch = levels[0][0]
        if touch <= ZERO:
            return ZERO
        limit = (
            touch * (Decimal(1) - pct)
            if side == "buy"
            else touch * (Decimal(1) + pct)
        )
        total = ZERO
        for price, size in levels:
            inside = price >= limit if side == "buy" else price <= limit
            if inside:
                total += size
        return total


class Tradability(Provenanced):
    """Broker-side permission to trade a symbol, per session and account.

    Robinhood is authoritative here. A symbol JARVIS believes is liquid and
    attractive is untradeable if the broker says so, and that answer varies by
    session (many names are not tradeable in the overnight session) and by
    order shape (fractional is regular-hours only).
    """

    model_config = ConfigDict(frozen=True)

    symbol: str
    tradeable: bool
    state: str = "active"
    fractional: bool = False
    extended_hours_fractional: bool = False
    all_day_tradable: bool = False
    short_selling_tradable: bool = False
    account_type_tradable: bool | None = None

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @property
    def is_open_for_business(self) -> bool:
        """Any hard 'no' from the broker overrides every other consideration."""
        if not self.tradeable:
            return False
        if self.state.lower() != "active":
            return False
        return self.account_type_tradable is not False
