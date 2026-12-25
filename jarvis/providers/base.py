"""Provider abstractions.

Strategy code never makes an HTTP request. It asks an interface for a typed,
provenance-carrying object, and the provider layer is responsible for caching,
rate limiting, normalisation, and quality flags.

That indirection is what makes three things possible: swapping a provider
without touching a strategy, replaying history through the same code path a
live decision uses, and proving in a test that a strategy cannot reach the
network.
"""

from __future__ import annotations

import abc
import datetime as dt
from decimal import Decimal
from typing import Protocol, runtime_checkable

from jarvis.core.enums import Provider
from jarvis.core.events import MarketEvent
from jarvis.core.market import Bar, PriceBook, Quote, Tradability
from jarvis.core.orders import BrokerOrder, OrderIntent
from jarvis.core.portfolio import PortfolioState
from jarvis.providers.errors import (  # noqa: F401 - re-exported for convenience
    ProviderAuthFailed,
    ProviderError,
    ProviderRateLimited,
    ProviderUnavailableError,
)


class BaseProvider(abc.ABC):
    """Common surface for every data source."""

    provider: Provider

    @abc.abstractmethod
    async def health_check(self) -> ProviderHealth:
        """Perform one cheap request and report status. Must never raise."""
        raise NotImplementedError

    @property
    def requires_credential(self) -> bool:
        return True


@runtime_checkable
class MarketDataProvider(Protocol):
    """Live prices and depth."""

    async def get_quotes(self, symbols: list[str]) -> dict[str, Quote]: ...

    async def get_price_book(self, symbols: list[str]) -> dict[str, PriceBook]: ...


@runtime_checkable
class HistoricalDataProvider(Protocol):
    """Historical bars for research and backtesting."""

    async def get_bars(
        self,
        symbols: list[str],
        start: dt.datetime,
        end: dt.datetime | None = None,
        interval: str = "day",
        adjustment: str = "split",
    ) -> dict[str, list[Bar]]: ...


@runtime_checkable
class FundamentalProvider(Protocol):
    """Company financials and metadata."""

    async def get_fundamentals(self, symbols: list[str]) -> dict[str, dict]: ...


@runtime_checkable
class NewsProvider(Protocol):
    """Anything that produces MarketEvents."""

    async def get_news(
        self,
        symbols: list[str] | None = None,
        since: dt.datetime | None = None,
        limit: int = 50,
    ) -> list[MarketEvent]: ...


@runtime_checkable
class MacroProvider(Protocol):
    """Economic series.

    `vintage` exists so backtests can request the data as it was known at a
    past date rather than as later revised. Macro series are revised for years,
    and using revised values in a backtest is a look-ahead bug that flatters
    every macro-conditioned strategy.
    """

    async def get_series(
        self,
        series_id: str,
        start: dt.date | None = None,
        end: dt.date | None = None,
        vintage: dt.date | None = None,
    ) -> list[tuple[dt.date, Decimal | None]]: ...


@runtime_checkable
class AlternativeDataProvider(Protocol):
    """Extension point for future alternative data (e.g. Quiver).

    Deliberately defined now and implemented by nothing. Having the seam means a
    later provider can be added without reshaping the decision layer -- and
    having it empty documents that JARVIS currently has no such data, rather
    than letting a strategy quietly assume it does.
    """

    async def get_dataset(
        self,
        dataset: str,
        symbols: list[str] | None = None,
        since: dt.date | None = None,
    ) -> list[dict]: ...


@runtime_checkable
class BrokerProvider(Protocol):
    """The broker. Authoritative for account state, orders, and tradability.

    Note what is absent: there is no `submit_order` on this Protocol taking raw
    parameters. Order submission takes a fully validated `OrderIntent`, which
    cannot be constructed without passing its own invariants, and the Execution
    Engine is the only caller.
    """

    async def get_portfolio(self) -> PortfolioState: ...

    async def get_open_orders(self) -> list[BrokerOrder]: ...

    async def get_tradability(self, symbols: list[str]) -> dict[str, Tradability]: ...

    async def review_order(self, intent: OrderIntent) -> dict: ...

    async def submit_order(self, intent: OrderIntent) -> BrokerOrder: ...

    async def cancel_order(self, order_id: str) -> bool: ...


# Imported late to avoid a circular import at module load.
from jarvis.providers.health import ProviderHealth  # noqa: E402
