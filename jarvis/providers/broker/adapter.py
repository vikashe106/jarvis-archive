"""Robinhood broker adapter: MCP payloads to domain objects.

The broker is authoritative. JARVIS never infers what it holds from its own
order history -- positions change outside the system (the operator trades in the
app, a resting stop fills overnight, a corporate action restates a quantity),
and believing local state over the broker is how a system double-sells.

Everything returned here carries `Provenance`, so a downstream freshness gate
can refuse to trade on a portfolio snapshot that has gone stale mid-decision.

Read-only. Order submission lives in the Execution Engine, behind the full gate
pipeline; this module has no method that places or cancels anything.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal, InvalidOperation
from typing import Any

from jarvis.core.clock import current_session, utc_now
from jarvis.core.enums import (
    DataType,
    OrderSide,
    OrderState,
    OrderType,
    Provider,
    QualityFlag,
    TimeInForce,
)
from jarvis.core.market import Quote, Tradability
from jarvis.core.orders import BrokerOrder, Execution
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.provenance import Provenance
from jarvis.providers.broker.mcp_client import RobinhoodMcpClient

ZERO = Decimal("0")


class BrokerAdapterError(RuntimeError):
    """The broker returned something JARVIS will not act on."""


def _dec(value: Any, default: Decimal | None = None) -> Decimal | None:
    """Parse a broker decimal string.

    Robinhood sends numbers as strings precisely so they survive round-tripping.
    Parsing them through float would undo that, so they go straight to Decimal.
    """
    if value is None or value == "":
        return default
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return default


def _dt(value: Any) -> dt.datetime | None:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC)


class RobinhoodBroker:
    """Read-only view of the broker, in JARVIS domain types."""

    def __init__(
        self,
        client: RobinhoodMcpClient,
        account_number: str,
    ) -> None:
        if not account_number:
            raise BrokerAdapterError(
                "no account nominated; set ROBINHOOD_ACCOUNT_NUMBER to the "
                "agentic account"
            )
        self.client = client
        self.account_number = account_number

    # -- provenance --------------------------------------------------------

    def _provenance(
        self,
        data_type: DataType,
        symbol: str | None = None,
        *,
        event_time: dt.datetime | None = None,
        flags: tuple[QualityFlag, ...] = (),
    ) -> Provenance:
        now = utc_now()
        return Provenance(
            provider=Provider.ROBINHOOD,
            data_type=data_type,
            symbol=symbol,
            # Account state has no separate event timestamp: the broker reports
            # it as of the read, so retrieval time is the honest answer.
            event_time=event_time or now,
            retrieval_time=now,
            market_session=current_session(now),
            quality_flags=flags,
        )

    # -- accounts ----------------------------------------------------------

    def get_accounts(self) -> list[dict[str, Any]]:
        payload = self.client.get_accounts() or {}
        return (payload.get("data") or payload).get("accounts", [])

    def verify_account_is_agentic(self) -> None:
        """Refuse to operate against an account JARVIS is not permitted to trade.

        Checked explicitly rather than assumed, because the nominated account
        number lives in `.env` where a typo silently points the whole system at
        a read-only account -- and the resulting failures would surface much
        later, as rejected orders.
        """
        for account in self.get_accounts():
            if account.get("account_number") == self.account_number:
                if not account.get("agentic_allowed"):
                    raise BrokerAdapterError(
                        f"account ****{self.account_number[-4:]} is not "
                        "agentic-enabled; JARVIS may only trade the agentic account"
                    )
                return
        raise BrokerAdapterError(
            f"account ****{self.account_number[-4:]} was not found on this login"
        )

    # -- portfolio ---------------------------------------------------------

    def get_portfolio(self, *, with_positions: bool = True) -> PortfolioState:
        payload = self.client.get_portfolio(self.account_number)
        if not isinstance(payload, dict):
            raise BrokerAdapterError("Missing portfolio response")
        data = payload.get("data", payload)
        for layer in (payload, data):
            if (not isinstance(layer, dict) or layer.get("error") or layer.get("isError")
                    or layer.get("account_number", self.account_number) != self.account_number
                    or layer.get("currency", "USD") != "USD"
                    or any(layer.get(k) for k in ("next", "next_cursor", "next_page_token", "has_more"))):
                raise BrokerAdapterError("Invalid portfolio response")
        total = _dec(data.get("total_value"))
        if total is None or not total.is_finite():
            raise BrokerAdapterError("Invalid portfolio total")

        pending = _dec(data.get("pending_deposits", ZERO))
        if pending is None or not pending.is_finite():
            raise BrokerAdapterError("Invalid pending deposit amount")
        buying_power_block = data.get("buying_power") or {}
        positions = self.get_positions() if with_positions else ()

        return PortfolioState(
            provenance=self._provenance(DataType.PORTFOLIO),
            account_number=self.account_number,
            total_value=total,
            equity_value=_dec(data.get("equity_value"), ZERO),
            cash=_dec(data.get("cash"), ZERO),
            buying_power=_dec(buying_power_block.get("buying_power"), ZERO),
            unleveraged_buying_power=_dec(
                buying_power_block.get("unleveraged_buying_power")
            ),
            crypto_value=_dec(data.get("crypto_value"), ZERO),
            options_value=_dec(data.get("options_value"), ZERO),
            pending_deposits=pending,
            currency=data.get("currency", "USD"),
            positions=positions,
            # Set only by reconcile(); a raw read is not a reconciled read.
            reconciled=False,
        )

    def get_positions(self) -> tuple[Position, ...]:
        payload = self.client.get_equity_positions(self.account_number) or {}
        data = payload.get("data") or payload
        rows = data.get("positions", [])

        positions: list[Position] = []
        for row in rows:
            symbol = row.get("symbol")
            if not symbol:
                continue
            quantity = _dec(row.get("quantity"), ZERO)
            if quantity == ZERO:
                continue
            positions.append(
                Position(
                    provenance=self._provenance(DataType.POSITION, symbol),
                    symbol=symbol,
                    quantity=quantity,
                    average_buy_price=_dec(row.get("average_buy_price")),
                    shares_available_for_sells=_dec(
                        row.get("shares_available_for_sells")
                    ),
                    shares_held_for_sells=_dec(row.get("shares_held_for_sells"), ZERO),
                    shares_held_for_grants=_dec(
                        row.get("shares_held_for_stock_grants"), ZERO
                    ),
                    shares_held_for_options=_dec(
                        row.get("shares_held_for_options_events"), ZERO
                    ),
                    shares_held_for_transfer=_dec(
                        row.get("shares_held_for_asset_transfer"), ZERO
                    ),
                    intraday_quantity=_dec(row.get("intraday_quantity"), ZERO),
                    side=row.get("type", "long"),
                )
            )
        return tuple(positions)

    # -- quotes ------------------------------------------------------------

    def get_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        if not symbols:
            return {}
        payload = self.client.get_equity_quotes(symbols) or {}
        data = payload.get("data") or payload

        quotes: dict[str, Quote] = {}
        for entry in data.get("results", []):
            quote = entry.get("quote") or {}
            symbol = quote.get("symbol")
            if not symbol:
                continue

            # Freshness is measured from the venue timestamp, not from now. A
            # quote fetched a second ago whose last tick is ten minutes old is
            # ten minutes stale, and the risk manager must see that.
            trade_time = _dt(quote.get("venue_last_trade_time"))
            extended_time = _dt(quote.get("venue_last_non_reg_trade_time"))
            event_time = max(
                [t for t in (trade_time, extended_time) if t], default=utc_now()
            )

            close_block = entry.get("close") or {}
            flags: list[QualityFlag] = []
            if not quote.get("has_traded", True):
                flags.append(QualityFlag.NOT_TRADED_TODAY)
            if (quote.get("state") or "active").lower() != "active":
                flags.append(QualityFlag.HALTED)

            quotes[symbol] = Quote(
                provenance=self._provenance(
                    DataType.QUOTE, symbol, event_time=event_time, flags=tuple(flags)
                ),
                symbol=symbol,
                bid=_dec(quote.get("bid_price")),
                ask=_dec(quote.get("ask_price")),
                last_trade_price=_dec(quote.get("last_trade_price")),
                last_trade_time=trade_time,
                last_extended_price=_dec(quote.get("last_non_reg_trade_price")),
                last_extended_time=extended_time,
                previous_close=_dec(
                    close_block.get("price") or quote.get("previous_close")
                ),
                adjusted_previous_close=_dec(quote.get("adjusted_previous_close")),
                has_traded=bool(quote.get("has_traded", True)),
                state=quote.get("state", "active"),
            )
        return quotes

    # -- orders ------------------------------------------------------------

    _ORDER_TYPES = {
        "market": OrderType.MARKET,
        "limit": OrderType.LIMIT,
    }

    def _order_type(self, row: dict[str, Any]) -> OrderType:
        """Recover the user-facing order type from type plus trigger.

        The broker reports a stop order as type=market with trigger=stop and a
        stop_price, so reading `type` alone would classify a protective stop as
        a plain market order -- and JARVIS would then think it holds no
        protection.
        """
        base = self._ORDER_TYPES.get((row.get("type") or "").lower(), OrderType.MARKET)
        if (row.get("trigger") or "").lower() == "stop" or row.get("stop_price"):
            return OrderType.STOP_LIMIT if base is OrderType.LIMIT else OrderType.STOP_MARKET
        return base

    def get_open_orders(self, symbol: str | None = None) -> tuple[BrokerOrder, ...]:
        filters: dict[str, Any] = {}
        if symbol:
            filters["symbol"] = symbol.upper()
        payload = self.client.get_equity_orders(self.account_number, **filters) or {}
        data = payload.get("data") or payload

        orders: list[BrokerOrder] = []
        for row in data.get("orders", []):
            try:
                state = OrderState(row.get("state", "confirmed"))
            except ValueError:
                continue
            if not state.is_open:
                continue

            executions = tuple(
                Execution(
                    quantity=_dec(e.get("quantity"), ZERO),
                    price=_dec(e.get("price"), ZERO),
                    timestamp=_dt(e.get("timestamp")) or utc_now(),
                )
                for e in row.get("executions", [])
                if _dec(e.get("quantity")) and _dec(e.get("price"))
            )

            orders.append(
                BrokerOrder(
                    provenance=self._provenance(DataType.ORDER, row.get("symbol")),
                    order_id=row.get("id", ""),
                    symbol=row.get("symbol", ""),
                    side=OrderSide(row.get("side", "buy")),
                    order_type=self._order_type(row),
                    state=state,
                    quantity=_dec(row.get("quantity")),
                    cumulative_quantity=_dec(row.get("cumulative_quantity"), ZERO),
                    limit_price=_dec(row.get("price")),
                    stop_price=_dec(row.get("stop_price")),
                    average_price=_dec(row.get("average_price")),
                    fees=_dec(row.get("fees"), ZERO),
                    time_in_force=TimeInForce(row.get("time_in_force", "gfd")),
                    placed_agent=row.get("placed_agent"),
                    created_at=_dt(row.get("created_at")),
                    last_transaction_at=_dt(row.get("last_transaction_at")),
                    executions=executions,
                )
            )
        return tuple(orders)

    # -- tradability -------------------------------------------------------

    def get_tradability(self, symbols: list[str]) -> dict[str, Tradability]:
        if not symbols:
            return {}
        results: dict[str, Tradability] = {}
        # The broker caps this call at ten symbols.
        for i in range(0, len(symbols), 10):
            batch = symbols[i : i + 10]
            payload = self.client.get_equity_tradability(self.account_number, batch) or {}
            data = payload.get("data") or payload
            for row in data.get("results", []):
                symbol = row.get("symbol")
                if not symbol:
                    continue
                account_types = row.get("account_type_tradabilities") or []
                account_tradable: bool | None = None
                if account_types:
                    account_tradable = any(
                        entry.get("account_type_tradability") == "tradable"
                        for entry in account_types
                    )
                results[symbol] = Tradability(
                    provenance=self._provenance(DataType.TRADABILITY, symbol),
                    symbol=symbol,
                    tradeable=bool(row.get("tradeable")),
                    state=row.get("state", "active"),
                    fractional=row.get("fractional_tradability") == "tradable",
                    extended_hours_fractional=bool(
                        row.get("extended_hours_fractional_tradability")
                    ),
                    all_day_tradable=row.get("all_day_tradability") == "tradable",
                    short_selling_tradable=row.get("short_selling_tradability")
                    == "tradable",
                    account_type_tradable=account_tradable,
                )
        return results
