"""Alpaca PAPER trading account: a simulated venue for the paper runner.

Alpaca runs paper trading on its own host, `paper-api.alpaca.markets`, with
its own key pairs: paper keys are rejected by the live host and live keys by
the paper host. This module uses that separation and does not try to be
clever about it:

**The host is a constant.** `PAPER_HOST` is fixed in code; there is no setting
or argument that points this class anywhere else. The constructor checks the
HTTP client it was handed and refuses any other base URL, so a test double or a
future refactor cannot aim it at `api.alpaca.markets` (the live host).

**The account must say it is paper.** `GET /v2/account` must return an ACTIVE,
USD account whose account number has Alpaca's paper prefix ("PA"), and that is
not blocked from trading. Anything else is a refusal, and the refusal names only
the non-identifying fields it saw.

**Long-only and whole shares, like the real account.** Alpaca paper accounts
allow shorting by default. A SELL larger than the position held would open a
short, so `send` and `preview` both refuse it. Orders are whole-share DAY LIMIT
orders in the regular session only; anything else is refused rather than
approximated into a different order than the one that was gated. Margin is not
used: buying power is reported as cash, because the real account is a cash
account.

**No preview endpoint.** Alpaca has no pre-trade check, so `preview` (the
BROKER_REVIEW gate) checks what Alpaca would otherwise reject or what would
differ from the real account: asset active and tradable, account not blocked,
enough cash for a buy, enough shares for a sell. It fails closed: any error is
a failed review.

**The runner's order shape.** `open_order_legs` and `order_detail` return the
same keys the Webull adapter does (`client_order_id`, `symbol`, `side`,
`total_quantity`, `filled_quantity`, `limit_price`, `place_time` in epoch
milliseconds, `status`), so `scripts/run_paper_apex.py` needs no second code
path for reading orders.

Order submission is reachable only through `ExecutionEngine` in PAPER mode,
which checks the submitter's type against `paper_venue_types()` and its
`is_paper_venue` flag before it will call it.

Quotes (`alpaca_quotes`) come from Alpaca's free IEX feed. IEX is one exchange,
not the national best bid and offer: its spread can be wider and its quote
older than the market's, especially for less liquid names. Each quote carries
its own exchange timestamp, so the RiskManager's freshness limit sees how old
it is.
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from jarvis.core.clock import current_session, utc_now
from jarvis.core.enums import DataType, OrderSide, OrderType, Provider
from jarvis.core.market import Quote
from jarvis.core.orders import OrderIntent
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.provenance import Provenance

__all__ = [
    "DATA_HOST",
    "PAPER_ACCOUNT_PREFIX",
    "PAPER_HOST",
    "SLEEVE_KEYS",
    "AlpacaPaperBroker",
    "PaperAccountRefused",
    "alpaca_quotes",
]

#: The only trading host this module will talk to.
PAPER_HOST = "https://paper-api.alpaca.markets"
#: Market data (quotes). Read-only; cannot place orders.
DATA_HOST = "https://data.alpaca.markets"
#: Alpaca paper account numbers start with this.
PAPER_ACCOUNT_PREFIX = "PA"

#: Paper sleeve -> the Settings fields holding its key pair. Each sleeve is a
#: separate Alpaca paper account, so two books can never mix.
SLEEVE_KEYS: dict[str, tuple[str, str]] = {
    "alert": ("alpaca_paper_api_key", "alpaca_paper_api_secret"),
    "control": ("alpaca_paper_control_api_key", "alpaca_paper_control_api_secret"),
}

#: Order statuses that mean Alpaca accepted the order for handling.
ACCEPTED_STATUSES = frozenset({
    "new", "accepted", "pending_new", "accepted_for_bidding",
    "partially_filled", "filled", "done_for_day", "calculated",
})

ZERO = Decimal("0")
TIMEOUT = httpx.Timeout(15.0, connect=10.0)


class PaperAccountRefused(RuntimeError):
    """The keys or host do not lead to one unambiguous Alpaca paper account."""


def _dec(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        out = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return out if out.is_finite() else None


def _base(client: httpx.Client) -> str:
    return str(client.base_url).rstrip("/")


def _json(response: httpx.Response, what: str) -> Any:
    """The JSON body of a 2xx response. Never echoes the body on failure:
    error bodies can carry account identifiers."""
    if not 200 <= response.status_code < 300:
        raise RuntimeError(f"Alpaca paper {what} failed with HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError:
        raise RuntimeError(f"Alpaca paper {what} returned a body that is not JSON") from None


def _millis(stamp: Any) -> str | None:
    """An Alpaca RFC 3339 timestamp as epoch milliseconds (the Webull shape)."""
    if not stamp:
        return None
    try:
        text = str(stamp).replace("Z", "+00:00")
        # Alpaca sends up to nanoseconds; Python parses at most microseconds.
        # Pad or cut the fraction to exactly six digits, leaving the offset alone.
        text = re.sub(r"\.(\d+)", lambda m: "." + m.group(1)[:6].ljust(6, "0"), text, count=1)
        at = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if at.tzinfo is None:
        return None
    return str(int(at.timestamp() * 1000))


def _parse_time(stamp: Any) -> dt.datetime | None:
    millis = _millis(stamp)
    return dt.datetime.fromtimestamp(int(millis) / 1000, tz=dt.UTC) if millis else None


def _leg(order: dict[str, Any]) -> dict[str, Any]:
    """One Alpaca order in the key shape the paper runner reads."""
    return {
        "client_order_id": order.get("client_order_id"),
        "order_id": order.get("id"),
        "symbol": str(order.get("symbol") or "").upper() or None,
        "side": str(order.get("side") or "").upper(),
        "total_quantity": order.get("qty"),
        "filled_quantity": order.get("filled_qty"),
        "limit_price": order.get("limit_price"),
        "filled_avg_price": order.get("filled_avg_price"),
        "filled_at": order.get("filled_at"),
        "updated_at": order.get("updated_at"),
        "status": str(order.get("status") or "").upper(),
        "place_time": _millis(order.get("submitted_at") or order.get("created_at")),
    }


class AlpacaPaperBroker:
    """Account state and order placement for ONE verified Alpaca paper account."""

    #: Read by `ExecutionEngine` in PAPER mode. Set only after verification.
    is_paper_venue: bool = False

    def __init__(self, client: httpx.Client, *, sleeve: str = "alert") -> None:
        if _base(client) != PAPER_HOST:
            raise PaperAccountRefused(
                f"the Alpaca client points at {_base(client)!r}; "
                f"only {PAPER_HOST} is allowed"
            )
        self._http = client
        self.sleeve = sleeve
        self.host = PAPER_HOST
        self.sandbox = True
        self.account_class = f"ALPACA_PAPER_{sleeve.upper()}"
        self.account_id = self._verify_paper_account()
        self.is_paper_venue = True

    # -- construction ------------------------------------------------------

    @classmethod
    def from_settings(cls, settings: Any | None = None, sleeve: str = "alert",
                      *, transport: httpx.BaseTransport | None = None) -> AlpacaPaperBroker:
        """Build from the sleeve's ALPACA_PAPER_* pair. Never falls back to the
        ALPACA_API_* data pair, and refuses two sleeves sharing one pair."""
        from jarvis.config import Settings

        settings = settings or Settings()
        sleeve = sleeve.strip().lower()
        if sleeve not in SLEEVE_KEYS:
            raise PaperAccountRefused(
                f"unknown Alpaca paper sleeve {sleeve!r}; known: {', '.join(sorted(SLEEVE_KEYS))}"
            )
        key_field, secret_field = SLEEVE_KEYS[sleeve]
        key, secret = getattr(settings, key_field), getattr(settings, secret_field)
        if not key or not key.get_secret_value() or not secret or not secret.get_secret_value():
            raise PaperAccountRefused(
                f"{key_field.upper()} and {secret_field.upper()} are not set in .env"
            )
        for other, (other_key_field, _) in SLEEVE_KEYS.items():
            other_key = getattr(settings, other_key_field)
            if (other != sleeve and other_key is not None
                    and other_key.get_secret_value() == key.get_secret_value()):
                raise PaperAccountRefused(
                    f"sleeves {sleeve!r} and {other!r} use the same key pair; each "
                    "sleeve needs its own Alpaca paper account or the books mix"
                )
        client = httpx.Client(
            base_url=PAPER_HOST,
            headers={"APCA-API-KEY-ID": key.get_secret_value(),
                     "APCA-API-SECRET-KEY": secret.get_secret_value()},
            timeout=TIMEOUT,
            transport=transport,
        )
        return cls(client, sleeve=sleeve)

    def _verify_paper_account(self) -> str:
        account = _json(self._http.get("/v2/account"), "account read")
        if not isinstance(account, dict):
            raise PaperAccountRefused("the account read returned no account")
        number = str(account.get("account_number") or "")
        status = str(account.get("status") or "").upper()
        currency = str(account.get("currency") or "").upper()
        seen = f"prefix={number[:2] or '-'} status={status or '-'} currency={currency or '-'}"
        if not number.upper().startswith(PAPER_ACCOUNT_PREFIX):
            raise PaperAccountRefused(
                f"the account is not marked as an Alpaca paper account ({seen})"
            )
        if status != "ACTIVE" or currency != "USD":
            raise PaperAccountRefused(f"the paper account is not an active USD account ({seen})")
        if account.get("trading_blocked") or account.get("account_blocked"):
            raise PaperAccountRefused("the paper account is blocked from trading")
        account_id = account.get("id")
        if not account_id:
            raise PaperAccountRefused("the paper account carries no id")
        return str(account_id)

    # -- state -------------------------------------------------------------

    def _provenance(self, data_type: DataType, symbol: str | None = None) -> Provenance:
        now = utc_now()
        return Provenance(
            provider=Provider.ALPACA,
            data_type=data_type,
            symbol=symbol,
            event_time=now,
            retrieval_time=now,
            market_session=current_session(now),
        )

    def _raw_positions(self) -> list[dict[str, Any]]:
        rows = _json(self._http.get("/v2/positions"), "positions read")
        return [r for r in (rows or []) if isinstance(r, dict)]

    def positions(self) -> list[Position]:
        out: list[Position] = []
        for row in self._raw_positions():
            symbol = str(row.get("symbol") or "").upper()
            qty = _dec(row.get("qty"))
            if not symbol or qty is None or qty == ZERO:
                continue
            if qty < ZERO or str(row.get("side") or "long").lower() != "long":
                # A short can only exist if something outside JARVIS opened it.
                raise RuntimeError(f"paper account holds a short position in {symbol}; "
                                   "JARVIS is long-only and will not trade this book")
            available = _dec(row.get("qty_available"))
            out.append(
                Position(
                    provenance=self._provenance(DataType.POSITION, symbol),
                    symbol=symbol,
                    quantity=qty,
                    average_buy_price=_dec(row.get("avg_entry_price")),
                    shares_available_for_sells=available if available is not None else qty,
                    last_price=_dec(row.get("current_price")),
                )
            )
        return out

    def _account(self) -> dict[str, Any]:
        body = _json(self._http.get("/v2/account"), "account read")
        if not isinstance(body, dict):
            raise RuntimeError("the account read returned no account")
        if str(body.get("id") or "") != self.account_id:
            raise PaperAccountRefused("the keys now reach a different account than was verified")
        return body

    def portfolio(self) -> PortfolioState:
        account = self._account()
        total = _dec(account.get("equity")) or _dec(account.get("portfolio_value"))
        cash = _dec(account.get("cash"))
        if total is None or cash is None:
            raise RuntimeError(
                "paper account carried no recognisable equity or cash; fields seen: "
                + ", ".join(sorted(account))
            )
        positions = tuple(self.positions())
        equity = sum(
            (p.quantity * (p.last_price or p.average_buy_price or ZERO) for p in positions),
            ZERO,
        )
        return PortfolioState(
            provenance=self._provenance(DataType.PORTFOLIO),
            account_number="PAPER",
            total_value=total,
            equity_value=equity,
            cash=cash,
            # Cash, not Alpaca's margin buying power: the real account is cash.
            buying_power=max(cash, ZERO),
            reconciled=True,
            positions=positions,
        )

    # -- orders ------------------------------------------------------------

    @staticmethod
    def order_payload(intent: OrderIntent) -> dict[str, Any]:
        """Translate an intent into Alpaca's order shape. Whole-share DAY
        LIMIT orders in the regular session only."""
        if intent.order_type is not OrderType.LIMIT or intent.limit_price is None:
            raise ValueError("paper orders must be LIMIT with a limit_price")
        if intent.limit_price <= 0:
            raise ValueError("paper orders need a positive limit_price")
        if intent.quantity is None or intent.is_fractional or intent.quantity <= 0:
            raise ValueError("paper orders must be positive whole-share quantities")
        return {
            "symbol": intent.symbol,
            "qty": str(int(intent.quantity)),
            "side": "buy" if intent.side is OrderSide.BUY else "sell",
            "type": "limit",
            "time_in_force": "day",
            "limit_price": str(intent.limit_price),
            "extended_hours": False,
            # Alpaca allows 128 characters; JARVIS ids are well under that.
            "client_order_id": intent.client_ref_id[:128],
        }

    def _held(self, symbol: str) -> Decimal:
        for row in self._raw_positions():
            if str(row.get("symbol") or "").upper() == symbol.upper():
                qty = _dec(row.get("qty")) or ZERO
                if str(row.get("side") or "long").lower() != "long":
                    return ZERO
                return max(qty, ZERO)
        return ZERO

    def preview(self, intent: OrderIntent) -> tuple[bool, tuple[str, ...]]:
        """The BROKER_REVIEW gate. Fails closed: any error is a failed review."""
        try:
            payload = self.order_payload(intent)
            asset = _json(self._http.get(f"/v2/assets/{intent.symbol}"), "asset read")
            if not isinstance(asset, dict):
                return False, ("asset read returned nothing",)
            if str(asset.get("status") or "").lower() != "active" or asset.get("tradable") is not True:
                return False, (f"{intent.symbol} is not an active, tradable asset at Alpaca",)
            account = self._account()
            if account.get("trading_blocked") or account.get("account_blocked"):
                return False, ("the paper account is blocked from trading",)
            qty = Decimal(payload["qty"])
            if intent.side is OrderSide.BUY:
                cash = _dec(account.get("cash")) or ZERO
                notional = qty * Decimal(payload["limit_price"])
                if notional > cash:
                    return False, (f"buy needs {notional} but the paper account has {cash} cash",)
            else:
                held = self._held(intent.symbol)
                if qty > held:
                    return False, (f"sell of {qty} exceeds the {held} shares held (no shorting)",)
        except Exception as exc:
            return False, (f"preview failed: {type(exc).__name__}: {str(exc)[:120]}",)
        warnings: list[str] = []
        if asset.get("easy_to_borrow") is False and intent.side is OrderSide.SELL:
            warnings.append("asset is hard to borrow (irrelevant to a long-only sell)")
        return True, tuple(warnings)

    async def send(self, intent: OrderIntent) -> dict[str, Any]:
        """Send one order. Called only by ExecutionEngine in PAPER mode."""
        if not self.is_paper_venue:
            raise PaperAccountRefused("broker was never verified as a paper account")
        payload = self.order_payload(intent)
        if intent.side is OrderSide.SELL:
            held = self._held(intent.symbol)
            if Decimal(payload["qty"]) > held:
                raise PaperAccountRefused(
                    f"sell of {payload['qty']} {intent.symbol} exceeds the {held} held; "
                    "it would open a short"
                )
        response = self._http.post("/v2/orders", json=payload)
        order = _json(response, "order placement")
        if not isinstance(order, dict):
            order = {}
        status = str(order.get("status") or "").lower()
        ack = {
            "client_order_id": order.get("client_order_id"),
            "order_id": order.get("id"),
            "accepted": status in ACCEPTED_STATUSES,
            "status": status.upper(),
            "symbol": order.get("symbol"),
        }
        if status not in ACCEPTED_STATUSES:
            ack["error"] = f"order status {status or 'missing'}"
        return {"client_order_id": payload["client_order_id"], "response": ack,
                "sent_at": dt.datetime.now(dt.UTC).isoformat()}

    def _order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        response = self._http.get("/v2/orders:by_client_order_id",
                                  params={"client_order_id": client_order_id})
        if response.status_code == 404:
            return None
        body = _json(response, "order read")
        return body if isinstance(body, dict) else None

    def order_detail(self, client_order_id: str) -> dict[str, Any] | None:
        """One order by OUR client id, in the runner's leg shape, or None when
        Alpaca has no such order. Other errors raise."""
        order = self._order_by_client_id(client_order_id)
        return _leg(order) if order is not None else None

    def open_orders(self) -> list[dict[str, Any]]:
        rows = _json(self._http.get("/v2/orders", params={"status": "open", "limit": 500,
                                                           "nested": "true"}),
                     "open orders read")
        return [o for o in (rows or []) if isinstance(o, dict)]

    def open_order_legs(self) -> list[dict[str, Any]]:
        """Open orders flattened to one dict per leg (bracket legs included)."""
        legs: list[dict[str, Any]] = []
        for order in self.open_orders():
            for raw in [order, *(order.get("legs") or [])]:
                if isinstance(raw, dict) and raw.get("symbol"):
                    legs.append(_leg(raw))
        return legs

    def pending_symbols(self, side: str) -> set[str]:
        """Symbols with a resting order on `side` ("BUY"/"SELL")."""
        return {
            str(leg["symbol"]).upper()
            for leg in self.open_order_legs()
            if str(leg.get("side", "")).upper() == side.upper()
        }

    def cancel(self, client_order_id: str) -> Any:
        """Cancel one of our own resting paper orders, by our client id."""
        order = self._order_by_client_id(client_order_id)
        if order is None or not order.get("id"):
            raise RuntimeError("no such paper order to cancel")
        response = self._http.delete(f"/v2/orders/{order['id']}")
        if response.status_code not in (200, 204):
            raise RuntimeError(f"Alpaca paper cancel failed with HTTP {response.status_code}")
        return {"client_order_id": client_order_id, "cancel_requested": True}


def alpaca_quotes(symbols: list[str], settings: Any | None = None, *,
                  sleeve: str = "alert",
                  transport: httpx.BaseTransport | None = None) -> dict[str, Quote]:
    """Latest IEX quotes from Alpaca's data API. Read-only.

    Uses the ALPACA_API_* data pair when set, else the sleeve's paper pair
    (Alpaca serves market data to paper keys too). A symbol with no usable
    quote is absent from the result -- a skipped name, never a guessed price.
    """
    from jarvis.config import Settings

    settings = settings or Settings()
    pairs = [("alpaca_api_key", "alpaca_api_secret"), SLEEVE_KEYS.get(sleeve, SLEEVE_KEYS["alert"])]
    key = secret = None
    for key_field, secret_field in pairs:
        k, s = getattr(settings, key_field), getattr(settings, secret_field)
        if k and k.get_secret_value() and s and s.get_secret_value():
            key, secret = k.get_secret_value(), s.get_secret_value()
            break
    if key is None:
        print("  quotes unavailable: no Alpaca key pair is set")
        return {}
    quotes: dict[str, Quote] = {}
    wanted = [s.upper() for s in symbols if s]
    with httpx.Client(base_url=DATA_HOST, timeout=TIMEOUT, transport=transport,
                      headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}) as client:
        for i in range(0, len(wanted), 100):
            batch = wanted[i:i + 100]
            try:
                body = _json(client.get("/v2/stocks/snapshots",
                                        params={"symbols": ",".join(batch), "feed": "iex"}),
                             "snapshot read")
            except Exception as exc:
                print(f"  quotes unavailable for {batch}: {type(exc).__name__}")
                continue
            if not isinstance(body, dict):
                continue
            received = utc_now()
            for symbol, snap in body.items():
                if symbol.upper() not in batch or not isinstance(snap, dict):
                    continue
                quote = snap.get("latestQuote") or {}
                trade = snap.get("latestTrade") or {}
                prev = snap.get("prevDailyBar") or {}
                if not all(isinstance(part, dict) for part in (quote, trade, prev)):
                    continue
                # A recent print cannot date an undated bid/ask pair.
                at = _parse_time(quote.get("t"))
                if at is None:
                    continue  # no timestamp, no way to judge freshness
                bid, ask = _dec(quote.get("bp")), _dec(quote.get("ap"))
                traded = _parse_time(trade.get("t"))
                last = _dec(trade.get("p")) if traded else None
                symbol = str(symbol).upper()
                quotes[symbol] = Quote(
                    provenance=Provenance(
                        provider=Provider.ALPACA,
                        data_type=DataType.QUOTE,
                        symbol=symbol,
                        event_time=at,
                        retrieval_time=received,
                        market_session=current_session(at),
                    ),
                    symbol=symbol,
                    # IEX shows 0 for an empty side of its book.
                    bid=bid if bid and bid > 0 else None,
                    ask=ask if ask and ask > 0 else None,
                    last_trade_price=last if last and last > 0 else None,
                    last_trade_time=traded,
                    has_traded=bool(last and last > 0),
                    previous_close=_dec(prev.get("c")),
                )
    return quotes
