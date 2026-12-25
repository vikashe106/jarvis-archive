"""Webull PAPER trading account: the only broker JARVIS may send paper orders to.

This is the one place outside the Robinhood adapter that can reach an order
endpoint, and everything about it is arranged so that it can only ever reach a
simulated account.

**Fail closed on account identity.** Webull's real and paper accounts come back
from the same `get_account_list` call, and the keys in `.env` for market data
reach two real cash accounts. So this class does not trust its own name. It
refuses to construct unless

  - it was given the PAPER key pair, and that pair is not the market-data pair;
  - EVERY account those keys can see carries a paper marker; and
  - exactly one such account exists.

"Every", not "any": keys that can see a real account are real-money keys, and
choosing the paper account out of a mixed list would leave one bad index
between a simulated order and a real one. A mixed list is refused outright.

**Two ways to be a paper venue, and only two.**

  1. *Sandbox host.* The client is pointed at Webull's sandbox API
     (`api.sandbox.webull.com`), a separate environment whose accounts are
     simulated whatever they are labelled -- observed 2026-09-23: five accounts
     labelled like real ones (INDIVIDUAL_CASH, ...), $1,000,000 each, on keys
     that production rejects with 401. There, exactly one account of the
     nominated class (WEBULL_PAPER_ACCOUNT_CLASS) is used. The host checked is
     the one the client was actually configured with, so an order cannot reach
     another environment than the one that was verified.
  2. *Production host, paper-labelled account.* The markers below are matched
     against Webull's own account class, type and label. Webull does not document how a paper account is labelled over OpenAPI,
so an unrecognised label is a refusal that prints the labels it saw -- never a
guess. Widening `PAPER_MARKERS` is a code change a human reviews.

**Its own token file.** The SDK stores the 2FA-verified token in
`conf/token.txt` by default, and a second key pair verified into the same file
overwrites the first -- which would silently log the market-data feed out. The
paper pair is pinned to `conf/paper/`.

Order submission is reachable only through `ExecutionEngine` in PAPER mode,
which checks `is_paper_venue` on the submitter before it will call it.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from jarvis.core.clock import current_session, utc_now
from jarvis.core.enums import DataType, OrderSide, OrderType, Provider
from jarvis.core.orders import OrderIntent
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.provenance import Provenance

__all__ = [
    "PAPER_MARKERS",
    "PAPER_TOKEN_DIR",
    "PaperAccountRefused",
    "WebullPaperBroker",
    "is_paper_account",
]

ZERO = Decimal("0")

#: Substrings that identify a simulated account, matched case-insensitively
#: against account_class, account_type and account_label.
PAPER_MARKERS: tuple[str, ...] = ("PAPER", "SIMULAT", "VIRTUAL")

#: Account classes known to be real money. Checked separately from the markers
#: so a real class with "paper" somewhere in a user-editable label is still
#: refused. Observed on this operator's real keys 2026-09-23.
REAL_ACCOUNT_CLASSES: frozenset[str] = frozenset(
    {
        "INDIVIDUAL_CASH",
        "INDIVIDUAL_MARGIN",
        "EVENTS_CASH",
        "JOINT_CASH",
        "JOINT_MARGIN",
        "IRA",
        "ROTH_IRA",
        "TRADITIONAL_IRA",
    }
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PAPER_TOKEN_DIR = REPO_ROOT / "conf" / "paper"


def is_sandbox_host(host: str | None) -> bool:
    """True only for a Webull sandbox API host."""
    h = (host or "").strip().lower().rstrip("/")
    h = h.removeprefix("https://").removeprefix("http://")
    return h.endswith(".webull.com") and ".sandbox." in f".{h}"


class PaperAccountRefused(RuntimeError):
    """The keys do not lead to exactly one unambiguous paper account."""


def _describe(account: dict[str, Any]) -> str:
    """The non-identifying fields of an account, for a refusal message."""
    return "/".join(
        str(account.get(k) or "-")
        for k in ("account_class", "account_type", "account_label")
    )


def is_paper_account(account: dict[str, Any]) -> bool:
    """True only if Webull itself marks this account as simulated."""
    klass = str(account.get("account_class") or "").upper()
    if klass in REAL_ACCOUNT_CLASSES:
        return False
    fields = " ".join(
        str(account.get(k) or "")
        for k in ("account_class", "account_type", "account_label")
    ).upper()
    return any(marker in fields for marker in PAPER_MARKERS)


def _dec(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None


def _payload(response: Any) -> Any:
    """Unwrap an SDK response into its JSON body, raising on a non-200."""
    status = getattr(response, "status_code", 200)
    body = response.json() if hasattr(response, "json") else response
    if status != 200:
        raise RuntimeError(f"Webull paper call failed with HTTP {status}")
    if isinstance(body, dict) and "data" in body and len(body) <= 3:
        return body["data"]
    return body


def _first(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return None


class WebullPaperBroker:
    """Account state and order placement for ONE verified paper account."""

    #: Read by `ExecutionEngine` in PAPER mode. Set only after verification.
    is_paper_venue: bool = False

    def __init__(self, trade_client: Any, *, market_data_key: str | None = None,
                 paper_key: str | None = None, host: str | None = None,
                 account_class: str = "INDIVIDUAL_CASH") -> None:
        if paper_key is not None and market_data_key is not None and paper_key == market_data_key:
            raise PaperAccountRefused(
                "WEBULL_PAPER_APP_KEY is the same as WEBULL_APP_KEY. That pair "
                "reaches real-money accounts; the paper runner needs its own."
            )
        self._trade = trade_client
        self.host = host
        self.sandbox = is_sandbox_host(host)
        self.account_class = account_class.upper()
        self.account_id = self._verify_single_paper_account()
        self.is_paper_venue = True

    # -- construction ------------------------------------------------------

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> WebullPaperBroker:
        """Build from WEBULL_PAPER_* only. Never falls back to WEBULL_APP_*."""
        from jarvis.config import Settings

        settings = settings or Settings()
        key = settings.webull_paper_app_key
        secret = settings.webull_paper_app_secret
        if not key or not key.get_secret_value() or not secret or not secret.get_secret_value():
            raise PaperAccountRefused(
                "WEBULL_PAPER_APP_KEY and WEBULL_PAPER_APP_SECRET are not set in .env"
            )
        from webull.core.client import ApiClient
        from webull.core.http.initializer.client_initializer import ClientInitializer
        from webull.trade.trade_client import TradeClient

        region = settings.webull_region
        api_client = ApiClient(key.get_secret_value(), secret.get_secret_value(), region)
        if settings.webull_paper_endpoint:
            api_client.add_endpoint(region, settings.webull_paper_endpoint)
        PAPER_TOKEN_DIR.mkdir(parents=True, exist_ok=True)
        api_client.set_token_dir(str(PAPER_TOKEN_DIR))
        ClientInitializer.initializer(api_client)

        real = settings.webull_app_key.get_secret_value() if settings.webull_app_key else None
        return cls(
            TradeClient(api_client),
            market_data_key=real,
            paper_key=key.get_secret_value(),
            # The SAME string the client was just pointed at.
            host=settings.webull_paper_endpoint,
            account_class=settings.webull_paper_account_class,
        )

    def _verify_single_paper_account(self) -> str:
        accounts = _payload(self._trade.account_v2.get_account_list())
        if isinstance(accounts, dict):
            accounts = accounts.get("accounts") or accounts.get("data") or []
        accounts = [a for a in (accounts or []) if isinstance(a, dict)]
        if not accounts:
            raise PaperAccountRefused("these keys can see no accounts at all")
        if self.sandbox:
            chosen = [
                a for a in accounts
                if str(a.get("account_class") or "").upper() == self.account_class
            ]
            if len(chosen) != 1:
                raise PaperAccountRefused(
                    f"sandbox: expected exactly one {self.account_class} account, "
                    f"found {len(chosen)} among: "
                    + ", ".join(_describe(a) for a in accounts)
                )
            account_id = chosen[0].get("account_id")
            if not account_id:
                raise PaperAccountRefused("the sandbox account carries no account_id")
            return str(account_id)
        real = [a for a in accounts if not is_paper_account(a)]
        if real:
            raise PaperAccountRefused(
                "these keys reach account(s) not marked as paper: "
                + ", ".join(_describe(a) for a in real)
                + ". Refusing: keys that can see a real account are real-money keys."
            )
        if len(accounts) != 1:
            raise PaperAccountRefused(
                f"expected exactly one paper account, found {len(accounts)}: "
                + ", ".join(_describe(a) for a in accounts)
            )
        account_id = accounts[0].get("account_id")
        if not account_id:
            raise PaperAccountRefused("the paper account carries no account_id")
        return str(account_id)

    # -- state -------------------------------------------------------------

    def _provenance(self, data_type: DataType, symbol: str | None = None) -> Provenance:
        now = utc_now()
        return Provenance(
            provider=Provider.WEBULL,
            data_type=data_type,
            symbol=symbol,
            event_time=now,
            retrieval_time=now,
            market_session=current_session(now),
        )

    def positions(self) -> list[Position]:
        body = _payload(self._trade.account_v2.get_account_position(self.account_id))
        rows = body if isinstance(body, list) else (
            body.get("holdings") or body.get("positions") or [] if isinstance(body, dict) else []
        )
        out: list[Position] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            symbol = _first(row, "symbol", "ticker")
            if symbol is None and isinstance(row.get("instrument"), dict):
                symbol = _first(row["instrument"], "symbol", "ticker")
            qty = _dec(_first(row, "quantity", "qty", "position"))
            if not symbol or qty is None or qty == ZERO:
                continue
            out.append(
                Position(
                    provenance=self._provenance(DataType.POSITION, str(symbol)),
                    symbol=str(symbol),
                    quantity=qty,
                    average_buy_price=_dec(_first(row, "cost_price", "avg_cost", "average_price")),
                    shares_available_for_sells=qty,
                    last_price=_dec(_first(row, "last_price", "market_price", "price")),
                )
            )
        return out

    def portfolio(self) -> PortfolioState:
        body = _payload(self._trade.account_v2.get_account_balance(self.account_id))
        if isinstance(body, list):
            body = body[0] if body else {}
        currency_rows = body.get("account_currency_assets") if isinstance(body, dict) else None
        usd = body
        if isinstance(currency_rows, list):
            usd = next((r for r in currency_rows if str(r.get("currency", "")).upper() == "USD"), body)
        total = _dec(_first(usd, "net_liquidation_value", "total_asset", "net_liquidation", "total_value"))
        cash = _dec(_first(usd, "cash_balance", "total_cash_balance", "cash"))
        buying_power = _dec(_first(usd, "buying_power", "cash_power", "day_buying_power"))
        if total is None:
            seen = ", ".join(sorted(usd)) if isinstance(usd, dict) else "none"
            raise RuntimeError(
                f"paper balance carried no recognisable total value; fields seen: {seen}"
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
            cash=cash if cash is not None else total - equity,
            buying_power=buying_power if buying_power is not None else (cash or ZERO),
            reconciled=True,
            positions=positions,
        )

    # -- orders ------------------------------------------------------------

    @staticmethod
    def order_payload(intent: OrderIntent) -> dict[str, Any]:
        """Translate an intent into Webull's v3 equity order shape.

        Whole-share limit orders only. The paper strategy never sends anything
        else, and refusing the rest here keeps a malformed intent from being
        approximated into a different order than the one that was gated.
        """
        if intent.order_type is not OrderType.LIMIT or intent.limit_price is None:
            raise ValueError("paper orders must be LIMIT with a limit_price")
        if intent.quantity is None or intent.is_fractional:
            raise ValueError("paper orders must be whole-share quantities")
        return {
            "combo_type": "NORMAL",
            # Webull caps client order ids at 32 chars; a uuid4 hex is exactly 32.
            "client_order_id": uuid.UUID(intent.client_ref_id).hex
            if len(intent.client_ref_id) == 36 else intent.client_ref_id[:32],
            "symbol": intent.symbol,
            "instrument_type": "EQUITY",
            "market": "US",
            "order_type": "LIMIT",
            "limit_price": str(intent.limit_price),
            "quantity": str(int(intent.quantity)),
            "support_trading_session": "CORE",
            "side": "BUY" if intent.side is OrderSide.BUY else "SELL",
            "time_in_force": "DAY",
            "entrust_type": "QTY",
        }

    def preview(self, intent: OrderIntent) -> tuple[bool, tuple[str, ...]]:
        """Webull's own pre-trade check, used as the BROKER_REVIEW gate.

        Fails closed: an error, a non-200, or an unreadable answer is a failed
        review, never a pass.
        """
        try:
            payload = self.order_payload(intent)
            body = _payload(self._trade.order_v3.preview_order(self.account_id, [payload]))
        except Exception as exc:
            return False, (f"preview failed: {type(exc).__name__}: {str(exc)[:120]}",)
        warnings: list[str] = []
        if isinstance(body, dict):
            for key in ("warnings", "warning", "messages"):
                value = body.get(key)
                if isinstance(value, list):
                    warnings.extend(str(v) for v in value)
                elif value:
                    warnings.append(str(value))
        return True, tuple(warnings)

    async def send(self, intent: OrderIntent) -> dict[str, Any]:
        """Send one order. Called only by ExecutionEngine in PAPER mode."""
        if not self.is_paper_venue:
            raise PaperAccountRefused("broker was never verified as a paper account")
        payload = self.order_payload(intent)
        body = _payload(self._trade.order_v3.place_order(self.account_id, [payload]))
        return {"client_order_id": payload["client_order_id"], "response": body,
                "sent_at": dt.datetime.now(dt.UTC).isoformat()}

    def order_detail(self, client_order_id: str) -> dict[str, Any] | None:
        """One order's leg (status, filled_quantity, ...) by OUR client id, or
        None when the broker has no such order. Other errors raise."""
        try:
            body = _payload(self._trade.order_v3.get_order_detail(self.account_id, client_order_id))
        except Exception as exc:
            if "not present" in str(exc).lower():
                return None
            raise
        if not isinstance(body, dict):
            return None
        legs = body.get("orders") or [body]
        return legs[0] if legs and isinstance(legs[0], dict) else None

    def open_orders(self) -> list[dict[str, Any]]:
        body = _payload(self._trade.order_v3.get_order_open(self.account_id))
        if isinstance(body, dict):
            body = body.get("orders") or body.get("data") or []
        return [o for o in (body or []) if isinstance(o, dict)]

    def open_order_legs(self) -> list[dict[str, Any]]:
        """Open orders flattened to one dict per leg. Webull nests the
        symbol, side and quantities under `orders` inside each combo."""
        legs: list[dict[str, Any]] = []
        for combo in self.open_orders():
            for leg in combo.get("orders") or [combo]:
                if isinstance(leg, dict) and leg.get("symbol"):
                    legs.append(leg)
        return legs

    def pending_symbols(self, side: str) -> set[str]:
        """Symbols with a resting order on `side` ("BUY"/"SELL")."""
        return {
            str(leg["symbol"]).upper()
            for leg in self.open_order_legs()
            if str(leg.get("side", "")).upper() == side.upper()
        }

    def cancel(self, client_order_id: str) -> Any:
        """Cancel one of our own resting paper orders."""
        return _payload(self._trade.order_v3.cancel_order(self.account_id, client_order_id))
