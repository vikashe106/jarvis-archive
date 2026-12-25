"""Crash-safe reservations. Never retry an ambiguous send, even after restart."""

from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from jarvis.core.clock import utc_now
from jarvis.core.orders import BrokerOrder, OrderIntent


class EntryStore:
    """A reservation commits before dispatch. Unknowns freeze new risk on the account.

    A timeout or interruption leaves PENDING intact. Only a matching broker
    observation can resolve it. Never interpret an empty lookup as a rejection.
    """

    def __init__(self, path: Path):
        self.path = Path(path).absolute()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA synchronous=FULL")
        db.execute("""CREATE TABLE IF NOT EXISTS entries (
            account TEXT NOT NULL, ref TEXT NOT NULL, wire_ref TEXT NOT NULL,
            signal TEXT NOT NULL, at TEXT NOT NULL, body TEXT NOT NULL,
            state TEXT NOT NULL, PRIMARY KEY(account, ref),
            UNIQUE(account, signal), UNIQUE(account, wire_ref))""")
        return db

    def reserve(self, account: str, intent: OrderIntent, wire_ref: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM entries WHERE account=? AND state='PENDING'",
                          (account,)).fetchone():
                raise ValueError("unresolved submission")
            db.execute("INSERT INTO entries VALUES (?,?,?,?,?,?,'PENDING')", (
                account, intent.client_ref_id, wire_ref, intent.signal_id,
                utc_now().isoformat(), intent.model_dump_json(exclude={"reason"}),
            ))

    def not_sent(self, account: str, intent: OrderIntent) -> None:
        """Only for a local refusal after reservation, before invoking the venue."""
        with closing(self._connect()) as db, db:
            db.execute("UPDATE entries SET state='NOT_SENT' WHERE account=? AND ref=? "
                       "AND state='PENDING'", (account, intent.client_ref_id))

    def acknowledge(self, account: str, intent: OrderIntent) -> None:
        with closing(self._connect()) as db, db:
            if db.execute("UPDATE entries SET state='ACK' WHERE account=? AND ref=?",
                          (account, intent.client_ref_id)).rowcount != 1:
                raise ValueError("missing reservation")

    def pending(self, account: str) -> list[tuple[str, OrderIntent]]:
        with closing(self._connect()) as db:
            return [(wire_ref, OrderIntent.model_validate_json(body))
                    for wire_ref, body in db.execute(
                        "SELECT wire_ref,body FROM entries WHERE account=? AND state='PENDING'",
                        (account,))]

    def resolve(self, account: str, lookup, now: dt.datetime, grace: dt.timedelta) -> int:
        """Settle PENDING rows from the broker's record of our client order id.

        The production caller for a crash or timeout between reservation and
        acknowledgement. `lookup(wire_ref)` returns the broker's order in the
        paper runner's leg shape, None when the broker has no such order, and
        raises when the broker cannot be read.

          - order found and matching the reservation -> ACK: it exists, and from
            here the broker's order list and the order ledger account for it;
          - order found but different -> stays PENDING (never guessed);
          - no order, reserved more than `grace` ago -> NOT_FOUND;
          - no order inside the grace period, or a read error -> stays PENDING.

        Returns the number of rows still PENDING, which block new entries.
        """
        with closing(self._connect()) as db:
            rows = list(db.execute(
                "SELECT ref,wire_ref,at,body FROM entries WHERE account=? AND state='PENDING'", (account,)))
        for ref, wire_ref, at, body in rows:
            intent = OrderIntent.model_validate_json(body)
            try:
                leg = lookup(wire_ref)
            except Exception:
                continue
            if leg is None:
                if now - dt.datetime.fromisoformat(at) > grace:
                    self._settle(account, ref, "NOT_FOUND")
                continue
            try:
                same = (str(leg.get("client_order_id") or "") == wire_ref
                        and str(leg.get("symbol") or "").upper() == intent.symbol.upper()
                        and str(leg.get("side") or "").upper() == intent.side.value.upper()
                        and Decimal(str(leg.get("total_quantity"))) == intent.quantity
                        and (intent.limit_price is None or leg.get("limit_price") is None
                             or Decimal(str(leg.get("limit_price"))) == intent.limit_price))
            except (ArithmeticError, TypeError, ValueError):
                same = False
            if same:
                self._settle(account, ref, "ACK")
        return len(self.pending(account))

    def _settle(self, account: str, ref: str, state: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("UPDATE entries SET state=? WHERE account=? AND ref=? AND state='PENDING'",
                       (state, account, ref))

    def reconcile(self, account: str, order: BrokerOrder) -> None:
        """Resolve only broker-confirmed terminal orders. Re-reading is idempotent."""
        for wire_ref, intent in self.pending(account):
            if (order.client_ref_id == wire_ref and order.symbol == intent.symbol
                    and order.side is intent.side and order.quantity == intent.quantity
                    and order.limit_price == intent.limit_price
                    and order.order_type is intent.order_type and order.state.is_terminal):
                self.acknowledge(account, intent)
