"""Durable order lifecycle for the paper runner.

Every order is written down BEFORE it is sent and followed until the broker
says it is finished. The file is append-only JSONL (one event per line); the
latest event per client order id is its state.

    RESERVED     written, not yet handed to the broker
    SUBMITTED    the send call returned
    UNKNOWN      the send call raised: the order may or may not exist
    OPEN / PARTIAL / FILLED / CANCELLED / REJECTED / EXPIRED   as the broker reports
    NOT_SENT     reconciliation proved a RESERVED order never reached the broker
    NOT_FOUND    a SUBMITTED/UNKNOWN order the broker still cannot find after
                 UNKNOWN_GRACE -- given up on, loudly, never silently

Why it exists: a crash between "send" and "record" (2026-09-24, WB) left a
filled position with no stop, and a lost acknowledgement could let the next
run send the same order twice. With this ledger each run first RECONCILES
every non-terminal order against the broker; while any stays unresolved, new
ENTRIES are refused (exits are never blocked by it), and unresolved buys are
counted as reserved capacity and as pending so they are not re-sent.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

TERMINAL = {"FILLED", "CANCELLED", "REJECTED", "EXPIRED", "NOT_SENT", "NOT_FOUND"}
#: How long a SUBMITTED/UNKNOWN order may stay unfindable before it is closed
#: out as NOT_FOUND. Until then it blocks new entries.
UNKNOWN_GRACE = dt.timedelta(hours=1)

_BROKER_STATUS = {
    "FILLED": "FILLED",
    "PARTIAL_FILLED": "PARTIAL", "PARTIALLY_FILLED": "PARTIAL",
    "CANCELLED": "CANCELLED", "CANCELED": "CANCELLED",
    "FAILED": "REJECTED", "REJECTED": "REJECTED",
    "EXPIRED": "EXPIRED",
    "PENDING_CANCEL": "OPEN", "CANCEL_PENDING": "OPEN",
}


class OrderLookup(Protocol):
    def order_detail(self, client_order_id: str) -> dict[str, Any] | None: ...


@dataclass(frozen=True)
class Order:
    client_order_id: str
    symbol: str
    side: str
    quantity: float
    limit_price: float | None
    state: str
    filled_quantity: float
    created: dt.datetime
    updated: dt.datetime
    note: str = ""

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

    @property
    def unfilled(self) -> float:
        return max(0.0, self.quantity - self.filled_quantity)


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class OrderLedger:
    FILE = "orders.jsonl"

    def __init__(self, root: Path, clock=_now) -> None:
        self.path = Path(root) / self.FILE
        self.clock = clock

    # ---------------------------------------------------------------- writing
    def _append(self, event: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        event = {"ts": self.clock().isoformat(), **event}
        # A crash mid-write leaves a torn line with no newline; start clean so
        # this event is not glued onto it and lost with it.
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("rb") as fh:
                fh.seek(-1, 2)
                torn = fh.read(1) != b"\n"
            if torn:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write("\n")
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=str) + "\n")
            fh.flush()

    def reserve(self, client_order_id: str, symbol: str, side: str, quantity: float,
                limit_price: float | None, reason: str = "") -> None:
        self._append({"cid": client_order_id, "state": "RESERVED", "symbol": symbol.upper(),
                      "side": side.upper(), "quantity": float(quantity),
                      "limit_price": None if limit_price is None else float(limit_price),
                      "note": reason})

    def mark(self, client_order_id: str, state: str, *, filled_quantity: float | None = None,
             note: str = "") -> None:
        ev: dict[str, Any] = {"cid": client_order_id, "state": state, "note": note}
        if filled_quantity is not None:
            ev["filled_quantity"] = float(filled_quantity)
        self._append(ev)

    # ---------------------------------------------------------------- reading
    def orders(self) -> dict[str, Order]:
        if not self.path.exists():
            return {}
        merged: dict[str, dict[str, Any]] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue  # a torn last line from a crash mid-write
            cid = ev.get("cid")
            if not cid:
                continue
            row = merged.setdefault(cid, {"created": ev["ts"], "filled_quantity": 0.0})
            row.update({k: v for k, v in ev.items() if v is not None and k != "ts"})
            row["updated"] = ev["ts"]
        out = {}
        for cid, r in merged.items():
            if "symbol" not in r:
                continue  # a mark for an order this ledger never reserved
            out[cid] = Order(cid, r["symbol"], r["side"], float(r["quantity"]), r.get("limit_price"),
                             r["state"], float(r.get("filled_quantity") or 0.0),
                             dt.datetime.fromisoformat(r["created"]), dt.datetime.fromisoformat(r["updated"]),
                             r.get("note", ""))
        return out

    def open_orders(self) -> list[Order]:
        return [o for o in self.orders().values() if not o.terminal]

    # ---------------------------------------------------------------- reconcile
    def reconcile(self, broker: OrderLookup) -> list[Order]:
        """Bring every non-terminal order up to the broker's view. Returns the
        orders still UNRESOLVED (state unknown to us); entries must wait while
        any remain. A lookup failure leaves the order unresolved (fail closed)."""
        unresolved: list[Order] = []
        for o in self.open_orders():
            try:
                leg = broker.order_detail(o.client_order_id)
            except Exception as exc:  # pragma: no cover - network dependent
                unresolved.append(o)
                self.mark(o.client_order_id, o.state, note=f"lookup failed: {type(exc).__name__}")
                continue
            if leg is None:
                if o.state == "RESERVED":
                    self.mark(o.client_order_id, "NOT_SENT", note="broker has no such order")
                elif self.clock() - o.created > UNKNOWN_GRACE:
                    self.mark(o.client_order_id, "NOT_FOUND",
                              note=f"not at the broker {UNKNOWN_GRACE} after send; closed out")
                else:
                    self.mark(o.client_order_id, "UNKNOWN", note="not (yet) visible at the broker")
                    unresolved.append(o)
                continue
            status = str(leg.get("status") or "").upper()
            state = _BROKER_STATUS.get(status, "OPEN")
            filled = float(leg.get("filled_quantity") or 0.0)
            if state != o.state or filled != o.filled_quantity:
                self.mark(o.client_order_id, state, filled_quantity=filled, note=f"broker: {status}")
        return unresolved

    def pending(self, side: str) -> list[Order]:
        """Non-terminal orders on one side (reserved capacity, not to be re-sent)."""
        return [o for o in self.open_orders() if o.side == side.upper()]
