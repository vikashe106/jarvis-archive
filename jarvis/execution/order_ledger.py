"""Durable order lifecycle for the paper runner.

Every order is written down BEFORE it is sent and followed until the broker
says it is finished. The file is append-only JSONL (one event per line); the
latest event per client order id is its state.

    RESERVED     written, not yet handed to the broker
    SUBMITTED    the send call returned
    UNKNOWN      the send call raised, or the process died after reserving:
                 the order may or may not exist
    OPEN / PARTIAL / FILLED / CANCELLED / REJECTED / EXPIRED   as the broker reports
    NOT_SENT     refused locally before the send call (written by the runner)
    NOT_FOUND    an order the broker still cannot find UNKNOWN_GRACE after it
                 was reserved -- given up on, loudly, never silently
    MISMATCH     the broker's order under our id differs from what we reserved;
                 stays unresolved until a human looks

A single empty lookup never proves non-dispatch (audit A34): a process killed
after the send but before recording it leaves a RESERVED row for an order the
broker may not list yet. Such a row stays UNKNOWN, blocking entries, until the
broker shows it or the grace period passes.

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
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

TERMINAL = {"FILLED", "CANCELLED", "REJECTED", "EXPIRED", "NOT_SENT", "NOT_FOUND"}
#: States whose existence at the broker we have not confirmed.
UNCONFIRMED = {"RESERVED", "SUBMITTED", "UNKNOWN", "MISMATCH"}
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
    #: What the runner recorded at reservation: signal, sleeve, quote, rule.
    measurement: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

    @property
    def unfilled(self) -> float:
        return max(0.0, self.quantity - self.filled_quantity)

    @property
    def signal_id(self) -> str:
        return str(self.measurement.get("signal_id") or "")


@dataclass
class SignalBook:
    """One signal's position in one paper account, from confirmed fills only.

    `owned` is what this experiment bought minus what it sold, per the broker's
    cumulative fill reports. It is never inferred from a submission, and it is
    the most the experiment may ever sell for this signal.
    """

    signal_id: str
    symbol: str
    bought: float = 0.0
    sold: float = 0.0
    working_buy: float = 0.0
    working_sell: float = 0.0
    unconfirmed: bool = False
    #: A BUY for this signal reached (or may have reached) the broker.
    entry_attempted: bool = False
    exit_reason: str | None = None
    rule: dict[str, Any] | None = None
    orders: list[str] = field(default_factory=list)

    @property
    def owned(self) -> float:
        return max(0.0, self.bought - self.sold)

    @property
    def flat(self) -> bool:
        return self.owned == 0 and not self.working_buy and not self.working_sell and not self.unconfirmed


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
            # A reservation must be on disk before the order can leave.
            os.fsync(fh.fileno())

    def reserve(self, client_order_id: str, symbol: str, side: str, quantity: float,
                limit_price: float | None, reason: str = "", *,
                measurement: dict[str, Any] | None = None) -> None:
        self._append({"cid": client_order_id, "state": "RESERVED", "symbol": symbol.upper(),
                      "side": side.upper(), "quantity": float(quantity),
                      "limit_price": None if limit_price is None else float(limit_price),
                      "note": reason, **({"measurement": measurement} if measurement else {})})

    def mark(self, client_order_id: str, state: str, *, filled_quantity: float | None = None,
             note: str = "", observation: dict[str, Any] | None = None) -> None:
        ev: dict[str, Any] = {"cid": client_order_id, "state": state, "note": note}
        if filled_quantity is not None:
            ev["filled_quantity"] = float(filled_quantity)
        if observation:
            ev["observation"] = observation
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
            measurement = r.get("measurement")
            out[cid] = Order(cid, r["symbol"], r["side"], float(r["quantity"]), r.get("limit_price"),
                             r["state"], float(r.get("filled_quantity") or 0.0),
                             dt.datetime.fromisoformat(r["created"]), dt.datetime.fromisoformat(r["updated"]),
                             r.get("note", ""),
                             measurement if isinstance(measurement, dict) else {})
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
                # RESERVED with no record of the send's outcome means the
                # process stopped between reserving and recording. The send may
                # have happened: treat it exactly like an UNKNOWN send.
                if self.clock() - o.created > UNKNOWN_GRACE:
                    self.mark(o.client_order_id, "NOT_FOUND",
                              note=f"not at the broker {UNKNOWN_GRACE} after reservation; closed out")
                else:
                    if o.state != "UNKNOWN":
                        self.mark(o.client_order_id, "UNKNOWN", note="not (yet) visible at the broker")
                    unresolved.append(o)
                continue
            status = str(leg.get("status") or "").upper()
            state = _BROKER_STATUS.get(status, "OPEN")
            try:
                filled = float(leg.get("filled_quantity") or 0.0)
                total = float(leg.get("total_quantity") if leg.get("total_quantity") is not None else o.quantity)
            except (TypeError, ValueError):
                filled, total = -1.0, -1.0
            mismatch = (
                str(leg.get("client_order_id") or o.client_order_id) != o.client_order_id
                or str(leg.get("symbol") or o.symbol).upper() != o.symbol
                or str(leg.get("side") or o.side).upper() != o.side
                or total != o.quantity
                or not 0.0 <= filled <= o.quantity
                or filled < o.filled_quantity  # cumulative fills never shrink
            )
            if mismatch:
                if o.state != "MISMATCH":
                    self.mark(o.client_order_id, "MISMATCH",
                              note="broker order differs from the reservation; reconcile by hand")
                unresolved.append(o)
                continue
            if state != o.state or filled != o.filled_quantity:
                observation = {k: leg.get(k) for k in (
                    "order_id", "client_order_id", "symbol", "side", "total_quantity",
                    "filled_quantity", "filled_avg_price", "filled_at", "updated_at",
                )}
                self.mark(o.client_order_id, state, filled_quantity=filled, note=f"broker: {status}",
                          observation=observation)
        return unresolved

    def pending(self, side: str) -> list[Order]:
        """Non-terminal orders on one side (reserved capacity, not to be re-sent)."""
        return [o for o in self.open_orders() if o.side == side.upper()]

    def books(self) -> dict[str, SignalBook]:
        """Each signal's confirmed position and working orders in this account.

        Orders without a signal id (reserved before measurements existed) are
        grouped under "" and are never managed as a signal's position.
        """
        out: dict[str, SignalBook] = {}
        for o in sorted(self.orders().values(), key=lambda x: x.created):
            book = out.setdefault(o.signal_id, SignalBook(o.signal_id, o.symbol))
            book.orders.append(o.client_order_id)
            if o.state in UNCONFIRMED:
                book.unconfirmed = True
            working = 0.0 if o.terminal else o.unfilled
            if o.side == "BUY":
                book.entry_attempted |= o.state != "NOT_SENT"
                book.bought += o.filled_quantity
                book.working_buy += working
                rule = {k: o.measurement.get(k) for k in ("stop", "target", "time_stop")}
                if all(rule.values()):
                    book.rule = {**rule, "signal_id": o.signal_id}
            else:
                book.sold += o.filled_quantity
                book.working_sell += working
                # Any exit attempt latches the exit until the position is flat.
                book.exit_reason = str(o.measurement.get("trigger") or o.note or "exit")
        return out
