"""Read-only stop coverage. Never infer protection from a sale or an order default."""
from __future__ import annotations

import datetime as dt
from decimal import Decimal, InvalidOperation

from jarvis.core.clock import regular_session_window, to_et


def response_rows(payload, field: str, account: str | None = None) -> list[dict]:
    """Validate both MCP envelope layers, including the empty-list case."""
    if not isinstance(payload, dict):
        raise ValueError("missing broker response")
    data = payload.get("data", payload)
    for layer in (payload, data):
        if not isinstance(layer, dict) or layer.get("error") or layer.get("isError"):
            raise ValueError("invalid broker response")
        if any(layer.get(k) for k in ("next", "next_cursor", "next_page_token", "has_more")):
            raise ValueError("incomplete broker response")
        if account is not None and layer.get("account_number", account) != account:
            raise ValueError("account mismatch")
    rows = data.get(field)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("invalid broker rows")
    if account is not None and any(row.get("account_number", account) != account for row in rows):
        raise ValueError("account mismatch")
    return rows


def select_account(rows, suffix: str, *, agentic: bool) -> str:
    matches = [r for r in rows if str(r.get("account_number", "")).endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"UNKNOWN account identity for ****{suffix}")
    match = matches[0]
    number = str(match["account_number"])
    if (not number.isascii() or not number.isdecimal() or len(number) <= len(suffix)
            or match.get("deactivated") or match.get("permanently_deactivated")
            or match.get("agentic_allowed") is not agentic):
        raise ValueError(f"UNKNOWN account identity or permissions for ****{suffix}")
    return number


def describe(symbol, quantity, rows, account, now):
    """Use the account-scoped raw response so missing fields stay unknown.

    Confirm a resting regular-session stop only. A stop-limit can remain
    unfilled, and separate stops may share a cancel group.
    """
    window = regular_session_window(to_et(now).date())
    if not window or not window.start <= now < window.end:
        return f"{symbol} UNKNOWN outside regular hours"
    if not isinstance(rows, list):
        return f"{symbol} UNKNOWN orders unavailable"
    stops = {}
    seen = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("account_number", account) != account:
            return f"{symbol} UNKNOWN account mismatch"
        # A terminal and an active version of the same order cannot both be
        # authoritative. Check identity before filtering by state or symbol.
        order_id = row.get("id")
        if order_id is not None:
            if not isinstance(order_id, str) or not order_id.strip():
                return f"{symbol} UNKNOWN order identity"
            if order_id in seen and seen[order_id] != row:
                return f"{symbol} UNKNOWN conflicting orders"
            seen[order_id] = row
        ticker = row.get("symbol")
        if not isinstance(ticker, str) or not ticker.strip():
            return f"{symbol} UNKNOWN order symbol"
        if ticker.strip().upper() != symbol or row.get("side") == "buy":
            continue
        if row.get("side") != "sell":
            return f"{symbol} UNKNOWN order side"
        if row.get("state") in {"filled", "cancelled", "canceled", "failed", "rejected", "voided"}:
            continue
        if row.get("trigger") != "stop" and not row.get("stop_price"):
            continue
        if (row.get("state") != "confirmed" or row.get("trigger") != "stop"
                or row.get("type") != "market" or not order_id or row.get("executions")
                or row.get("session") != "regular"
                or row.get("time_in_force") not in {"gfd", "gtc"}):
            return f"{symbol} UNKNOWN stop terms"
        try:
            price, size, filled = (Decimal(str(row[k])) for k in
                                   ("stop_price", "quantity", "cumulative_quantity"))
            if not all(x.is_finite() for x in (price, size, filled)):
                raise ValueError
            if price <= 0 or not 0 <= filled < size or size != size.to_integral_value() or filled != 0:
                raise ValueError
            created = dt.datetime.fromisoformat(row["created_at"])
            if created > now:
                raise ValueError
            if row["time_in_force"] == "gfd" and to_et(created).date() != to_et(now).date():
                continue
            if row.get("expires_at") and dt.datetime.fromisoformat(row["expires_at"]) <= now:
                continue
        except (InvalidOperation, ValueError, TypeError, KeyError):
            return f"{symbol} UNKNOWN stop details"
        stops[order_id] = row
    if not stops:
        return f"{symbol} UNPROTECTED {quantity}"
    if len(stops) != 1:
        return f"{symbol} UNKNOWN overlapping stops"
    covered = Decimal(str(next(iter(stops.values()))["quantity"]))
    if covered > quantity:
        return f"{symbol} UNKNOWN oversized stop"
    if covered < quantity:
        return f"{symbol} PARTIAL uncovered {quantity-covered}"
    return f"{symbol} regular-session stop confirmed"
