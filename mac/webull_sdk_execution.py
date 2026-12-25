#!/usr/bin/env python3
"""
webull_sdk_execution.py — GATED Webull execution via the official OpenAPI SDK.

This is the ONLY module in Jarvis that imports the SDK TradeClient. Every other
Webull module (notably webull_sdk_provider) is strictly read-only. Execution
lives here and ONLY here, behind five hard gates that cannot be bypassed:

  1. EXACT phrase  "CONFIRM WEBULL ORDERS"  required (constant-time-ish exact
     compare; no normalization, no fuzzy match, no "close enough").
  2. Regular Trading Hours ONLY — refuses pre-market, post-market, weekends,
     and the closed session. (No resting orders into the opening auction: the
     live gap/spread check is the whole point and it needs a live quote.)
  3. dry_run=True by DEFAULT. You must pass dry_run=False *explicitly* to place.
     A dry run previews the full plan and touches no order endpoint.
  4. Per-name do-not-buy clamp: the live last price must be strictly BELOW the
     staged do_not_buy ceiling, or the name is SKIPPED (gap protection).
  5. Account pinned to the Individual CASH account. Cash semantics only — no
     margin, no shorting; SELL is only ever a protective exit of a long.

Nothing here executes on import. The SDK trade client authenticates by reusing
the existing MCP token (no 2FA) via WEBULL_OPENAPI_TOKEN_DIR, with a short
token-check window so it can never hang the session.
"""
from __future__ import annotations

import os
import csv
import json
import functools
import logging
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

# ---- safety constants -------------------------------------------------------
CONFIRM_PHRASE = "CONFIRM WEBULL ORDERS"          # the ONLY trigger, exact match
from jarvis_accounts import WEBULL_ACCOUNT_ID

ACCOUNT_ID = WEBULL_ACCOUNT_ID   # Individual CASH (no margin/short); from ~/.jarvis.env
PROPOSED_CSV = os.path.expanduser("~/.webull_proposed_orders.csv")
TOKEN_DIR = os.path.expanduser("~/.webull-mcp/conf")
ENV_PATH = os.path.expanduser("~/.webull-mcp/.env")
ET = ZoneInfo("America/New_York")

os.environ.setdefault("WEBULL_OPENAPI_TOKEN_DIR", TOKEN_DIR)

# SECURITY: the SDK logs full request headers (incl. the app key) on HTTP errors.
# Silence its loggers at import so credentials never reach stdout/logs.
for _name in ("webull", "webull.core", "webull.core.client",
              "webull.core.http", "webull.core.http.initializer"):
    _lg = logging.getLogger(_name)
    _lg.setLevel(logging.CRITICAL)
    _lg.propagate = False
    _lg.addHandler(logging.NullHandler())


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class NameCheck:
    symbol: str
    verdict: str                 # GO | SKIP
    last: float | None
    do_not_buy: float | None
    limit: float | None
    stop: float | None
    qty: float | None
    est_cost: float | None
    risk: float | None
    instrument_id: str | None = None
    fractionable: bool | None = None
    reasons: list = field(default_factory=list)


@dataclass
class ExecResult:
    placed: bool                 # did anything actually hit the order endpoint?
    dry_run: bool
    refused: bool
    reason: str
    balance: dict | None = None
    checks: list = field(default_factory=list)
    orders: list = field(default_factory=list)   # per-order outcome dicts


# --------------------------------------------------------------------------- #
# Credentials / clients
# --------------------------------------------------------------------------- #
def _env() -> dict:
    e = {}
    try:
        for line in open(ENV_PATH):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                e[k] = v.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return e


@functools.lru_cache(maxsize=1)
def _trade_client():
    """Lazily build the SDK TradeClient. Returns (client, reason). Never hangs:
    short token-check window; reuses the MCP-verified token (no 2FA)."""
    if not ACCOUNT_ID:
        return None, "WEBULL_ACCOUNT_ID not set in ~/.jarvis.env"
    try:
        e = _env()
        if not (e.get("WEBULL_APP_KEY") and e.get("WEBULL_APP_SECRET")):
            return None, "missing app key/secret in ~/.webull-mcp/.env"
        from webull.core.client import ApiClient
        from webull.trade.trade_client import TradeClient
        api = ApiClient(e["WEBULL_APP_KEY"], e["WEBULL_APP_SECRET"],
                        e.get("WEBULL_REGION_ID", "us"),
                        token_check_duration_seconds=2, token_check_interval_seconds=1,
                        auto_retry=False)
        return TradeClient(api), None
    except Exception as ex:
        return None, f"{type(ex).__name__}: {ex}"


def _json(resp):
    txt = getattr(resp, "text", None) or (resp if isinstance(resp, str) else None)
    try:
        return json.loads(txt) if txt else (resp if isinstance(resp, (dict, list)) else None)
    except Exception:
        return resp if isinstance(resp, (dict, list)) else None


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Gate helpers
# --------------------------------------------------------------------------- #
def is_rth(now: datetime | None = None) -> bool:
    """True only during US regular trading hours (Mon-Fri, 09:30-16:00 ET).
    Deliberately ignores half-days/holidays — a live quote check at the open is
    the real guard; this just blocks the obviously-closed sessions."""
    now = now or datetime.now(ET)
    if now.tzinfo is None:
        now = now.replace(tzinfo=ET)
    now = now.astimezone(ET)
    if now.weekday() >= 5:                 # Sat/Sun
        return False
    return dtime(9, 30) <= now.time() <= dtime(16, 0)


def account_balance() -> dict | None:
    tc, reason = _trade_client()
    if tc is None:
        return {"error": reason}
    try:
        return _json(tc.account_v2.get_account_balance(ACCOUNT_ID))
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}


def _instrument(symbol: str):
    """(instrument_id, fractionable) via the read-only provider; (None, None) on miss."""
    try:
        import webull_sdk_provider as prov
        r = prov.instrument(symbol)
        if r.ok and isinstance(r.data, list) and r.data:
            d = r.data[0]
            return d.get("instrument_id"), (str(d.get("fractionable")).lower() == "true")
        if r.ok and isinstance(r.data, dict):
            return r.data.get("instrument_id"), (str(r.data.get("fractionable")).lower() == "true")
    except Exception:
        pass
    return None, None


def _live_last(symbol: str) -> float | None:
    try:
        import webull_sdk_provider as prov
        r = prov.snapshot(symbol)
        if r.ok and isinstance(r.data, dict):
            return r.data.get("price") or r.data.get("close")
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- #
# Staged-order loading
# --------------------------------------------------------------------------- #
def load_proposed(path: str = PROPOSED_CSV, status: str = "PROPOSED_NOT_SENT") -> list[dict]:
    rows = []
    try:
        with open(path) as fh:
            for r in csv.DictReader(fh):
                if status is None or r.get("status") == status:
                    rows.append(r)
    except FileNotFoundError:
        pass
    return rows


# --------------------------------------------------------------------------- #
# Live recheck (READ-ONLY — safe any time; just degrades when market closed)
# --------------------------------------------------------------------------- #
def live_recheck(rows: list[dict] | None = None) -> list[NameCheck]:
    rows = rows if rows is not None else load_proposed()
    out: list[NameCheck] = []
    for r in rows:
        sym = r.get("symbol", "").upper()
        dnb = _f(r.get("entry_do_not_buy_above"))
        stop = _f(r.get("stop"))
        dollars = _f(r.get("est_dollars"))
        last = _live_last(sym)
        iid, frac = _instrument(sym)
        reasons = []
        verdict = "GO"
        if last is None:
            verdict, reasons = "SKIP", reasons + ["no live quote (market closed or quote unavailable)"]
        elif dnb is not None and last >= dnb:
            verdict, reasons = "SKIP", reasons + [f"gapped to/above do-not-buy {dnb} (last {last})"]
        if iid is None:
            verdict, reasons = "SKIP", reasons + ["could not resolve instrument_id"]
        # marketable limit = min(do_not_buy, last rounded up a hair) — never above DNB
        limit = None
        qty = est_cost = risk = None
        if last is not None and dnb is not None:
            limit = round(min(dnb, last * 1.004), 2)
            if dollars and limit:
                qty = round(dollars / limit, 4)
                est_cost = round(qty * limit, 2)
                if stop:
                    risk = round(qty * (limit - stop), 2)
        out.append(NameCheck(sym, verdict, last, dnb, limit, stop, qty, est_cost, risk,
                             instrument_id=iid, fractionable=frac, reasons=reasons))
    return out


# --------------------------------------------------------------------------- #
# Order placement (gated)
# --------------------------------------------------------------------------- #
def _build_us_stock_order(chk: NameCheck, client_order_id: str, *,
                          side: str = "BUY", order_type: str = "LIMIT",
                          limit_price=None, stop_price=None) -> dict:
    """Build a US single-leg stock-order dict in the shape order_v3 expects.

    The v1 ``tc.order.place_order`` is the Hong-Kong interface and omits the US
    routing fields (market / entrust_type / trading_session / combo_type), so it
    fails server-side with 417 CANT_GET_A_BROKER_FOR_TRADING_INDICATOR. The
    working US path is ``tc.order_v3.place_order(account_id, new_orders=[order])``
    with a symbol-keyed dict (mirrors the webull-openapi-mcp implementation).
    """
    order = {
        "combo_type": "NORMAL",
        "client_order_id": client_order_id,
        "instrument_type": "EQUITY",
        "market": "US",
        "symbol": chk.symbol,
        "order_type": order_type,
        "entrust_type": "QTY",
        "support_trading_session": "CORE",   # CORE = regular trading hours
        "time_in_force": "DAY",
        "side": side,
        "quantity": str(chk.qty),
    }
    if limit_price is not None:
        order["limit_price"] = str(limit_price)
    if stop_price is not None:
        order["stop_price"] = str(stop_price)
    return order


def preview_order_dict(tc, order: dict) -> dict:
    """Read-only cost/fee/BP preview for a single order dict (never places)."""
    try:
        return _json(tc.order_v3.preview_order(ACCOUNT_ID, [order])) or {}
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}


def _place_limit_buy(tc, chk: NameCheck, client_order_id: str) -> dict:
    """Place a single DAY LIMIT BUY via the SDK order_v3 (US) client."""
    order = _build_us_stock_order(chk, client_order_id, side="BUY",
                                  order_type="LIMIT", limit_price=chk.limit)
    try:
        resp = tc.order_v3.place_order(ACCOUNT_ID, [order])
        return {"symbol": chk.symbol, "kind": "entry", "client_order_id": client_order_id,
                "status_code": getattr(resp, "status_code", None),
                "response": _json(resp)}
    except Exception as ex:
        return {"symbol": chk.symbol, "kind": "entry", "client_order_id": client_order_id,
                "error": f"{type(ex).__name__}: {str(ex)[:200]}"}


def place_basket(confirm_phrase: str,
                 dry_run: bool = True,
                 rows: list[dict] | None = None) -> ExecResult:
    """Gated basket execution. By default (dry_run=True) this ONLY previews — it
    never touches an order endpoint. To actually place you must pass the EXACT
    phrase AND dry_run=False AND be inside RTH.

    Protective stops: a STOP_LOSS sell cannot exist before the long is filled in a
    cash account, so this function places ENTRIES only. Stops are returned in the
    plan and must be placed by `place_stops_after_fill` once entries fill (or wired
    as an OTOCO combo via order_v2 after the schema is validated live at the open).
    """
    # GATE 1: exact phrase
    if confirm_phrase != CONFIRM_PHRASE:
        return ExecResult(False, dry_run, True,
                          f"refused: confirm phrase not exact (need '{CONFIRM_PHRASE}')")
    # GATE 2: RTH only (also blocks weekends/closed) — even for dry runs we report it
    rth = is_rth()
    rows = rows if rows is not None else load_proposed()
    checks = live_recheck(rows)
    bal = account_balance()

    if not rth and not dry_run:
        return ExecResult(False, dry_run, True,
                          "refused: market is CLOSED — no resting orders into the auction; "
                          "the live gap/spread check requires RTH",
                          balance=bal, checks=checks)

    # DRY RUN: preview only, never place
    if dry_run:
        return ExecResult(False, True, False,
                          "dry-run preview only (pass dry_run=False during RTH to place)",
                          balance=bal, checks=checks)

    # LIVE PLACE PATH (only reachable: exact phrase + dry_run=False + RTH)
    tc, reason = _trade_client()
    if tc is None:
        return ExecResult(False, False, True, f"refused: trade client unavailable: {reason}",
                          balance=bal, checks=checks)
    orders = []
    by_sym = {r.get("symbol", "").upper(): r for r in rows}
    for chk in checks:
        if chk.verdict != "GO":
            orders.append({"symbol": chk.symbol, "skipped": True, "reasons": chk.reasons})
            continue
        coid = by_sym.get(chk.symbol, {}).get("client_order_id") or f"JARVIS-{chk.symbol}"
        orders.append(_place_limit_buy(tc, chk, coid))
    placed_any = any("error" not in o and not o.get("skipped") for o in orders)
    return ExecResult(placed_any, False, False,
                      "entries submitted (place protective stops after fills)",
                      balance=bal, checks=checks, orders=orders)


# --------------------------------------------------------------------------- #
# Human-readable preview
# --------------------------------------------------------------------------- #
def format_checks(checks: list[NameCheck]) -> str:
    lines = ["  sym    verdict  last      do-not-buy  limit     stop      qty       $cost   risk   frac"]
    for c in checks:
        lines.append(
            f"  {c.symbol:6} {c.verdict:5}  "
            f"{(c.last or 0):8.2f}  {(c.do_not_buy or 0):9.2f}  {(c.limit or 0):8.2f}  "
            f"{(c.stop or 0):8.2f}  {(c.qty or 0):8.4f}  {(c.est_cost or 0):6.2f}  "
            f"{(c.risk or 0):5.2f}  {('Y' if c.fractionable else '?')}"
        )
        for r in c.reasons:
            lines.append(f"         ! {r}")
    return "\n".join(lines)


if __name__ == "__main__":
    # READ-ONLY by default: dry-run preview of the staged basket.
    res = place_basket(CONFIRM_PHRASE, dry_run=True)
    print("=" * 72)
    print("  WEBULL SDK EXECUTION — DRY-RUN PREVIEW (no orders placed)")
    print("=" * 72)
    print(f"  RTH now: {is_rth()}   |   refused: {res.refused}   |   {res.reason}")
    if isinstance(res.balance, dict):
        b = res.balance
        cash = b.get("cash_balance") or b.get("settled_funds") or b.get("net_liquidation_value")
        print(f"  account {ACCOUNT_ID}  bal-keys={list(b.keys())[:6]}")
    print(format_checks(res.checks))
