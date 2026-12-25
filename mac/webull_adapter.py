"""
Webull MCP -> canonical PortfolioState adapter.

The decision stack is broker-agnostic: `daily_state.build_state()` consumes
NORMALIZED dicts. This module maps the Webull OpenAPI MCP responses
(get_account_list / get_account_balance / get_account_positions) onto those
normalized dicts — the Webull analogue of the inline Robinhood mapping.

IMPORTANT: I have not yet seen LIVE Webull MCP output (its tools load only after
a Claude Code restart). So every field read is DEFENSIVE — it tries the common
Webull/OpenAPI field-name variants and parses decimal-strings-or-numbers — and
unknown shapes degrade to 0/None rather than crashing. On the first live call we
confirm the exact field names and tighten this. Pure + unit-tested against
synthetic Webull-shaped payloads.

Usage (Claude calls the MCP tools, passes the JSON here):
    accts   = wb.normalize_accounts(get_account_list_response)
    for a in accts:
        bal = wb.normalize_balance(get_account_balance_response[a['id']])
        pos = wb.normalize_positions(get_account_positions_response[a['id']], a['id'])
    accounts, positions = wb.to_state_inputs(accts, balances, positions_by_acct)
    state = daily_state.build_state(accounts, positions)
"""

from __future__ import annotations

import re


def _text_payload(resp):
    """Return the inner formatted-TEXT string if this is a live MCP response.

    The Webull OpenAPI MCP server returns presentation-formatted text wrapped as
    {"result": "=== ... ===\\n..."} (NOT raw JSON). VALIDATED live 2026-06-14.
    Returns the string for the text path, or None to fall through to JSON.
    """
    if isinstance(resp, str):
        return resp
    if isinstance(resp, dict) and isinstance(resp.get("result"), str):
        return resp["result"]
    return None


def _unwrap(resp):
    """Webull/MCP responses often nest under 'data'. Return the inner payload."""
    if isinstance(resp, dict):
        for k in ("data", "result", "payload"):
            if k in resp and isinstance(resp[k], (dict, list)):
                return resp[k]
    return resp


# --------------------------------------------------------------------------- #
# live-MCP TEXT parsers  (server returns formatted text, not JSON)
#   Each turns the formatted block into the SAME dict shape the JSON
#   normalizers below already consume, so the tested logic is reused.
# --------------------------------------------------------------------------- #
def _kv(text: str, label: str):
    """Value after a 'Label:  value' line (whitespace/colon tolerant)."""
    m = re.search(rf"{re.escape(label)}\s*:\s*(.+)", text)
    return m.group(1).strip() if m else None


def _parse_account_list_text(text: str) -> list[dict]:
    """'=== Account List ===' block -> [{account_id, account_type, nickname}]."""
    out = []
    for line in text.splitlines():
        if "ID:" not in line:
            continue
        rec = {}
        for key, label in (("account_id", "ID"), ("account_type", "Type"),
                           ("nickname", "Label"), ("account_number", "Number")):
            # each field ends at the next "<TwoOrMoreSpaces><Word>:" or EOL
            m = re.search(rf"{label}:\s*(.+?)(?:\s{{2,}}\w[\w ]*:|$)", line)
            if m:
                rec[key] = m.group(1).strip()
        if rec.get("account_id"):
            out.append(rec)
    return out


def _parse_balance_text(text: str) -> dict:
    """'=== Account Balance ===' block -> JSON-shaped balance dict."""
    return {
        "net_liquidation_value": _kv(text, "Net Liquidation"),
        "cash_balance": _kv(text, "Total Cash Balance") or _kv(text, "Settled Cash"),
        "buying_power": _kv(text, "Buying Power"),
    }


def _parse_positions_text(text: str) -> list[dict]:
    """Positions block -> list of JSON-shaped position dicts.

    NOTE: account was empty at validation time, so the POPULATED layout is
    INFERRED (handles the confirmed 'No data available.' empty case). Tighten
    against a real position before trusting non-empty output.
    """
    if "No data available" in text:
        return []
    out = []
    for line in text.splitlines():
        sym = re.search(r"(?:Symbol|Ticker)\s*:\s*([A-Za-z.\-]+)", line)
        if not sym:
            continue
        out.append({
            "symbol": sym.group(1),
            "quantity": _kv(line, "Quantity") or _kv(line, "Qty"),
            "last_price": _kv(line, "Last Price") or _kv(line, "Price"),
            "cost_price": _kv(line, "Avg Cost") or _kv(line, "Cost"),
            "market_value": _kv(line, "Market Value"),
        })
    return out


def _num(x, default=0.0):
    """Parse a decimal-string-or-number; '' / None / junk -> default."""
    if x is None or x == "":
        return default
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _first(d: dict, *keys, default=None):
    """First present, non-empty value among candidate keys (case-insensitive)."""
    if not isinstance(d, dict):
        return default
    lower = {k.lower(): v for k, v in d.items()}
    for k in keys:
        v = lower.get(k.lower())
        if v not in (None, ""):
            return v
    return default


def _as_list(payload, *list_keys):
    """Coerce a payload into a list of records (handles {'positions':[...]} etc.)."""
    payload = _unwrap(payload)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in list_keys:
            v = _first(payload, k)
            if isinstance(v, list):
                return v
        # single-record dict
        return [payload] if payload else []
    return []


# --------------------------------------------------------------------------- #
# normalizers (one per Webull tool)
# --------------------------------------------------------------------------- #
def normalize_accounts(resp) -> list[dict]:
    """get_account_list -> [{id, type, nickname}]. Accepts live TEXT or JSON."""
    txt = _text_payload(resp)
    records = _parse_account_list_text(txt) if txt is not None \
        else _as_list(resp, "accounts", "account_list", "items")
    out = []
    for a in records:
        aid = _first(a, "account_id", "accountId", "id", "account_number",
                     "secAccountId", "sec_account_id")
        if aid is None:
            continue
        out.append({"id": str(aid),
                    "type": _first(a, "account_type", "accountType", "type", default=""),
                    "nickname": _first(a, "nickname", "name", "account_name", default="")})
    return out


def normalize_balance(resp) -> dict:
    """get_account_balance -> {equity, cash, buying_power}. Equity = total account
    value (net liquidation); cash = settled/available cash. Live TEXT or JSON."""
    txt = _text_payload(resp)
    if txt is not None:
        b = _parse_balance_text(txt)
    else:
        b = _unwrap(resp)
        if isinstance(b, list) and b:
            b = b[0]
    equity = _num(_first(b, "total_asset", "totalAsset", "net_liquidation_value",
                         "netLiquidationValue", "total_market_value", "totalMarketValue",
                         "account_value", "total_equity", "equity"))
    cash = _num(_first(b, "cash_balance", "cashBalance", "settled_cash", "available_cash",
                       "availableCash", "cash"))
    bp = _num(_first(b, "buying_power", "buyingPower", "day_buying_power", default=None),
              default=cash)
    return {"equity": equity, "cash": cash, "buying_power": bp}


def normalize_positions(resp, account_id: str = "") -> list[dict]:
    """get_account_positions -> [{ticker, shares, price, cost_basis, value, account}].
    Price prefers a live/last field; falls back to market_value/shares when absent.
    Accepts live TEXT or JSON."""
    txt = _text_payload(resp)
    records = _parse_positions_text(txt) if txt is not None \
        else _as_list(resp, "positions", "holdings", "items")
    out = []
    for p in records:
        sym = _first(p, "symbol", "ticker", "instrument", "stock_symbol")
        if not sym:
            continue
        shares = _num(_first(p, "quantity", "qty", "position", "shares", "holding_quantity"))
        price = _num(_first(p, "last_price", "lastPrice", "market_price", "marketPrice",
                            "last_done", "price", default=None), default=None) \
            if _first(p, "last_price", "lastPrice", "market_price", "marketPrice",
                      "last_done", "price", default=None) is not None else None
        cost = _first(p, "cost_price", "costPrice", "avg_cost", "avgCost",
                      "average_cost", "averageCost", "cost_basis", default=None)
        cost = _num(cost, default=None) if cost is not None else None
        mval = _num(_first(p, "market_value", "marketValue", "value", default=None),
                    default=None) if _first(p, "market_value", "marketValue", "value",
                                            default=None) is not None else None
        if price is None and mval is not None and shares:
            price = mval / shares            # derive price from market value
        out.append({"ticker": str(sym).upper(), "shares": shares,
                    "price": price if price is not None else 0.0,
                    "cost_basis": cost, "account": str(account_id),
                    "market_value": mval})
    return out


def to_state_inputs(accounts: list[dict], balances: dict, positions_by_acct: dict
                    ) -> tuple[list[dict], list[dict]]:
    """Combine normalized pieces into daily_state.build_state() inputs.
      balances: {account_id: normalize_balance(...)}
      positions_by_acct: {account_id: normalize_positions(...)}"""
    accts = []
    for a in accounts:
        bal = balances.get(a["id"], {})
        accts.append({"id": a["id"], "equity": bal.get("equity", 0.0),
                      "cash": bal.get("cash", 0.0), "nickname": a.get("nickname", "")})
    positions = []
    for aid, plist in positions_by_acct.items():
        positions.extend(plist)
    return accts, positions


# --------------------------------------------------------------------------- #
# market-data normalizer (for the optional price_source Webull backend)
# --------------------------------------------------------------------------- #
def normalize_bars(resp) -> list[dict]:
    """get_stock_bars(_single) -> [{date, open, high, low, close, volume}] ascending."""
    out = []
    for bar in _as_list(resp, "bars", "candles", "data", "items"):
        ts = _first(bar, "timestamp", "time", "date", "trade_time", "tradeTime")
        out.append({"date": ts,
                    "open": _num(_first(bar, "open", "o", "openPrice")),
                    "high": _num(_first(bar, "high", "h", "highPrice")),
                    "low": _num(_first(bar, "low", "l", "lowPrice")),
                    "close": _num(_first(bar, "close", "c", "closePrice", "last")),
                    "volume": _num(_first(bar, "volume", "v", "vol"))})
    return [b for b in out if b["close"] > 0]


def snapshot_price(resp) -> float | None:
    """get_stock_snapshot/get_stock_quotes -> a single current price, or None."""
    s = _unwrap(resp)
    if isinstance(s, list) and s:
        s = s[0]
    px = _first(s, "last_price", "lastPrice", "last_done", "price", "close",
                "last", default=None)
    v = _num(px, default=None) if px is not None else None
    return v if v else None
