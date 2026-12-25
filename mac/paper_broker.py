#!/usr/bin/env python3
"""
paper_broker.py — a fully-isolated SIMULATED broker (no real money, ever).

SAFETY (the whole point):
  - This module NEVER imports or calls any live execution path (no webull.trade,
    no place_stock_order, no MCP order tools). It only mutates a local JSON ledger.
  - The account id is the literal sentinel "PAPER-SIM"; there is no way to route a
    fill to a real Webull account from here. Tests enforce both invariants.
  - Fills are simulated from live/last quotes you pass in (price_quote=), so the
    sim is realistic, but it is still 100% simulated.

Supports stocks and options (100x multiplier). Cash-account semantics by default
(no margin / no shorting) — configurable.
"""
from __future__ import annotations
import os, csv, json, datetime, uuid
from dataclasses import dataclass, field, asdict

ACCOUNT_ID = "PAPER-SIM"                       # sentinel — never a real account
STATE_PATH = os.path.expanduser("~/.paper_account.json")
LEDGER_PATH = os.path.expanduser("~/.paper_ledger.csv")
LIVE_TRADING = False                           # immutable here; this engine is sim-only


@dataclass
class Position:
    symbol: str
    qty: float
    avg_cost: float
    asset_type: str = "stock"                  # stock | option
    multiplier: int = 1                        # 100 for options
    meta: dict = field(default_factory=dict)   # option: underlying/strike/expiry/right


@dataclass
class Fill:
    order_id: str
    ts: str
    symbol: str
    side: str
    qty: float
    price: float
    asset_type: str
    notional: float
    status: str                                # filled | rejected | working
    reason: str = ""


class PaperBroker:
    def __init__(self, starting_cash: float = 100_000.0, allow_short: bool = False,
                 allow_margin: bool = False, slippage_bps: float = 2.0,
                 state_path: str = STATE_PATH, ledger_path: str = LEDGER_PATH):
        self.account_id = ACCOUNT_ID
        self.allow_short = allow_short
        self.allow_margin = allow_margin
        self.slippage_bps = slippage_bps
        self.state_path = state_path
        self.ledger_path = ledger_path
        self.cash = starting_cash
        self.starting_cash = starting_cash
        self.realized_pnl = 0.0
        self.positions: dict[str, Position] = {}
        self._load()

    # --- fill pricing from a quote dict {bid,ask,last/price} ---
    def _fill_price(self, side: str, order_type: str, limit_price, quote: dict):
        bid = quote.get("bid"); ask = quote.get("ask")
        last = quote.get("last") or quote.get("price") or quote.get("close")
        ref_buy = ask or last
        ref_sell = bid or last
        slip = self.slippage_bps / 1e4
        if order_type.upper() == "MARKET":
            if ref_buy is None or ref_sell is None:
                return None, "no quote"
            return (ref_buy * (1 + slip), "") if side.upper() == "BUY" \
                else (ref_sell * (1 - slip), "")
        # LIMIT: fill only if marketable now
        if limit_price is None:
            return None, "limit_price required"
        if side.upper() == "BUY":
            if ref_buy is not None and limit_price >= ref_buy:
                return min(limit_price, ref_buy), ""
            return None, "limit not marketable (would rest)"
        else:
            if ref_sell is not None and limit_price <= ref_sell:
                return max(limit_price, ref_sell), ""
            return None, "limit not marketable (would rest)"

    def place_order(self, symbol: str, side: str, qty: float, *, order_type: str = "MARKET",
                    limit_price: float | None = None, price_quote: dict,
                    asset_type: str = "stock") -> Fill:
        oid = "PAPER-" + uuid.uuid4().hex[:10]
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        mult = 100 if asset_type == "option" else 1

        def rej(reason):
            f = Fill(oid, ts, symbol, side, qty, 0.0, asset_type, 0.0, "rejected", reason)
            self._log(f); return f

        if qty <= 0:
            return rej("qty<=0")
        price, why = self._fill_price(side, order_type, limit_price, price_quote)
        if price is None:
            f = Fill(oid, ts, symbol, side, qty, 0.0, asset_type, 0.0, "working", why)
            self._log(f); return f
        notional = price * qty * mult

        if side.upper() == "BUY":
            if not self.allow_margin and notional > self.cash + 1e-9:
                return rej(f"insufficient cash ${self.cash:.2f} < ${notional:.2f}")
            self.cash -= notional
            self._apply(symbol, qty, price, asset_type, mult)
        else:  # SELL
            pos = self.positions.get(symbol)
            held = pos.qty if pos else 0.0
            if not self.allow_short and qty > held + 1e-9:
                return rej(f"no shares to sell (hold {held})")
            if pos:
                self.realized_pnl += (price - pos.avg_cost) * min(qty, held) * mult
            self.cash += notional
            self._apply(symbol, -qty, price, asset_type, mult)

        f = Fill(oid, ts, symbol, side, qty, round(price, 4), asset_type,
                 round(notional, 2), "filled")
        self._log(f); self._save()
        return f

    def _apply(self, symbol, signed_qty, price, asset_type, mult):
        pos = self.positions.get(symbol)
        if pos is None:
            if signed_qty > 0:
                self.positions[symbol] = Position(symbol, signed_qty, price, asset_type, mult)
            return
        new_qty = pos.qty + signed_qty
        if abs(new_qty) < 1e-9:
            del self.positions[symbol]
        elif signed_qty > 0:  # adding
            pos.avg_cost = (pos.avg_cost * pos.qty + price * signed_qty) / new_qty
            pos.qty = new_qty
        else:                  # reducing (avg_cost unchanged)
            pos.qty = new_qty

    # --- valuation ---
    def market_value(self, quotes: dict) -> float:
        mv = 0.0
        for s, p in self.positions.items():
            q = quotes.get(s, {})
            px = q.get("last") or q.get("price") or q.get("close") or p.avg_cost
            mv += px * p.qty * p.multiplier
        return mv

    def equity(self, quotes: dict) -> float:
        return self.cash + self.market_value(quotes)

    def unrealized_pnl(self, quotes: dict) -> float:
        u = 0.0
        for s, p in self.positions.items():
            q = quotes.get(s, {})
            px = q.get("last") or q.get("price") or q.get("close") or p.avg_cost
            u += (px - p.avg_cost) * p.qty * p.multiplier
        return u

    def summary(self, quotes: dict | None = None) -> dict:
        quotes = quotes or {}
        return {"account": self.account_id, "cash": round(self.cash, 2),
                "equity": round(self.equity(quotes), 2),
                "realized_pnl": round(self.realized_pnl, 2),
                "unrealized_pnl": round(self.unrealized_pnl(quotes), 2),
                "positions": {s: asdict(p) for s, p in self.positions.items()},
                "live_trading": LIVE_TRADING}

    # --- persistence ---
    def _log(self, f: Fill):
        new = not os.path.exists(self.ledger_path)
        with open(self.ledger_path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["order_id", "ts", "symbol", "side", "qty", "price",
                            "asset_type", "notional", "status", "reason"])
            w.writerow([f.order_id, f.ts, f.symbol, f.side, f.qty, f.price,
                        f.asset_type, f.notional, f.status, f.reason])

    def _save(self):
        json.dump({"cash": self.cash, "starting_cash": self.starting_cash,
                   "realized_pnl": self.realized_pnl,
                   "positions": {s: asdict(p) for s, p in self.positions.items()}},
                  open(self.state_path, "w"), indent=2)

    def _load(self):
        try:
            d = json.load(open(self.state_path))
            self.cash = d.get("cash", self.cash)
            self.starting_cash = d.get("starting_cash", self.starting_cash)
            self.realized_pnl = d.get("realized_pnl", 0.0)
            self.positions = {s: Position(**p) for s, p in d.get("positions", {}).items()}
        except (FileNotFoundError, json.JSONDecodeError):
            pass


if __name__ == "__main__":
    b = PaperBroker(starting_cash=100_000.0, state_path="/tmp/_pb.json", ledger_path="/tmp/_pb.csv")
    print("buy:", b.place_order("AAPL", "BUY", 10, order_type="MARKET",
                                price_quote={"bid": 290.9, "ask": 291.1, "last": 291.0}))
    print("sell:", b.place_order("AAPL", "SELL", 10, order_type="MARKET",
                                 price_quote={"bid": 295.0, "ask": 295.2, "last": 295.1}))
    print("summary:", b.summary())
