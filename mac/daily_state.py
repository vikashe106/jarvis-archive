"""
Canonical live portfolio state for the daily decision loop.

The daily questions ("should I hold MY portfolio?", "reallocate?") are only as
accurate as the system's knowledge of what you ACTUALLY hold right now. This
module turns Robinhood MCP read-only output (accounts + positions + quotes) into
ONE canonical PortfolioState and writes the files the rest of the stack reads
(`~/.weekly_state.json` for weekly_update/open_risk; `pnl_state` for the circuit
breaker/bankroll). Claude pulls the live data via MCP and calls `build_state`;
this module never touches the broker and never holds credentials.

`build_state` is PURE (inject the normalized dicts) and unit-tested. Cost basis
is OPTIONAL — if the broker doesn't expose it, it stays None and tax impact is
labeled unavailable downstream (never faked).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

WEEKLY_STATE = Path.home() / ".weekly_state.json"
RH_POSITIONS = Path.home() / ".rh_positions.json"   # open_risk.from_robinhood_export reads this


@dataclass
class Position:
    ticker: str
    shares: float
    price: float
    value: float
    account: str
    weight: float = 0.0
    cost_basis: float | None = None        # per-share; None if broker doesn't expose lots
    unrealized_pct: float | None = None


@dataclass
class PortfolioState:
    as_of: str
    total_equity: float
    total_cash: float
    positions: list = field(default_factory=list)   # list[Position]
    accounts: list = field(default_factory=list)     # [{id, equity, cash, nickname}]
    notes: list = field(default_factory=list)

    @property
    def invested_pct(self) -> float:
        inv = self.total_equity - self.total_cash
        return inv / self.total_equity if self.total_equity > 0 else 0.0


def build_state(accounts: list[dict], positions: list[dict],
                as_of: str | None = None) -> PortfolioState:
    """accounts: [{id, equity, cash, nickname?}].  positions: [{ticker, shares,
    price, account, cost_basis?}]. Pure: weights/values/totals computed here."""
    as_of = as_of or datetime.now().strftime("%Y-%m-%d %H:%M")
    total_equity = float(sum(a.get("equity", 0) for a in accounts))
    total_cash = float(sum(a.get("cash", 0) for a in accounts))
    pos = []
    for p in positions:
        sh, px = float(p.get("shares", 0)), float(p.get("price", 0))
        val = sh * px
        cb = p.get("cost_basis")
        up = ((px / cb - 1) if (cb not in (None, 0)) else None)
        pos.append(Position(ticker=p["ticker"].upper(), shares=sh, price=px, value=val,
                            account=str(p.get("account", "")), cost_basis=cb,
                            unrealized_pct=up))
    denom = total_equity if total_equity > 0 else sum(x.value for x in pos) or 1.0
    for x in pos:
        x.weight = x.value / denom
    notes = []
    if any(x.cost_basis is None for x in pos):
        notes.append("cost basis missing for some positions — tax impact unavailable "
                     "for those (not faked).")
    return PortfolioState(as_of=as_of, total_equity=total_equity, total_cash=total_cash,
                          positions=pos, accounts=accounts, notes=notes)


def write_state(state: PortfolioState, account_id: str | None = None,
                update_pnl: bool = True) -> None:
    """Write the canonical files the rest of the stack consumes."""
    acct = account_id or (state.accounts[0]["id"] if state.accounts else "")
    blob = {"as_of": state.as_of, "account": acct, "equity": state.total_equity,
            "cash": state.total_cash,
            "positions": [{"ticker": p.ticker, "shares": p.shares, "price": p.price,
                           "value": p.value, "weight": p.weight, "stop": None,
                           "cost_basis": p.cost_basis} for p in state.positions]}
    try:
        WEEKLY_STATE.write_text(json.dumps(blob, indent=2))
        # open_risk.from_robinhood_export shape (positions with ticker/shares/value)
        RH_POSITIONS.write_text(json.dumps({"as_of": state.as_of,
            "positions": blob["positions"]}, indent=2))
    except Exception:
        pass
    if update_pnl and state.total_equity > 0:
        try:
            import pnl_state
            pnl_state.update(state.total_equity)
        except Exception:
            pass


def format_state(s: PortfolioState) -> str:
    L = [f"PORTFOLIO STATE @ {s.as_of}",
         f"  total equity ${s.total_equity:,.2f}  cash ${s.total_cash:,.2f}  "
         f"invested {s.invested_pct:.0%}"]
    for p in sorted(s.positions, key=lambda x: -x.value):
        up = f"  ({p.unrealized_pct:+.0%})" if p.unrealized_pct is not None else ""
        L.append(f"    {p.ticker:<6} {p.shares:>10.4f} @ ${p.price:>8.2f} = "
                 f"${p.value:>10.2f}  {p.weight:>5.1%}{up}  [{p.account}]")
    for n in s.notes:
        L.append(f"  ⚠ {n}")
    return "\n".join(L)


def main() -> int:
    # demo with injected (fake) data — live path is fed by Robinhood MCP
    accts = [{"id": "ACCT1", "equity": 1000.0, "cash": 200.0, "nickname": "demo"}]
    poss = [{"ticker": "QQQ", "shares": 2, "price": 300, "account": "ACCT1", "cost_basis": 250},
            {"ticker": "SGOV", "shares": 2, "price": 100, "account": "ACCT1"}]
    print(format_state(build_state(accts, poss)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
