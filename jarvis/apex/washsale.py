"""Wash-sale check across the operator's accounts (plan P2 #10). Read-only, advisory.

IRS rule (Publication 550): a loss on a sale is disallowed if substantially
identical stock is bought within 30 days BEFORE or AFTER the sale -- in ANY of
the taxpayer's accounts, including IRAs/Roth IRAs (where the loss is then lost
for good, not deferred). This module only ever says a sale is CLEAR when every
account's purchase history is covered; otherwise it says it cannot confirm.

"Substantially identical" is judged here by exact symbol only, which is the
minimum: different share classes, options and closely tracking funds can also
count and are NOT detected. Not tax advice.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

WINDOW = dt.timedelta(days=30)


@dataclass(frozen=True)
class Trade:
    account: str
    symbol: str
    side: str          # "buy" | "sell"
    when: dt.date
    qty: float
    price: float


def check_position(symbol: str, account: str, unrealized: float | None, trades: list[Trade],
                   today: dt.date, uncovered_accounts: list[str], ira_accounts: list[str]) -> dict:
    """Status of selling this position TODAY."""
    sym = symbol.upper()
    recent_buys = [t for t in trades if t.symbol.upper() == sym and t.side == "buy"
                   and today - WINDOW <= t.when <= today]
    out = {"symbol": sym, "account": account, "unrealized": unrealized}
    if account in ira_accounts:
        out.update(status="tax-sheltered",
                   detail="inside an IRA/Roth a loss is never deductible, so selling here has no wash-sale "
                          "effect; buying this symbol here CAN wash a loss sold in a taxable account")
        return out
    if unrealized is None or unrealized >= 0:
        out.update(status="no loss", detail="selling at a gain or flat: wash-sale rules do not apply")
        return out
    if recent_buys:
        b = max(recent_buys, key=lambda t: t.when)
        ira = b.account in ira_accounts
        out.update(status="window open",
                   detail=f"bought {b.qty:g} on {b.when} in {b.account}; a loss sale before "
                          f"{b.when + WINDOW + dt.timedelta(days=1)} would be "
                          + ("permanently disallowed (IRA purchase)" if ira else "disallowed and added to the new lot's basis"))
        return out
    if uncovered_accounts:
        out.update(status="cannot confirm",
                   detail="no purchase in the last 30 days in the covered accounts, but "
                          f"{', '.join(uncovered_accounts)} history is not available")
        return out
    out.update(status="clear today",
               detail=f"no purchase in 30 days in any account; do not buy {sym} again before "
                      f"{today + WINDOW + dt.timedelta(days=1)} (any account, including the Roth)")
    return out


def realized_flags(trades: list[Trade], today: dt.date) -> list[dict]:
    """Sales in the last 30 days that may already have triggered a wash sale:
    the same symbol was bought within 30 days either side of the sale."""
    out = []
    for s in (t for t in trades if t.side == "sell" and today - WINDOW <= t.when <= today):
        buys = [b for b in trades if b.side == "buy" and b.symbol == s.symbol
                and abs((b.when - s.when).days) <= 30 and b.when != s.when]
        if buys:
            out.append({"symbol": s.symbol, "sold": s.when.isoformat(), "account": s.account,
                        "buys": [f"{b.when} {b.account} {b.qty:g}" for b in buys],
                        "note": "if this sale was at a loss, the loss may be (partly) disallowed; "
                                "the broker's 1099-B is authoritative for its own account"})
    return out
