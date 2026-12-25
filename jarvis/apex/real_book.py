"""The operator's real-money accounts, READ-ONLY, for the live dashboard.

Two sources, because the two brokers offer different things:

**Robinhood**, live, through the existing MCP client constructed with
`allow_writes=False` -- a write tool raises before it reaches the network, so
nothing here can trade. Every account the login can see is listed, including
the ones JARVIS may not trade.

**Fidelity** has no API for individual accounts, and aggregators are paid
providers this project does not add. So Fidelity comes from the positions CSV
the operator downloads from Fidelity ("Download" on the Positions page). The
HOLDINGS are as of that file; the dashboard prices them live, so P&L moves
while the quantities wait for the next download. The file's age is shown
beside it so a stale export cannot pass for current.

Account numbers are masked to their last four digits everywhere they leave
this module.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "RealAccount",
    "RealHolding",
    "find_fidelity_csv",
    "parse_fidelity_csv",
    "read_robinhood",
]

#: Fidelity's download is named like Portfolio_Positions_Sep-23-2026.csv.
FIDELITY_GLOB = "Portfolio_Positions_*.csv"

#: Money-market sweep funds hold cash, not a position to price.
CASH_SYMBOLS = {"SPAXX", "FDRXX", "FZFXX", "SPRXX", "FCASH", "CORE"}


@dataclass
class RealHolding:
    symbol: str
    quantity: float
    avg_cost: float | None = None
    last_price: float | None = None  # broker's own, used only if no live quote


@dataclass
class RealAccount:
    broker: str
    name: str
    number: str  # masked
    cash: float = 0.0
    reported_value: float | None = None
    holdings: list[RealHolding] = field(default_factory=list)
    as_of: str | None = None
    note: str = ""
    # Value the broker reports outside cash and equities (crypto, options, ...),
    # label -> dollars. Counted in the account total; not priced by JARVIS.
    other: dict[str, float] = field(default_factory=dict)


def _mask(number: str | None) -> str:
    n = str(number or "")
    return f"****{n[-4:]}" if n else "****"


def read_robinhood() -> list[RealAccount]:
    """Every Robinhood account the login can see. Read-only by construction."""
    from jarvis.providers.broker.adapter import RobinhoodBroker
    from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
    from jarvis.providers.broker.oauth import RobinhoodOAuthClient

    out: list[RealAccount] = []
    now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as client:
        payload = client.get_accounts() or {}
        for a in (payload.get("data") or payload).get("accounts", []):
            if a.get("deactivated") or a.get("permanently_deactivated"):
                continue
            number = str(a.get("account_number") or "")
            label = str(a.get("nickname") or a.get("brokerage_account_type") or a.get("type") or "")
            try:
                pf = RobinhoodBroker(client, number).get_portfolio()
            except Exception as exc:  # one bad account must not hide the others
                out.append(RealAccount("Robinhood", label, _mask(number), as_of=now,
                                       note=f"unreadable: {type(exc).__name__}"))
                continue
            other = {k: v for k, v in (("Crypto", float(pf.crypto_value or 0)),
                                       ("Options", float(pf.options_value or 0))) if abs(v) >= 0.005}
            # Anything else Robinhood counts (mutual funds, bonds, event contracts):
            # the part of its total not explained by equities, cash and the above.
            rest = (float(pf.total_value or 0) - float(pf.equity_value or 0) - float(pf.cash or 0)
                    - sum(other.values()))
            if abs(rest) >= 0.01:
                other["Other (Robinhood-reported)"] = rest
            out.append(RealAccount(
                broker="Robinhood", name=label, number=_mask(number), other=other,
                cash=float(pf.cash or 0), reported_value=float(pf.total_value or 0),
                holdings=[
                    RealHolding(p.symbol, float(p.quantity),
                                float(p.average_buy_price) if p.average_buy_price else None,
                                float(p.last_price) if p.last_price else None)
                    for p in pf.positions
                ],
                as_of=now,
            ))
    return out


def find_fidelity_csv(folders: list[Path]) -> Path | None:
    """The newest Fidelity positions export in any of `folders`."""
    found = [p for f in folders if f.exists() for p in f.glob(FIDELITY_GLOB)]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def _num(text: str | None) -> float | None:
    t = (text or "").strip().replace("$", "").replace(",", "").replace("+", "").replace("%", "")
    if t in ("", "--", "n/a", "N/A"):
        return None
    try:
        return float(t)
    except ValueError:
        return None


class _Caseless(dict):
    """Row lookup that ignores header capitalisation."""

    def __init__(self, raw: dict) -> None:
        super().__init__({(k or "").strip().lower(): v for k, v in raw.items()})

    def get(self, key, default=None):
        return super().get(key.lower(), default)


def parse_fidelity_csv(text: str, as_of: str | None = None) -> list[RealAccount]:
    """Parse Fidelity's positions export. Tolerant of its footer and blanks.

    Fidelity appends a disclaimer after the table and uses "--" for missing
    values; rows without an account number are skipped rather than guessed at.
    """
    # Header capitalisation varies between Fidelity export versions ("Account
    # Number" in older files, "Account number" as of 2026-09), so keys are
    # matched case-insensitively.
    start = text.lower().find("account number")
    if start < 0:
        return []
    reader = csv.DictReader(io.StringIO(text[start:]))
    accounts: dict[str, RealAccount] = {}
    for raw in reader:
        row = _Caseless(raw)
        number = (row.get("Account Number") or "").strip()
        symbol = (row.get("Symbol") or "").strip().rstrip("*").upper()
        if not number or not symbol or not number[0].isalnum():
            continue
        acct = accounts.setdefault(number, RealAccount(
            broker="Fidelity", name=(row.get("Account Name") or "").strip(),
            number=_mask(number), as_of=as_of,
        ))
        value = _num(row.get("Current Value"))
        if symbol in CASH_SYMBOLS or (row.get("Description") or "").upper().startswith("CASH"):
            acct.cash += value or 0.0
            continue
        qty = _num(row.get("Quantity"))
        if qty is None:
            continue
        acct.holdings.append(RealHolding(
            symbol=symbol, quantity=qty,
            avg_cost=_num(row.get("Average Cost Basis")),
            last_price=_num(row.get("Last Price")),
        ))
        acct.reported_value = (acct.reported_value or 0.0) + (value or 0.0)
    for acct in accounts.values():
        if acct.reported_value is not None:
            acct.reported_value += acct.cash
    return list(accounts.values())
