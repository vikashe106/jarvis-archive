"""Would this paper book be buildable at the operator's REAL account size?

The sandbox books have $1,000,000; the in-scope real account (Robinhood
Agentic) is small, e.g. $2,000. At that size many positions round to zero whole
shares -- and whole shares are required, because a fractional position cannot
carry a broker-side stop. A $1M paper result for a book that cannot be built
at $2k says nothing about what the operator could actually do.

`scale()` maps each paper position to the same weight of the real NAV in
whole shares (rounding DOWN, never borrowing: cash is spent only once) and
reports what is lost. Pure function; the NAV is read from the real-money
recorder by `real_nav()`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from jarvis.paths import data_root

#: The only real account the strategy may ever trade (CLAUDE.md: broker reality).
IN_SCOPE_ACCOUNT = "Robinhood ****0002"
MAX_POSITION_PCT = 0.15  # config/risk_policy.yaml max_position_pct; read-only mirror


@dataclass(frozen=True)
class ScaledPosition:
    symbol: str
    paper_weight: float
    price: float
    shares: int
    real_weight: float
    feasible: bool
    reason: str


def real_nav(path: Path | None = None) -> float | None:
    """Latest recorded value of the in-scope real account, or None."""
    path = path or data_root() / "real" / "history.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            v = json.loads(line).get("accounts", {}).get(IN_SCOPE_ACCOUNT)
        except ValueError:
            continue
        if v:
            return float(v)
    return None


def scale(positions: list[dict], paper_nav: float, nav: float,
          max_position_pct: float = MAX_POSITION_PCT) -> dict:
    """positions: [{symbol, value, price}] from a paper snapshot."""
    rows: list[ScaledPosition] = []
    cash = nav
    for p in sorted(positions, key=lambda p: -(p.get("value") or 0)):
        price, value = p.get("price"), p.get("value") or 0.0
        if not price or price <= 0 or paper_nav <= 0:
            continue
        w = value / paper_nav
        shares = math.floor(min(w * nav, cash) / price)
        reason = ""
        if shares == 0:
            reason = (f"one share (${price:,.0f}) is {price / nav:.0%} of the account"
                      if price > w * nav else "no cash left")
        rw = shares * price / nav
        if shares and rw > max_position_pct:
            shares = math.floor(max_position_pct * nav / price)
            rw = shares * price / nav
            reason = reason or "capped at max position size"
        cash -= shares * price
        rows.append(ScaledPosition(p["symbol"], round(w, 5), float(price), shares, round(rw, 5),
                                   shares > 0, reason))
    paper_invested = sum(r.paper_weight for r in rows)
    real_invested = sum(r.real_weight for r in rows)
    return {
        "nav": round(nav, 2), "account": IN_SCOPE_ACCOUNT,
        "positions": [asdict(r) for r in rows],
        "feasible": sum(r.feasible for r in rows), "total": len(rows),
        "infeasible": [r.symbol for r in rows if not r.feasible],
        "paper_invested": round(paper_invested, 4), "real_invested": round(real_invested, 4),
        # Share of the paper book's invested weight that survives at real size.
        "weight_kept": round(real_invested / paper_invested, 4) if paper_invested else None,
    }
