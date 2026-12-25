"""Would this paper book be buildable at the operator's REAL account size?

At small account sizes many positions round to zero whole
shares -- and whole shares are required, because a fractional position cannot
carry a broker-side stop. A $1M paper result for a book that cannot be built
at $2k says nothing about what the operator could actually do.

`scale()` maps each paper position to the same weight of the real NAV in
whole shares (rounding DOWN, never borrowing: cash is spent only once) and
reports what is lost. Pure function; the NAV is read from the real-money
recorder by `real_nav()`.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from jarvis.core.clock import regular_session_window, utc_now
from jarvis.paths import data_root
from jarvis.research.freshness import last_complete_session
from jarvis.risk.policy import RiskPolicy

#: The only real account the strategy may ever trade (CLAUDE.md: broker reality).
IN_SCOPE_ACCOUNT = "Robinhood ****0002"


@dataclass(frozen=True)
class ScaledPosition:
    symbol: str
    paper_weight: float
    price: float | None
    shares: int
    real_weight: float
    feasible: bool
    reason: str


def nav_observation(path: Path | None = None) -> tuple[float, str] | None:
    """Use only the latest record. Never revive a superseded positive value."""
    path = path or data_root() / "real" / "history.jsonl"
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 262144))
            row = json.loads(stream.read().rstrip().splitlines()[-1])
        value = row["accounts"][IN_SCOPE_ACCOUNT]
        stamp = dt.datetime.fromisoformat(row["ts"])
        now = utc_now()
        session = regular_session_window(last_complete_session(now))
        if not session or not stamp.tzinfo or stamp > now:
            return None
        # Allow the normal polling gap at the last completed close.
        if stamp < session.end - dt.timedelta(minutes=15):
            return None
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
            return None
        return float(value), stamp.isoformat()
    except (OSError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return None


def real_nav(path: Path | None = None) -> float | None:
    observation = nav_observation(path)
    return observation[0] if observation else None


def scale(positions: list[dict], paper_nav: float, nav: float,
          max_position_pct: float | None = None) -> dict:
    """positions: [{symbol, value, price}] from a paper snapshot."""
    rows: list[ScaledPosition] = []
    limits = RiskPolicy.load().per_trade
    cap = float(limits.max_position_pct)
    max_position_pct = cap if max_position_pct is None else min(cap, max_position_pct)
    cash = nav
    for p in sorted(positions, key=lambda p: -(p.get("value") or 0)):
        price, value = p.get("price"), p.get("value") or 0.0
        w = value / paper_nav if paper_nav > 0 and value > 0 else 0.0
        if not price or price <= 0 or not math.isfinite(price) or nav <= 0 or w <= 0:
            reason = ("zero account value" if nav == 0 else "missing price or position value")
            rows.append(ScaledPosition(p["symbol"], round(w, 5), None, 0, 0.0, False, reason))
            continue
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
        if shares and shares * price < float(limits.min_position_notional_usd):
            shares, rw, reason = 0, 0.0, "below minimum position value"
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
        "weight_kept": (round(real_invested / paper_invested, 4)
                        if paper_invested and all(r.price is not None for r in rows) else None),
    }
