"""Valuing and judging the positions already held.

The scan answers "what should I buy". This is the other half, and it is a
different question: a position already held is not a candidate, it is a decision
to keep or close, and what matters is whether you would open it again today.

This module exists because that logic was written inside a CLI print function,
where it promptly grew a bug that no test could have caught.

**Prices fall back to the bar store, and that fallback is the whole point.**
Scan rows only cover names with fundamentals, so every ETF is missing from them
-- including VOO, which for this operator IS the core sleeve. Reading prices
only from the rows reported core exposure as 0.0% and cash as 70% for a book
whose largest position is an index fund. That is precisely the number the sleeve
review exists to compute, it was wrong in the most confident-looking way, and it
was found by reading the output rather than by anything failing.

**Positions are valued at our own last close, not at a broker mark.**
`Position` carries quantity and average cost and no market value; a market value
needs a live quote the adapter does not fetch. Using our close also keeps one
price in the output -- a stop quoted against our close beside a position valued
at a broker mark would disagree slightly, with nothing to say which was which.

**Nothing here decides anything.** It reports a verdict from `thesis_break` and
a stop level from `plan_exit`. It writes no exit plan: `ExitPlanStore` is where
intentions are recorded, and producing one from an inspection would turn looking
into committing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from jarvis.apex.datafeed import price_metrics
from jarvis.apex.exits import ExitLevels, ExitPolicy, plan_exit, thesis_break

__all__ = [
    "HoldingReview",
    "price_for",
    "read_positions",
    "review_positions",
]


def read_positions() -> tuple[list[tuple[str, float]], float, str]:
    """Live positions as (symbol, quantity) pairs, account value, and a note.

    One implementation, because there were three. The scheduled scan, the
    holdings command and the reconcile job each grew their own copy of the same
    six lines, and two of those were written an hour apart by me. Copies of a
    broker read drift, and one of these copies is the path that decides whether
    the operator gets an exit alert.

    **A failure returns empty AND a note, never a quiet empty.** Those are
    indistinguishable to a caller checking for thesis breaks, and "the broker
    was unreachable" must not read the same as "nothing is breaking down". The
    note is meant to reach the operator, not a log nobody opens.

    Read-only by construction: `allow_writes=False` makes a write tool raise
    before it reaches the network. The imports are local so that importing this
    module for its arithmetic does not drag in the broker stack.
    """
    try:
        from jarvis.providers.broker.adapter import RobinhoodBroker
        from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
        from jarvis.providers.broker.oauth import RobinhoodOAuthClient

        oauth = RobinhoodOAuthClient()
        with RobinhoodMcpClient(oauth, allow_writes=False) as client:
            accounts = client.get_accounts() or {}
            # The payload is sometimes wrapped in "data" and sometimes not.
            candidates = (accounts.get("data") or accounts).get("accounts", [])
            agentic = [a for a in candidates if a.get("agentic_allowed")]
            if not agentic:
                return [], 0.0, "no agentic account reachable"
            portfolio = RobinhoodBroker(
                client, agentic[0]["account_number"]
            ).get_portfolio()
    except AssertionError:
        # NOT swallowed. `tests/conftest.py` blocks sockets suite-wide with a
        # bare AssertionError so that a test cannot quietly make a live broker
        # call. Catching it here converts that guard into the string "broker
        # unreachable" and a passing test, which is the exact opposite of what
        # it is for. `notify.py` makes the same exception for the same reason.
        raise
    except Exception as exc:
        # Deliberately broad otherwise. Every caller can proceed without
        # positions and none can proceed with a traceback: the scan is the
        # valuable half of its job and must survive an expired token, a network
        # failure, or a payload shape the adapter did not expect.
        return [], 0.0, f"broker unreachable ({type(exc).__name__})"

    total = float(portfolio.total_value) if portfolio.total_value else 0.0
    return [(p.symbol, float(p.quantity)) for p in portfolio.positions], total, ""


def price_for(symbol: str, rows: dict[str, dict] | None = None) -> float | None:
    """Last close for any held symbol, whether or not the scan covers it.

    The scan row is preferred because it is already loaded; the bar store is the
    fallback that makes ETFs visible. Returns None only when neither has it.
    """
    row = (rows or {}).get(symbol) or {}
    price = row.get("price")
    if price is not None:
        return float(price)
    metrics = price_metrics(symbol)
    return float(metrics["price"]) if metrics else None


def volatility_for(symbol: str, rows: dict[str, dict] | None = None) -> float | None:
    """Annualised volatility for a held symbol, with the same fallback."""
    row = (rows or {}).get(symbol) or {}
    volatility = row.get("volatility")
    if volatility is not None:
        return float(volatility)
    metrics = price_metrics(symbol)
    return float(metrics["volatility"]) if metrics else None


@dataclass(frozen=True)
class HoldingReview:
    """One held position, valued and judged."""

    symbol: str
    quantity: float
    price: float | None
    conviction: float | None
    broken: bool
    reason: str
    levels: ExitLevels | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def value(self) -> float | None:
        return None if self.price is None else self.quantity * self.price

    def render(self) -> str:
        amount = f"${self.value:9,.2f}" if self.value is not None else "  no price"
        shown = "unscored" if self.conviction is None else f"{self.conviction:.2f}"
        verdict = "CLOSE" if self.broken else "hold "
        lines = [
            f"  {self.symbol:<6} {self.quantity:9,.4f} sh  {amount}  "
            f"conviction {shown:>8}  {verdict}",
            f"         {self.reason}",
        ]
        if self.levels is not None and self.price is not None:
            lines.append(
                f"         at ${self.price:,.2f} a {self.levels.sigmas:.1f}-sigma "
                f"stop sits at ${self.levels.stop:,.2f} "
                f"({self.levels.stop_pct:.1%} below)"
            )
        lines.extend(f"         note  {n}" for n in self.notes)
        return "\n".join(lines)


def review_positions(
    positions: list[tuple[str, float]],
    convictions: dict[str, float | None],
    rows: dict[str, dict] | None = None,
    *,
    policy: ExitPolicy | None = None,
) -> list[HoldingReview]:
    """Judge each held position. `positions` is (symbol, quantity) pairs.

    A symbol absent from `convictions` is treated as unscored rather than as
    zero, which `thesis_break` then declines to call a break -- an ETF has no
    filings and a data gap must not be able to close a book.
    """
    policy = policy or ExitPolicy()
    reviews: list[HoldingReview] = []

    for symbol, quantity in positions:
        conviction = convictions.get(symbol)
        broken, reason = thesis_break(conviction, policy=policy)
        price = price_for(symbol, rows)
        volatility = volatility_for(symbol, rows)

        levels = None
        notes: list[str] = []
        if price is not None and volatility:
            levels = plan_exit(symbol, entry=price, volatility=volatility)
        elif price is None:
            notes.append(
                "no price in the scan rows or the bar store, so this position "
                "is excluded from the sleeve totals below"
            )

        reviews.append(
            HoldingReview(
                symbol=symbol,
                quantity=float(quantity),
                price=price,
                conviction=conviction,
                broken=broken,
                reason=reason,
                levels=levels,
                notes=notes,
            )
        )
    return reviews
