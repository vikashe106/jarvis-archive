"""Measure what our own executions actually cost.

Section 37. Every rejection in the ledger so far charged an assumed 5 basis
points one way. This replaces the assumption with a measurement taken from our
own fills, using Tiingo intraday bars to recover the price prevailing when each
order was sent.

The arrival price is the close of the minute BEFORE the order was placed. Using
the minute containing the order would include our own fill in the benchmark we
are measuring ourselves against, which flatters the result by construction.

Intraday history reaches back roughly six months, so orders older than that
cannot have an arrival price recovered and are skipped rather than compared
against a daily close -- a daily close is not the price we traded at, and
pretending otherwise would produce a slippage number dominated by intraday
drift.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.config import get_settings
from jarvis.execution.shortfall import (
    ShortfallModel,
    ShortfallObservation,
)
from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
from jarvis.providers.broker.oauth import RobinhoodOAuthClient
from jarvis.providers.clients import TiingoClient


def parse_time(value: str | None) -> dt.datetime | None:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC)


def fetch_orders() -> list[dict]:
    oauth = RobinhoodOAuthClient()
    with RobinhoodMcpClient(oauth, allow_writes=False) as client:
        accounts = client.get_accounts() or {}
        rows = (accounts.get("data") or accounts).get("accounts", [])
        agentic = [r for r in rows if r.get("agentic_allowed")]
        if not agentic:
            return []
        number = agentic[0]["account_number"]
        payload = client.call_tool("get_equity_orders", {"account_number": number})
        body = payload.get("data", payload)
        return body.get("orders") or body.get("results") or []


async def arrival_prices(
    settings, wanted: list[tuple[str, dt.datetime]]
) -> dict[tuple[str, str], list[dict]]:
    """Minute bars for each (symbol, date) we need an arrival price for."""
    out: dict[tuple[str, str], list[dict]] = {}
    async with TiingoClient(settings) as client:
        for symbol, when in wanted:
            day = when.date().isoformat()
            key = (symbol, day)
            if key in out:
                continue
            try:
                payload, _ = await client._get(
                    f"/iex/{symbol}/prices",
                    params={
                        "startDate": day,
                        "endDate": day,
                        "resampleFreq": "1min",
                        "columns": "open,high,low,close",
                    },
                )
            except Exception:
                payload = []
            out[key] = payload if isinstance(payload, list) else []
    return out


def price_before(bars: list[dict], when: dt.datetime) -> float | None:
    """Close of the last minute bar strictly BEFORE the order was placed.

    Strictly before on purpose: the bar containing the order also contains our
    own fill, and benchmarking against it would measure our slippage against a
    price we ourselves set.
    """
    best: float | None = None
    for bar in bars:
        stamp = parse_time(bar.get("date"))
        if stamp is None or stamp >= when:
            continue
        close = bar.get("close")
        if close is not None:
            best = float(close)
    return best


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-bps", type=float, default=5.0)
    args = parser.parse_args()

    orders = fetch_orders()
    filled = [o for o in orders if o.get("executions") and o.get("average_price")]
    print(f"{len(orders)} orders, {len(filled)} filled with executions")

    wanted: list[tuple[str, dt.datetime]] = []
    for order in filled:
        placed = parse_time(order.get("created_at"))
        if placed is not None:
            wanted.append((order["symbol"], placed))

    settings = get_settings()
    print("fetching intraday bars for arrival prices...", flush=True)
    bars = await arrival_prices(settings, wanted)

    model = ShortfallModel(prior_bps=args.prior_bps)
    skipped = 0
    for order in filled:
        placed = parse_time(order.get("created_at"))
        if placed is None:
            skipped += 1
            continue
        key = (order["symbol"], placed.date().isoformat())
        arrival = price_before(bars.get(key, []), placed)
        if arrival is None or arrival <= 0:
            skipped += 1
            continue

        executions = order["executions"]
        first_fill = parse_time(executions[0].get("timestamp"))
        quantity = float(order.get("cumulative_quantity") or order.get("quantity") or 0)
        fill_price = float(order["average_price"])

        model.add(
            ShortfallObservation(
                symbol=order["symbol"],
                side=order["side"],
                quantity=quantity,
                arrival_price=arrival,
                fill_price=fill_price,
                order_type=str(order.get("type", "market")),
                placed_at=placed,
                first_fill_at=first_fill,
                fees=float(order.get("fees") or 0.0),
                notional=quantity * fill_price,
            )
        )

    print(f"usable observations: {len(model.observations)}  (skipped {skipped})")
    if not model.observations:
        print("\nNo arrival prices recoverable. Intraday history reaches back about")
        print("six months; older orders cannot be measured and are not guessed at.")
        return 1

    print()
    print(model.diagnostics())
    print()
    print("PER-FILL DETAIL")
    print(f"  {'symbol':<7}{'side':<6}{'type':<9}{'qty':>10}{'arrival':>10}"
          f"{'fill':>10}{'bps':>9}{'ms':>7}")
    for o in model.observations:
        print(
            f"  {o.symbol:<7}{o.side:<6}{o.order_type:<9}{o.quantity:>10.4f}"
            f"{o.arrival_price:>10.2f}{o.fill_price:>10.2f}"
            f"{(o.execution_bps or 0):>9.1f}"
            f"{(o.latency_ms or 0):>7.0f}"
        )

    print()
    print("=" * 72)
    print("COST ESTIMATE FOR RESEARCH")
    print("=" * 72)
    for order_type in (None, "market", "limit"):
        label = order_type or "all orders"
        estimate = model.estimate(order_type)
        print(f"\n{label}:")
        print(estimate.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
