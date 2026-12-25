"""Download expired and live option contracts with their daily history.

The broker serves expired contracts, which is what makes options backtestable at
all. Fetching them is the enabling step for every options strategy.

Cost of a full pull, measured: roughly 80 to 100 contracts per expiry, and
historicals accept **10 instrument ids per call**. One weekly-expiry underlying
over eight years is therefore in the low thousands of calls, so this caches
aggressively and is safe to re-run -- it skips any contract whose bars are
already stored.

Monthly expiries only by default. Weeklies multiply the contract count roughly
fivefold for strategies that mostly do not need them, and the third Friday
series has the deepest history and the tightest spreads.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
from jarvis.providers.broker.oauth import RobinhoodOAuthClient
from jarvis.storage.options import (
    OptionContract,
    OptionRepository,
    parse_contract,
    parse_historicals,
)

OPTIONS_ROOT = Path("data/options")
IDS_PER_CALL = 10


def third_friday(year: int, month: int) -> dt.date:
    """The standard monthly expiry."""
    first = dt.date(year, month, 1)
    # weekday(): Monday is 0, Friday is 4.
    offset = (4 - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 14)


def monthly_expiries(start: dt.date, end: dt.date) -> list[dt.date]:
    out: list[dt.date] = []
    year, month = start.year, start.month
    while dt.date(year, month, 1) <= end:
        expiry = third_friday(year, month)
        if start <= expiry <= end:
            out.append(expiry)
        month += 1
        if month > 12:
            year, month = year + 1, 1
    return out


def fetch_contracts(
    client: RobinhoodMcpClient, underlying: str, expiry: dt.date
) -> list[OptionContract]:
    found: list[OptionContract] = []
    for state in ("expired", "active"):
        for option_type in ("call", "put"):
            try:
                payload = client.call_tool(
                    "get_option_instruments",
                    {
                        "chain_symbol": underlying,
                        "type": option_type,
                        "state": state,
                        "expiration_dates": expiry.isoformat(),
                    },
                )
            except Exception as exc:  # one bad expiry must not stop the run
                print(f"    {expiry} {state} {option_type}: {type(exc).__name__}")
                continue
            rows = (payload.get("data", payload)).get("instruments") or []
            for row in rows:
                contract = parse_contract(row, underlying)
                if contract is not None:
                    found.append(contract)
    return found


def fetch_history(
    client: RobinhoodMcpClient,
    repository: OptionRepository,
    underlying: str,
    contracts: list[OptionContract],
    lookback_days: int,
    pause: float,
) -> int:
    """Bars for contracts, ten at a time. Returns rows written."""
    by_id = {c.instrument_id: c for c in contracts}
    already = set()
    cached = repository.read_bars(underlying)
    if not cached.empty:
        already = set(cached["instrument_id"].unique())

    pending = [c for c in contracts if c.instrument_id not in already]
    if not pending:
        return 0

    written = 0
    for i in range(0, len(pending), IDS_PER_CALL):
        batch = pending[i : i + IDS_PER_CALL]
        start = min(c.expiration_date for c in batch) - dt.timedelta(days=lookback_days)
        end = max(c.expiration_date for c in batch) + dt.timedelta(days=1)
        try:
            payload = client.call_tool(
                "get_option_historicals",
                {
                    "instrument_ids": [c.instrument_id for c in batch],
                    "start_time": f"{start.isoformat()}T00:00:00Z",
                    "end_time": f"{end.isoformat()}T00:00:00Z",
                    "interval": "day",
                },
            )
        except Exception as exc:
            print(f"    history batch failed: {type(exc).__name__}: {str(exc)[:80]}")
            continue
        frame = parse_historicals(payload, by_id)
        if not frame.empty:
            written += repository.write_bars(underlying, frame)
        time.sleep(pause)
    return written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--underlyings", default="SPY,QQQ,AAPL,NVDA,AMZN")
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2026-08-31")
    parser.add_argument("--lookback-days", type=int, default=120)
    parser.add_argument("--pause", type=float, default=0.1)
    parser.add_argument(
        "--max-strikes",
        type=int,
        default=24,
        help="strikes kept per expiry per type, nearest the median strike",
    )
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.underlyings.split(",") if s.strip()]
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    expiries = monthly_expiries(start, end)
    print(f"{len(symbols)} underlyings x {len(expiries)} monthly expiries")

    repository = OptionRepository(OPTIONS_ROOT)
    oauth = RobinhoodOAuthClient()

    with RobinhoodMcpClient(oauth, allow_writes=False) as client:
        for symbol in symbols:
            print(f"\n{symbol}")
            total_rows = 0
            for expiry in expiries:
                contracts = fetch_contracts(client, symbol, expiry)
                if not contracts:
                    continue

                # Keep strikes nearest the middle of the listed range: deep
                # wings barely trade, so their bars are sparse and their spreads
                # are unusable, and fetching them costs the same as fetching
                # something liquid.
                for option_type in ("call", "put"):
                    subset = sorted(
                        (c for c in contracts if c.option_type == option_type),
                        key=lambda c: c.strike_price,
                    )
                    if len(subset) > args.max_strikes:
                        middle = len(subset) // 2
                        half = args.max_strikes // 2
                        subset = subset[max(0, middle - half) : middle + half]
                    repository.write_contracts(symbol, subset)
                    total_rows += fetch_history(
                        client, repository, symbol, subset,
                        args.lookback_days, args.pause,
                    )
                print(f"  {expiry}  {len(contracts):>3} listed  {total_rows:>6} rows so far")

            print(f"  coverage: {repository.coverage(symbol)}")

    print("\nDONE")
    for symbol in repository.cached_underlyings():
        print(f"  {repository.coverage(symbol)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
