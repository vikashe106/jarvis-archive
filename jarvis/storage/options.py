"""Storage for option contracts and their price history.

Options are backtestable here because the broker serves **expired** contracts
with full daily OHLC. Verified 2026-09-02: AAPL calls expiring 2018-06-15,
2020-06-19 and 2024-06-21 each returned 114 to 118 daily bars. Most retail data
sources have no expired-contract history at all, which is the usual reason
options research is impossible on a small budget.

Three things about this data shape the design.

**Contracts expire, so the universe is a moving target.** A backtest on 2020
must use the contracts that existed in 2020, not today's chain. Instruments are
therefore cached with their expiry and queried by date, and a contract is only
visible on dates between its listing and its expiration.

**The bars are traded prices, not quotes.** There is no bid or ask in the
history, so the spread -- measured at roughly 1.9% round trip on a live contract
-- has to be modelled rather than read. A backtest that fills at the recorded
close is claiming a fill at the midpoint of a spread that wide, which is
fiction. `SPREAD_UNAVAILABLE_NOTE` exists so nothing downstream can forget this.

**An option is a decaying instrument.** Every day held costs theta whether or not
the underlying moves. Storage keeps `days_to_expiry` on every row so no
calculation has to reconstruct it and get it wrong.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

__all__ = [
    "BAR_COLUMNS",
    "CONTRACT_COLUMNS",
    "SPREAD_UNAVAILABLE_NOTE",
    "OptionContract",
    "OptionRepository",
    "parse_contract",
    "parse_historicals",
]

SPREAD_UNAVAILABLE_NOTE = (
    "Historical option bars are traded prices with no bid or ask. Any fill "
    "assumption must add a modelled spread; a measured round trip on a liquid "
    "contract was ~1.9%, roughly forty times the $0.04 per-contract commission."
)

CONTRACT_COLUMNS = [
    "instrument_id",
    "occ_symbol",
    "underlying",
    "expiration_date",
    "strike_price",
    "option_type",
    "state",
]

BAR_COLUMNS = [
    "instrument_id",
    "underlying",
    "date",
    "open",
    "high",
    "low",
    "close",
    "expiration_date",
    "strike_price",
    "option_type",
    "days_to_expiry",
]


@dataclass(frozen=True, slots=True)
class OptionContract:
    """One option contract, as listed."""

    instrument_id: str
    underlying: str
    expiration_date: dt.date
    strike_price: float
    option_type: str
    occ_symbol: str = ""
    state: str = "expired"

    @property
    def is_call(self) -> bool:
        return self.option_type.lower() == "call"

    def days_to_expiry(self, as_of: dt.date) -> int:
        return (self.expiration_date - as_of).days

    def moneyness(self, underlying_price: float) -> float | None:
        """Strike relative to spot. Negative is in-the-money for a call.

        Expressed as a fraction rather than a ratio so calls and puts are
        directly comparable and zero always means at-the-money.
        """
        if underlying_price <= 0:
            return None
        return (self.strike_price - underlying_price) / underlying_price

    def is_tradeable_on(self, as_of: dt.date) -> bool:
        """A contract cannot be traded after it expires.

        The listing date is not served by the API, so the earlier bound comes
        from whether any bar exists. This only enforces the bound that can be
        enforced from the contract alone.
        """
        return as_of <= self.expiration_date


def parse_contract(row: dict[str, Any], underlying: str) -> OptionContract | None:
    """One instrument record into a contract, or None if unusable."""
    try:
        return OptionContract(
            instrument_id=str(row["id"]),
            underlying=underlying.upper(),
            expiration_date=dt.date.fromisoformat(str(row["expiration_date"])),
            strike_price=float(row["strike_price"]),
            option_type=str(row.get("type", "")),
            occ_symbol=str(row.get("occ_symbol", "")),
            state=str(row.get("state", "")),
        )
    except (KeyError, TypeError, ValueError):
        return None


def parse_historicals(
    payload: dict[str, Any], contracts: dict[str, OptionContract]
) -> pd.DataFrame:
    """Historical bars into rows, one per contract per day.

    The response nests bars one level below the instrument record, which is easy
    to miss -- reading the outer list gives one entry per contract and looks
    like a single bar.
    """
    body = payload.get("data", payload)
    records = (
        body
        if isinstance(body, list)
        else (body.get("results") or body.get("historicals") or [])
    )

    rows: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        instrument_id = str(record.get("instrument_id", ""))
        contract = contracts.get(instrument_id)
        if contract is None:
            continue
        for bar in record.get("bars", []) or []:
            begins = str(bar.get("begins_at", ""))[:10]
            try:
                date = dt.date.fromisoformat(begins)
                close = float(bar["close_price"])
            except (KeyError, TypeError, ValueError):
                continue
            # A bar dated after expiry is not a tradeable observation.
            if date > contract.expiration_date:
                continue
            rows.append(
                {
                    "instrument_id": instrument_id,
                    "underlying": contract.underlying,
                    "date": date,
                    "open": float(bar.get("open_price", close)),
                    "high": float(bar.get("high_price", close)),
                    "low": float(bar.get("low_price", close)),
                    "close": close,
                    "expiration_date": contract.expiration_date,
                    "strike_price": contract.strike_price,
                    "option_type": contract.option_type,
                    "days_to_expiry": (contract.expiration_date - date).days,
                }
            )
    if not rows:
        return pd.DataFrame(columns=BAR_COLUMNS)
    return pd.DataFrame(rows)[BAR_COLUMNS].sort_values(
        ["date", "expiration_date", "strike_price"]
    ).reset_index(drop=True)


class OptionRepository:
    """Local cache of option contracts and their daily bars, per underlying."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        (self.root / "contracts").mkdir(parents=True, exist_ok=True)
        (self.root / "bars").mkdir(parents=True, exist_ok=True)

    def contracts_path(self, underlying: str) -> Path:
        return self.root / "contracts" / f"{underlying.upper()}.json"

    def bars_path(self, underlying: str) -> Path:
        return self.root / "bars" / f"{underlying.upper()}.parquet"

    # -- contracts ---------------------------------------------------------

    def write_contracts(
        self, underlying: str, contracts: list[OptionContract]
    ) -> int:
        """Merge contracts in, keyed by instrument id. Never drops known ones.

        A later fetch returning fewer contracts must not shrink the cache: the
        API pages and filters, and losing history because one call came back
        short would be silent and unrecoverable.
        """
        existing = {c.instrument_id: c for c in self.read_contracts(underlying)}
        for contract in contracts:
            existing[contract.instrument_id] = contract
        payload = [
            {
                "instrument_id": c.instrument_id,
                "occ_symbol": c.occ_symbol,
                "underlying": c.underlying,
                "expiration_date": c.expiration_date.isoformat(),
                "strike_price": c.strike_price,
                "option_type": c.option_type,
                "state": c.state,
            }
            for c in existing.values()
        ]
        self.contracts_path(underlying).write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return len(existing)

    def read_contracts(self, underlying: str) -> list[OptionContract]:
        path = self.contracts_path(underlying)
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        out: list[OptionContract] = []
        for row in payload:
            try:
                out.append(
                    OptionContract(
                        instrument_id=row["instrument_id"],
                        underlying=row["underlying"],
                        expiration_date=dt.date.fromisoformat(row["expiration_date"]),
                        strike_price=float(row["strike_price"]),
                        option_type=row["option_type"],
                        occ_symbol=row.get("occ_symbol", ""),
                        state=row.get("state", ""),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return out

    def contracts_on(
        self, underlying: str, as_of: dt.date, *, max_days_to_expiry: int | None = None
    ) -> list[OptionContract]:
        """Contracts that had not yet expired on a date.

        This is the point-in-time universe. Using today's chain for a 2020
        backtest would select on survival: contracts that expired worthless are
        exactly the ones missing from a live chain.
        """
        out = [
            c
            for c in self.read_contracts(underlying)
            if c.is_tradeable_on(as_of)
        ]
        if max_days_to_expiry is not None:
            out = [c for c in out if c.days_to_expiry(as_of) <= max_days_to_expiry]
        return out

    # -- bars --------------------------------------------------------------

    def write_bars(self, underlying: str, frame: pd.DataFrame) -> int:
        """Merge bars in, deduplicated on contract and date."""
        if frame.empty:
            return 0
        path = self.bars_path(underlying)
        combined = frame
        if path.exists():
            combined = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
        existing_rows = len(combined) - len(frame)
        combined = combined.drop_duplicates(
            subset=["instrument_id", "date"], keep="last"
        ).sort_values(["date", "expiration_date", "strike_price"])
        combined.to_parquet(path, index=False)
        return len(combined) - existing_rows

    def read_bars(
        self,
        underlying: str,
        start: dt.date | None = None,
        end: dt.date | None = None,
    ) -> pd.DataFrame:
        path = self.bars_path(underlying)
        if not path.exists():
            return pd.DataFrame(columns=BAR_COLUMNS)
        frame = pd.read_parquet(path)
        if start is not None:
            frame = frame[frame["date"] >= start]
        if end is not None:
            frame = frame[frame["date"] <= end]
        return frame.reset_index(drop=True)

    def cached_underlyings(self) -> list[str]:
        return sorted(p.stem for p in (self.root / "bars").glob("*.parquet"))

    def coverage(self, underlying: str) -> dict[str, Any]:
        """What is actually cached, for deciding whether to fetch more."""
        bars = self.read_bars(underlying)
        contracts = self.read_contracts(underlying)
        if bars.empty:
            return {
                "underlying": underlying.upper(),
                "contracts": len(contracts),
                "bars": 0,
            }
        return {
            "underlying": underlying.upper(),
            "contracts": len(contracts),
            "contracts_with_bars": int(bars["instrument_id"].nunique()),
            "bars": len(bars),
            "first_date": bars["date"].min(),
            "last_date": bars["date"].max(),
            "expiries": int(bars["expiration_date"].nunique()),
        }
