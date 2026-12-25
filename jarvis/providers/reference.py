"""Security reference data: sector, industry, and daily valuation metrics.

**Sector is not populated by Tiingo on the current plan.** The metadata endpoint
returns the `sector`, `industry` and `sicCode` fields, but their values are the
literal string "Field not available for free/evaluation" -- measured across
4,807 cached symbols, 3,621 came back UNKNOWN, 1,178 as that placeholder and 8
real. `config/risk_policy.yaml` has carried `max_sector_pct: 0.35` since the
first commit with nothing behind it, and this module does not yet fix that. The
free route is SEC EDGAR's `submissions` endpoint, which serves `sic` and
`sicDescription` per filer.

The storage here is built anyway, because whichever source eventually supplies
sector will need somewhere to put it, and because `sector()` returning UNKNOWN
honestly is more useful than a limit that silently believes everything is in one
bucket.

**Daily valuation metrics are entitled and real.** `marketCap` is served per day
with actual values -- AAPL at 4,572,173,922,800 on 2026-08-20 -- and that is the
size control the fundamental research lacked, which was the single largest
unexplained term in its rejection: the universe loses to a cap-weighted
benchmark and nothing could adjust for it.

`marketCap` is genuinely per-day, so it carries no reference-data caveat: the
value on a date is the value that was true on that date.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

__all__ = [
    "SECTOR_UNKNOWN",
    "ReferenceRepository",
    "SecurityReference",
    "parse_meta_row",
]

SECTOR_UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class SecurityReference:
    """What a ticker is, for exposure limits and screening."""

    ticker: str
    name: str = ""
    sector: str = SECTOR_UNKNOWN
    industry: str = ""
    sic_code: str = ""
    sic_sector: str = ""
    is_adr: bool = False
    is_active: bool = True
    permaticker: str = ""

    @property
    def has_sector(self) -> bool:
        return bool(self.sector) and self.sector != SECTOR_UNKNOWN


def parse_meta_row(row: dict[str, Any]) -> SecurityReference | None:
    """One row of Tiingo's fundamentals metadata.

    A row without a ticker is unusable. A row without a sector is kept: knowing
    a security exists and not knowing its sector is different from not knowing
    the security, and the exposure check needs to be able to tell those apart.
    """
    ticker = str(row.get("ticker") or "").strip().upper()
    if not ticker:
        return None
    sector = str(row.get("sector") or "").strip() or SECTOR_UNKNOWN
    return SecurityReference(
        ticker=ticker,
        name=str(row.get("name") or "").strip(),
        sector=sector,
        industry=str(row.get("industry") or "").strip(),
        sic_code=str(row.get("sicCode") or "").strip(),
        sic_sector=str(row.get("sicSector") or "").strip(),
        is_adr=bool(row.get("isADR", False)),
        is_active=bool(row.get("isActive", True)),
        permaticker=str(row.get("permaTicker") or "").strip(),
    )


class ReferenceRepository:
    """Local cache of security reference data and daily valuation metrics."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "security_meta.json"
        self.metrics_root = self.root / "daily_metrics"
        self.metrics_root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, SecurityReference] | None = None

    # -- reference ---------------------------------------------------------

    def write_meta(self, rows: list[dict[str, Any]]) -> int:
        parsed = [r for r in (parse_meta_row(row) for row in rows) if r is not None]
        payload = [
            {
                "ticker": r.ticker,
                "name": r.name,
                "sector": r.sector,
                "industry": r.industry,
                "sicCode": r.sic_code,
                "sicSector": r.sic_sector,
                "isADR": r.is_adr,
                "isActive": r.is_active,
                "permaTicker": r.permaticker,
            }
            for r in parsed
        ]
        self.meta_path.write_text(json.dumps(payload), encoding="utf-8")
        self._cache = None
        return len(payload)

    def _load(self) -> dict[str, SecurityReference]:
        if self._cache is not None:
            return self._cache
        if not self.meta_path.exists():
            self._cache = {}
            return self._cache
        try:
            payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            self._cache = {}
            return self._cache
        out: dict[str, SecurityReference] = {}
        for row in payload:
            parsed = parse_meta_row(row)
            if parsed is not None:
                out[parsed.ticker] = parsed
        self._cache = out
        return out

    def reference(self, ticker: str) -> SecurityReference | None:
        return self._load().get(ticker.strip().upper())

    def sector(self, ticker: str) -> str:
        """Sector, or UNKNOWN.

        Never guesses. An unknown sector must stay distinguishable from a known
        one, because an exposure limit that silently pools everything unknown
        into one bucket would either block everything or nothing.
        """
        found = self.reference(ticker)
        return found.sector if found else SECTOR_UNKNOWN

    def sectors_for(self, tickers: list[str]) -> dict[str, str]:
        return {t: self.sector(t) for t in tickers}

    def coverage(self, tickers: list[str]) -> float:
        """Share of a universe with a known sector.

        Worth checking before relying on a sector limit: enforcing a 35% cap
        when half the book is UNKNOWN is enforcing nothing.
        """
        if not tickers:
            return 0.0
        known = sum(1 for t in tickers if self.sector(t) != SECTOR_UNKNOWN)
        return known / len(tickers)

    def __len__(self) -> int:
        return len(self._load())

    # -- daily metrics -----------------------------------------------------

    def metrics_path(self, ticker: str) -> Path:
        return self.metrics_root / f"{ticker.strip().upper()}.parquet"

    def write_metrics(self, ticker: str, frame: pd.DataFrame) -> int:
        if frame.empty:
            return 0
        path = self.metrics_path(ticker)
        combined = frame
        if path.exists():
            combined = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date"], keep="last").sort_values(
            "date"
        )
        combined.to_parquet(path, index=False)
        return len(combined)

    def read_metrics(
        self, ticker: str, start: dt.date | None = None, end: dt.date | None = None
    ) -> pd.DataFrame:
        path = self.metrics_path(ticker)
        if not path.exists():
            return pd.DataFrame(columns=["date", "marketCap"])
        frame = pd.read_parquet(path)
        if start is not None:
            frame = frame[frame["date"] >= start]
        if end is not None:
            frame = frame[frame["date"] <= end]
        return frame.reset_index(drop=True)

    def market_cap_on(self, ticker: str, as_of: dt.date) -> float | None:
        """Market cap as of a date, using the most recent value at or before it.

        Never a later value: that would be look-ahead, and market cap moves with
        price so a forward value leaks the answer directly.
        """
        frame = self.read_metrics(ticker, end=as_of)
        if frame.empty or "marketCap" not in frame:
            return None
        usable = frame.dropna(subset=["marketCap"])
        if usable.empty:
            return None
        value = float(usable["marketCap"].iloc[-1])
        return value if value > 0 else None

    def cached_metrics(self) -> list[str]:
        return sorted(p.stem for p in self.metrics_root.glob("*.parquet"))
