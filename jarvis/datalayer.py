"""One data layer: every price, filing and macro series, with its source.

Before this, each command carried its own copy of "read the bar store, fall back
to the broker when stale, refresh the SEC file when old" -- `jarvis xray`,
`jarvis value` and `jarvis note` had three, and the Mac evaluator read yfinance
instead. Copies drift: the bar refresh that missed the real holdings for 52
sessions was one copy's blind spot that the others did not share.

What it serves, and from where:

  closes(sym)       total-return adjusted daily closes. Bar store when its last
                    bar is within `max_lag` business days; otherwise Robinhood
                    daily bars, read-only, the whole series (never a splice of
                    two sources).
  ohlcv(sym)        the same, with open/high/low/volume, for callers that need
                    bars (the Mac price chain). Bar store only.
  company(sym)      SEC companyfacts, refreshed from EDGAR when the cached copy
                    is over `filings_max_age_days` old.
  fred(series)      the latest FRED observation, through FreeStack's budget.
  stack             the FreeStack itself (news, movers, earnings, profiles).

Every value comes back with a source string, and an unavailable value comes back
as None with the reason, never as a default.

Nothing here writes anything but caches (the SEC file, FreeStack's JSON), and
the broker client is constructed with `allow_writes=False`.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["DataLayer", "Priced", "available", "broker_daily_closes", "default"]

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Priced:
    """A price series (or None) and where it came from."""

    series: Any  # pandas Series indexed by date, or None
    source: str

    @property
    def known(self) -> bool:
        return self.series is not None and len(self.series) > 0

    @property
    def last(self) -> float | None:
        return float(self.series.iloc[-1]) if self.known else None

    @property
    def last_date(self) -> dt.date | None:
        return self.series.index[-1].date() if self.known else None


def broker_daily_closes(symbols: list[str], days: int = 400) -> dict:
    """Adjusted daily closes from Robinhood, read-only.

    Bars the broker marks `interpolated` (or that traded no volume) are dropped:
    they are filler for dates before a listing, and treating them as prices would
    give a six-day-old stock six months of invented calm.
    """
    import pandas as pd

    from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
    from jarvis.providers.broker.oauth import RobinhoodOAuthClient

    start = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as client:
        payload = client.call_tool(
            "get_equity_historicals",
            {"symbols": symbols, "start_time": start, "interval": "day", "adjustment_type": "all"},
        ) or {}
    out: dict[str, pd.Series] = {}
    for item in (payload.get("data") or payload).get("results", []):
        bars = [b for b in item.get("bars", [])
                if not b.get("interpolated") and (b.get("volume") or 0) > 0]
        if bars:
            out[str(item["symbol"]).upper()] = pd.Series(
                [float(b["close_price"]) for b in bars],
                index=pd.to_datetime([b["begins_at"][:10] for b in bars]),
            )
    return out


class DataLayer:
    def __init__(self, data: Path | None = None, settings: Any = None, *,
                 broker: Any = broker_daily_closes, max_lag: int = 3,
                 filings_max_age_days: int = 7, today: dt.date | None = None) -> None:
        from jarvis.research.fundamentals import FundamentalsRepository, TickerMap
        from jarvis.storage.bars import BarRepository

        self.data = Path(data) if data else REPO / "data"
        self._settings = settings
        self.broker = broker
        self.max_lag = max_lag
        self.filings_max_age_days = filings_max_age_days
        self.today = today or dt.date.today()
        self.bars = BarRepository(self.data / "historical")
        self.repo = FundamentalsRepository(self.data / "fundamentals")
        ticker_file = self.data / "reference/sec_tickers.json"
        self.tickers = TickerMap.load(ticker_file) if ticker_file.exists() else TickerMap({})
        self._stack = None
        self._closes: dict[tuple[str, bool], Priced] = {}

    # -- configuration ------------------------------------------------------

    @property
    def settings(self) -> Any:
        if self._settings is None:
            from jarvis.config import get_settings

            self._settings = get_settings()
        return self._settings

    @property
    def stack(self) -> Any:
        if self._stack is None:
            from jarvis.providers.free_stack import from_settings

            self._stack = from_settings(self.settings, self.data / "cache/free_stack")
        return self._stack

    # -- prices -------------------------------------------------------------

    def _fresh(self, last: dt.date) -> bool:
        import numpy as np

        return int(np.busday_count(last, self.today)) <= self.max_lag if self.today > last else True

    def closes(self, symbol: str, *, days: int = 800, broker: bool = True) -> Priced:
        """Total-return adjusted closes, from the freshest source that has them."""
        import pandas as pd

        sym = symbol.upper()
        key = (sym, broker)
        if key in self._closes:
            return self._closes[key]
        result = Priced(None, "UNKNOWN: no current prices in the bar store")
        frame = self.bars.read(sym, adjustment="total_return")
        if frame is not None and not frame.empty:
            s = pd.Series(frame["adj_close"].astype(float).values, index=pd.to_datetime(frame["date"]))
            if self._fresh(s.index[-1].date()):
                result = Priced(s, f"bar store close {s.index[-1].date()}")
            else:
                result = Priced(None, f"UNKNOWN: bar store ends {s.index[-1].date()}")
        if not result.known and broker and self.broker is not None:
            try:
                got = self.broker([sym], days).get(sym)
            except Exception as exc:  # a broker outage is a reason, not a crash
                got, why = None, type(exc).__name__
            else:
                why = "no bars returned"
            if got is not None and len(got):
                result = Priced(got, f"Robinhood daily bars to {got.index[-1].date()}")
            else:
                result = Priced(None, f"{result.source}; broker fallback: {why}")
        self._closes[key] = result
        return result

    def closes_many(self, symbols: list[str], *, days: int = 400) -> dict[str, Priced]:
        """Closes for several symbols with ONE broker call for every stale one."""
        out = {s.upper(): self.closes(s, broker=False) for s in symbols}
        stale = [s for s, p in out.items() if not p.known]
        if stale and self.broker is not None:
            try:
                fetched = self.broker(stale, days)
            except Exception as exc:
                fetched = {}
                for s in stale:
                    out[s] = Priced(None, f"{out[s].source}; broker fallback: {type(exc).__name__}")
            for s, series in fetched.items():
                if series is not None and len(series):
                    out[s] = Priced(series, f"Robinhood daily bars to {series.index[-1].date()}")
                    self._closes[(s, True)] = out[s]
        return out

    def ohlcv(self, symbol: str):
        """Daily OHLCV, total-return adjusted on every column, bar store only.

        None when the store has no current series: an OHLCV caller (a chart, a
        stop level) must not get a broker close-only series dressed as bars.
        """
        frame = self.bars.read(symbol.upper(), adjustment="total_return", adjust_ohlc=True)
        if frame is None or frame.empty or not self._fresh(frame["date"].iloc[-1]):
            return None
        return frame

    def split_events(self, symbol: str) -> tuple:
        """Split factors from the bar store, for putting share counts on the price basis."""
        from jarvis.research.share_basis import events_for

        return events_for(self.bars, symbol.upper())

    # -- filings ------------------------------------------------------------

    def cik(self, symbol: str) -> str | None:
        return self.tickers.cik(symbol.upper())

    def company(self, symbol: str, *, refresh: bool = True):
        """SEC companyfacts, refreshed when the cached copy is old. None if unknown."""
        cik = self.cik(symbol)
        if not cik:
            return None
        path = self.repo.path_for(cik)
        age_days = ((dt.datetime.now().timestamp() - path.stat().st_mtime) / 86400
                    if path.exists() else None)
        if refresh and (age_days is None or age_days > self.filings_max_age_days):
            self.refresh_filings(cik)
        return self.repo.read(cik)

    def refresh_filings(self, cik: str) -> str:
        from jarvis.providers.clients import SecEdgarClient

        async def fetch() -> dict:
            async with SecEdgarClient(self.settings) as client:
                return await client.get_company_facts(cik)

        try:
            self.repo.write(cik, asyncio.run(fetch()))
            return "refreshed from SEC EDGAR"
        except Exception as exc:  # the cached copy is still a valid, older answer
            return f"SEC refresh failed ({type(exc).__name__}); using the cached filings"

    # -- macro --------------------------------------------------------------

    def fred(self, series: str, *, lookback_days: int = 20) -> tuple[float | None, str]:
        from jarvis.providers.free_stack import ProviderUnavailable

        try:
            obs = self.stack.fred(series, self.today - dt.timedelta(days=lookback_days))
        except ProviderUnavailable as exc:
            return None, f"UNKNOWN ({exc})"
        if not obs:
            return None, f"UNKNOWN: FRED {series} returned nothing"
        return obs[-1][1], f"FRED {series} {obs[-1][0]}"


_DEFAULT: DataLayer | None = None
_LOCK = threading.Lock()


def default() -> DataLayer:
    """The process-wide layer over this repository's data folder."""
    global _DEFAULT
    with _LOCK:
        if _DEFAULT is None:
            _DEFAULT = DataLayer()
        return _DEFAULT


def available(data: Path | None = None) -> bool:
    """Whether this machine has the JARVIS data (bar store and SEC cache).

    False on a Mac with only the code: callers then keep their own sources.
    """
    root = Path(data) if data else REPO / "data"
    return (root / "historical/daily").is_dir() and (root / "fundamentals").is_dir() and any(
        (root / "historical/daily").glob("SPY.parquet"))
