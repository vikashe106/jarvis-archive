"""Point-in-time views of the price store and the SEC facts, for a replay date T.

Prices: raw bars cut at T, then split and dividend adjustment recomputed from
the cut frame, so no split or dividend after T touches any price on or before
T. A plain `BarRepository.read` back-adjusts across the FULL history, which
puts every later split into a past price -- look-ahead that is easy to miss
because the series still looks smooth.

Facts: `CompanyFacts.available(T)`, the repository's own filed-date gate.

Nothing here calls a network service. `PitLayer.fred` refuses outright: the
live call returns today's value, so a replay must pass the rate it used.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from jarvis.datalayer import Priced
from jarvis.research.fundamentals import CompanyFacts, FundamentalsRepository, TickerMap
from jarvis.research.share_basis import SplitEvent, split_events_from_frame
from jarvis.storage.bars import BarRepository, apply_close_factor, split_adjust, total_return_adjust

__all__ = ["PitBars", "PitLayer"]


class PitBars:
    """A `BarRepository` whose every read is cut at T and adjusted as of T."""

    def __init__(self, base: BarRepository, cutoff: dt.date) -> None:
        self.base, self.cutoff = base, cutoff

    def symbols(self):
        return self.base.symbols()

    def path_for(self, symbol):
        return self.base.path_for(symbol)

    def read(self, symbol, start=None, end=None, adjustment="split", adjust_ohlc=False):
        f = self.base.read(symbol, adjustment="none")
        if f is None or f.empty:
            return f
        d = pd.to_datetime(f["date"]).dt.date
        f = f[d <= self.cutoff].reset_index(drop=True).copy()
        if f.empty:
            return f
        if adjustment == "none":
            f["adj_close"] = f["close"]
        elif adjustment == "split":
            f["adj_close"] = split_adjust(f)
        elif adjustment == "total_return":
            f["adj_close"] = total_return_adjust(f)
        else:
            raise ValueError(f"unknown adjustment {adjustment!r}")
        if adjust_ohlc:
            f = apply_close_factor(f)
        return f


class PitLayer:
    """The slice of `DataLayer` that `deep_score` and `discount_rate` use, as of T."""

    def __init__(self, data: Path, cutoff: dt.date, *, max_stale_days: int = 5) -> None:
        self.today = cutoff
        self.data = Path(data)
        self.bars = PitBars(BarRepository(self.data / "historical"), cutoff)
        self.repo = FundamentalsRepository(self.data / "fundamentals")
        self.tickers = TickerMap.load(self.data / "reference/sec_tickers.json")
        self.max_stale_days = max_stale_days
        self._closes: dict[str, Priced] = {}

    def closes(self, symbol, *, days=800, broker=False) -> Priced:
        sym = symbol.upper()
        if sym not in self._closes:
            f = self.bars.read(sym, adjustment="total_return")
            if f is None or f.empty:
                self._closes[sym] = Priced(None, "UNKNOWN: no bars by T")
            else:
                s = pd.Series(f["adj_close"].astype(float).values, index=pd.to_datetime(f["date"]))
                last = s.index[-1].date()
                ok = (self.today - last).days <= self.max_stale_days
                self._closes[sym] = (Priced(s, f"bar store close {last} (cut at {self.today})") if ok
                                     else Priced(None, f"UNKNOWN: bars end {last}"))
        return self._closes[sym]

    def closes_many(self, symbols, *, days=400) -> dict[str, Priced]:
        return {s.upper(): self.closes(s) for s in symbols}

    def split_events(self, symbol) -> tuple[SplitEvent, ...]:
        """Only factors on or before T: a later split was not knowable."""
        return split_events_from_frame(self.bars.read(symbol.upper(), adjustment="none"))

    def cik(self, symbol) -> str | None:
        return self.tickers.cik(symbol.upper())

    def company(self, symbol, *, refresh=False):
        cik = self.cik(symbol)
        if not cik:
            return None
        c = self.repo.read(cik)
        if c is None:
            return None
        return CompanyFacts(c.cik, c.available(self.today), c.name)

    def fred(self, series, *, lookback_days=20):
        raise RuntimeError("a replay must pass the rate it used; the live FRED call returns today's value")
