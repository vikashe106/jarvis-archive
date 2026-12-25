"""Point-in-time liquidity screening.

The universe module answers "what was listed on date D". This module answers the
harder question: "what could actually have been traded on date D, at the size
JARVIS trades, without the spread eating the edge".

The whole value is in the words *point-in-time*. Every quantity here is computed
from bars strictly before the as-of date. A screen that peeks at later data --
ranking on full-sample average volume, say, or dropping names that were later
delisted -- produces a candidate list nobody could have built at the time, and
the resulting backtest is a description of the past rather than a test of a
strategy. `_window` is where that discipline is enforced.

Screening on liquidity is also the correct substitute for exchange tiering. The
listing venue recorded against a security is its venue today, so filtering by it
smuggles survivorship bias back in (see D-015). Dollar volume as it stood on the
day does not.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.storage.bars import BarRepository
from jarvis.storage.universe import UniverseRepository


@dataclass(frozen=True)
class ScreenCriteria:
    """Thresholds a security must clear to be a candidate.

    Defaults are deliberately strict for a small long-only account. At ~$1,500 of
    capital the binding constraint is not position size against market depth, it
    is that a wide spread destroys the edge before the thesis has a chance.
    """

    min_dollar_volume: Decimal = Decimal("5000000")
    min_price: Decimal = Decimal("3")
    max_price: Decimal | None = None
    lookback_days: int = 20
    # Require most of the lookback window to have real bars. A name that traded
    # three days out of twenty is not liquid, however large those three days.
    min_observations: int = 15
    # Exclude names whose recent range implies a spread we cannot survive.
    max_daily_volatility: Decimal | None = Decimal("0.15")


@dataclass
class ScreenResult:
    as_of: dt.date
    passed: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    considered: int = 0
    no_data: int = 0

    @property
    def pass_rate(self) -> float:
        return len(self.passed) / self.considered if self.considered else 0.0

    def rejection_summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for reason in self.rejected.values():
            key = reason.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    def top(self, n: int = 20, by: str = "dollar_volume") -> list[tuple[str, float]]:
        ranked = sorted(
            ((s, m.get(by, 0.0)) for s, m in self.metrics.items() if s in self.passed),
            key=lambda kv: -kv[1],
        )
        return ranked[:n]


class LiquidityScreen:
    """Applies point-in-time liquidity criteria to a listed universe."""

    def __init__(
        self,
        bars: BarRepository,
        universe: UniverseRepository | None = None,
        panel: dict[str, pd.DataFrame] | None = None,
    ) -> None:
        self.bars = bars
        self.universe = universe
        # An in-memory panel short-circuits disk reads. A backtest screens the
        # whole universe at every rebalance, so re-reading Parquet each time is
        # a thousand file opens per decision and dominates the runtime.
        self.panel = panel
        self._array_cache: dict[str, dict[str, np.ndarray] | None] = {}

    def _frame(self, symbol: str) -> pd.DataFrame:
        if self.panel is not None:
            return self.panel.get(symbol, pd.DataFrame())
        return self.bars.read(symbol, adjustment="none")

    def _arrays(self, symbol: str) -> dict[str, np.ndarray] | None:
        """Column arrays for one symbol, computed once and reused.

        A backtest screens the whole universe at every rebalance. Doing that
        with a pandas boolean mask per symbol is a few hundred thousand mask
        allocations over a decade, and it dominates the runtime by a wide
        margin. Sorted date arrays let the point-in-time cut be a binary search
        instead.
        """
        cached = self._array_cache.get(symbol)
        if cached is not None:
            return cached

        frame = self._frame(symbol)
        if frame.empty:
            self._array_cache[symbol] = None
            return None

        close = frame["close"].to_numpy(dtype="float64")
        high = frame["high"].to_numpy(dtype="float64")
        low = frame["low"].to_numpy(dtype="float64")
        volume = frame["volume"].to_numpy(dtype="float64")
        arrays = {
            "date": np.asarray(frame["date"].tolist(), dtype="object"),
            "close": close,
            "volume": volume,
            # Precompute the derived series the screen actually reads.
            "dollar_volume": (high + low + close) / 3.0 * volume,
            "daily_range": np.divide(
                high - low,
                close,
                out=np.full_like(close, np.nan),
                where=close != 0,
            ),
        }
        self._array_cache[symbol] = arrays
        return arrays

    @staticmethod
    def _window(
        frame: pd.DataFrame, as_of: dt.date, lookback_days: int
    ) -> pd.DataFrame:
        """Bars strictly before `as_of`, most recent `lookback_days` of them.

        Strictly before, not up to and including. On the morning of D a strategy
        has D-1's close and nothing more; including D's own bar would let a
        screen use the very session it is about to trade into.
        """
        if frame.empty:
            return frame
        past = frame[frame["date"] < as_of]
        return past.tail(lookback_days)

    def evaluate(
        self, symbol: str, as_of: dt.date, criteria: ScreenCriteria
    ) -> tuple[bool, str, dict[str, float]]:
        """Assess one symbol. Returns (passed, reason, metrics)."""
        arrays = self._arrays(symbol)
        if arrays is None:
            return False, "no_data: no bars before as_of", {}

        # Strictly before as_of: searchsorted with side="left" excludes an exact
        # match, which is the point-in-time rule this whole module rests on.
        cut = int(np.searchsorted(arrays["date"], as_of, side="left"))
        if cut == 0:
            return False, "no_data: no bars before as_of", {}
        start = max(0, cut - criteria.lookback_days)

        close = arrays["close"][start:cut]
        if close.size < criteria.min_observations:
            return (
                False,
                f"sparse: {close.size} bars in lookback, need "
                f"{criteria.min_observations}",
                {},
            )

        dollar_volume = float(np.median(arrays["dollar_volume"][start:cut]))
        last_close = float(close[-1])
        ranges = arrays["daily_range"][start:cut]
        volatility = (
            0.0 if np.isnan(ranges).all() else float(np.nanmedian(ranges))
        )

        metrics = {
            "dollar_volume": float(dollar_volume),
            "last_close": last_close,
            "daily_range": volatility,
            "observations": float(close.size),
        }

        if last_close < float(criteria.min_price):
            return False, f"price: {last_close:.2f} below minimum", metrics
        if criteria.max_price is not None and last_close > float(criteria.max_price):
            return False, f"price: {last_close:.2f} above maximum", metrics
        if dollar_volume < float(criteria.min_dollar_volume):
            return (
                False,
                f"illiquid: ${dollar_volume:,.0f} median dollar volume",
                metrics,
            )
        if (
            criteria.max_daily_volatility is not None
            and volatility > float(criteria.max_daily_volatility)
        ):
            return False, f"volatile: {volatility:.1%} median daily range", metrics

        return True, "", metrics

    def run(
        self,
        as_of: dt.date,
        criteria: ScreenCriteria | None = None,
        symbols: list[str] | None = None,
    ) -> ScreenResult:
        """Screen a candidate list, or everything cached, as of a date.

        When `symbols` is omitted and a universe is attached, the candidates are
        the securities listed that day -- including ones that later died, which
        is the point.
        """
        criteria = criteria or ScreenCriteria()

        if symbols is None:
            cached = set(self.panel) if self.panel is not None else set(self.bars.symbols())
            if self.universe is not None:
                listed = set(self.universe.listed_on(as_of))
                candidates = sorted(cached & listed)
            else:
                candidates = sorted(cached)
        else:
            candidates = [s.strip().upper() for s in symbols]

        result = ScreenResult(as_of=as_of, considered=len(candidates))
        for symbol in candidates:
            passed, reason, metrics = self.evaluate(symbol, as_of, criteria)
            if metrics:
                result.metrics[symbol] = metrics
            if passed:
                result.passed.append(symbol)
            else:
                result.rejected[symbol] = reason
                if reason.startswith("no_data"):
                    result.no_data += 1
        return result

    def audit(self, result: ScreenResult) -> dict[str, object]:
        """Check a screen output for the bias it is meant to prevent.

        A candidate set containing no securities that subsequently died is the
        signature of a survivorship-biased universe, whatever the screen claims
        to have done.
        """
        if self.universe is None:
            return {"checked": False, "reason": "no universe attached"}
        return self.universe.survivorship_audit(result.passed, result.as_of)


def default_repositories(data_dir: Path) -> tuple[BarRepository, UniverseRepository]:
    return (
        BarRepository(data_dir / "historical"),
        UniverseRepository(data_dir / "normalized"),
    )
