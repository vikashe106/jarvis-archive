"""Baseline strategies.

These exist to be beaten. Two of them are nulls -- holding the benchmark and
holding cash -- and they are the honest alternatives to running any system at
all. A strategy that does not beat both is not a strategy; it is an expensive
way to track an index or an expensive way to hold cash.

The momentum baselines are deliberately plain. Cross-sectional momentum is the
best-documented effect in the literature, so if a simple version does not
survive costs in this universe, an elaborate version built on the same signal
almost certainly will not either.
"""

from __future__ import annotations

from dataclasses import dataclass

from jarvis.research.backtest import BacktestContext


@dataclass
class BuyAndHoldBenchmark:
    """Hold the benchmark. The null hypothesis for every other strategy."""

    symbol: str = "SPY"
    name: str = "Buy and hold benchmark"

    def target_weights(self, ctx: BacktestContext) -> dict[str, float]:
        return {self.symbol: 1.0}


@dataclass
class AlwaysCash:
    """Hold cash. The other null, and the correct answer surprisingly often."""

    name: str = "Hold cash"

    def target_weights(self, ctx: BacktestContext) -> dict[str, float]:
        return {}


@dataclass
class CrossSectionalMomentum:
    """Equal-weight the strongest trailing performers.

    Skipping the most recent days is standard: the very short horizon is
    dominated by reversal, and including it reliably degrades a momentum signal.
    """

    lookback_days: int = 120
    skip_days: int = 5
    top_n: int = 5
    name: str = "Cross-sectional momentum"

    def target_weights(self, ctx: BacktestContext) -> dict[str, float]:
        scores: list[tuple[str, float]] = []
        for symbol in ctx.candidates:
            history = ctx.history(symbol, self.lookback_days + self.skip_days + 1)
            if len(history) < self.lookback_days + self.skip_days + 1:
                continue
            closes = (
                history["adj_close"] if "adj_close" in history else history["close"]
            )
            # Return from lookback+skip days ago to skip days ago.
            start = float(closes.iloc[0])
            end = float(closes.iloc[-(self.skip_days + 1)])
            if start <= 0:
                continue
            scores.append((symbol, end / start - 1.0))

        winners = [s for s, score in sorted(scores, key=lambda kv: -kv[1]) if score > 0]
        chosen = winners[: self.top_n]
        if not chosen:
            # No positive momentum anywhere is information, not an error.
            # Holding cash is the correct response.
            return {}
        weight = 1.0 / len(chosen)
        return dict.fromkeys(chosen, weight)


@dataclass
class TrendFollowingBenchmark:
    """Hold the benchmark only while it is above its own moving average.

    The cheapest possible regime conditioning, and the baseline the eventual
    regime engine has to beat. If a cross-asset classifier cannot outperform
    one moving average, it is complexity for its own sake.
    """

    symbol: str = "SPY"
    window: int = 200
    name: str = "Trend-following benchmark"

    def target_weights(self, ctx: BacktestContext) -> dict[str, float]:
        history = ctx.history(self.symbol, self.window)
        if len(history) < self.window:
            return {}
        closes = history["adj_close"] if "adj_close" in history else history["close"]
        moving_average = float(closes.mean())
        latest = float(closes.iloc[-1])
        return {self.symbol: 1.0} if latest > moving_average else {}


@dataclass
class EqualWeightSectors:
    """Equal-weight a fixed sector-ETF basket.

    A diversification baseline: it answers whether a strategy's returns come
    from selection or merely from being spread across sectors.
    """

    symbols: tuple[str, ...] = (
        "XLE", "XLF", "XLK", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB",
    )
    name: str = "Equal-weight sectors"

    def target_weights(self, ctx: BacktestContext) -> dict[str, float]:
        available = [s for s in self.symbols if ctx.last_close(s) is not None]
        if not available:
            return {}
        weight = 1.0 / len(available)
        return dict.fromkeys(available, weight)
