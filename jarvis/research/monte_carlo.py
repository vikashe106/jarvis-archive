"""Monte Carlo robustness testing.

A backtest produces one equity curve: the single path history happened to take.
Judging a strategy on it is like judging a coin from one flip sequence. These
simulations ask what *else* could plausibly have happened given the same edge,
and the answer is usually humbling -- the realistic worst case is far worse than
the realised one.

Four perturbations, each targeting a different way the single path flatters:

**Trade reshuffling** breaks the specific ordering of wins and losses. The same
trades in a different order produce very different drawdowns, and the backtest
happened to get one draw.

**Block bootstrap** resamples the return series in blocks, preserving
autocorrelation while varying the path.

**Cost perturbation** re-runs with worse fills than assumed. Spread is an
assumption in this stack, not data, so a strategy that dies at double the
assumed spread was never viable.

**Missed fills** drop a fraction of trades at random. A backtest fills
everything; reality does not, and a strategy whose edge lives in a few trades
loses it when some of those are missed.

The output that matters is not the mean. It is the 5th percentile drawdown and
the risk of ruin, because those describe the version of the future an operator
actually has to survive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class SimulationResult:
    """Distribution of outcomes across simulated paths."""

    n_paths: int
    label: str = ""

    final_equity: np.ndarray = field(default_factory=lambda: np.array([]))
    total_returns: np.ndarray = field(default_factory=lambda: np.array([]))
    max_drawdowns: np.ndarray = field(default_factory=lambda: np.array([]))
    longest_losing_streaks: np.ndarray = field(default_factory=lambda: np.array([]))

    ruin_threshold: float = 0.5

    def percentile(self, array: np.ndarray, q: float) -> float | None:
        return None if array.size == 0 else float(np.percentile(array, q))

    @property
    def risk_of_ruin(self) -> float | None:
        """Fraction of paths losing more than `ruin_threshold` of capital.

        Not a tail curiosity: a strategy with a 10% chance of halving the
        account is not one you can run, whatever its median outcome.
        """
        if self.max_drawdowns.size == 0:
            return None
        return float(np.mean(self.max_drawdowns <= -self.ruin_threshold))

    @property
    def probability_of_loss(self) -> float | None:
        if self.total_returns.size == 0:
            return None
        return float(np.mean(self.total_returns < 0))

    def render(self) -> str:
        def pct(array: np.ndarray, q: float) -> str:
            value = self.percentile(array, q)
            return "n/a" if value is None else f"{value:>8.1%}"

        return "\n".join(
            [
                f"{self.label} ({self.n_paths:,} paths)",
                "                      p5       p25      median      p75       p95",
                f"  total return  {pct(self.total_returns, 5)} "
                f"{pct(self.total_returns, 25)} {pct(self.total_returns, 50)} "
                f"{pct(self.total_returns, 75)} {pct(self.total_returns, 95)}",
                f"  max drawdown  {pct(self.max_drawdowns, 5)} "
                f"{pct(self.max_drawdowns, 25)} {pct(self.max_drawdowns, 50)} "
                f"{pct(self.max_drawdowns, 75)} {pct(self.max_drawdowns, 95)}",
                f"  probability of loss   "
                f"{'n/a' if self.probability_of_loss is None else f'{self.probability_of_loss:.1%}'}",
                f"  risk of ruin (>{self.ruin_threshold:.0%} loss)  "
                f"{'n/a' if self.risk_of_ruin is None else f'{self.risk_of_ruin:.1%}'}",
                f"  worst losing streak   "
                f"{int(np.max(self.longest_losing_streaks)) if self.longest_losing_streaks.size else 'n/a'}"
                " trades",
            ]
        )


def calibrate_position_weight(
    trade_returns: list[float] | np.ndarray,
    realised_total_return: float,
    *,
    max_weight: float = 1.0,
) -> float:
    """Find the weight that reproduces the backtest's own result.

    Trades in a real portfolio overlap: five positions held at once, each for
    weeks. Compounding a decade of 453 such trades *sequentially* treats them as
    453 consecutive bets and produces returns in the billions of percent -- the
    mirror of the earlier bug that produced impossible losses.

    Rather than guess a weight, solve for the one that makes the trades, in
    their original order, reproduce the return actually observed. Reshuffling
    then varies only the ordering, which is the single question this simulation
    exists to answer: given these trades, how else could the path have gone?
    """
    rets = np.clip(np.asarray(trade_returns, dtype="float64"), -1.0, None)
    if rets.size == 0:
        return 0.0
    target = float(realised_total_return)

    def growth(weight: float) -> float:
        return float(np.prod(1.0 + weight * rets) - 1.0)

    # Monotone in weight for a profitable set, so bisection is safe and exact
    # enough; a closed form does not exist for arbitrary return sequences.
    low, high = 0.0, max_weight
    if growth(high) < target:
        return high  # cannot reach the target even fully invested
    for _ in range(100):
        mid = (low + high) / 2.0
        if growth(mid) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _curve_stats(equity: np.ndarray) -> tuple[float, float]:
    """(total return, max drawdown) for one path."""
    if equity.size < 2 or equity[0] <= 0:
        return 0.0, 0.0
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1.0
    return float(equity[-1] / equity[0] - 1.0), float(drawdown.min())


def _longest_losing_streak(pnls: np.ndarray) -> int:
    longest = current = 0
    for value in pnls:
        if value < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def reshuffle_trades(
    trade_returns: list[float],
    initial_capital: float,
    *,
    position_weight: float = 0.2,
    n_paths: int = 2000,
    seed: int = 42,
    ruin_threshold: float = 0.5,
) -> SimulationResult:
    """Resample the trade sequence, compounding percentage returns.

    Takes *returns*, not dollar P&Ls. Reshuffling absolute dollars from a
    compounding strategy is arithmetically wrong and produced impossible
    answers: a run that grew $10k to $228k has late trades twenty times the size
    of early ones, so replaying them against a fixed $10k base drove simulated
    equity negative and reported drawdowns beyond -100%. A long-only position
    cannot lose more than it cost.

    Each trade is applied as a return on `position_weight` of current equity, so
    the path compounds the way the real one did and is bounded below by zero.

    The backtest's drawdown still depends on the order its losses arrived in,
    which is the thing being tested: three losses in a row hurt far more than
    the same three spread out, and which one history delivered is luck.
    """
    if not trade_returns:
        return SimulationResult(n_paths=0, label="Trade reshuffling")

    # A trade cannot lose more than the position; clamp defensively so one bad
    # input cannot produce a negative equity path.
    rets = np.clip(np.asarray(trade_returns, dtype="float64"), -1.0, None)
    weight = max(0.0, min(1.0, position_weight))
    rng = np.random.default_rng(seed)

    total_returns = np.empty(n_paths)
    drawdowns = np.empty(n_paths)
    streaks = np.empty(n_paths)
    finals = np.empty(n_paths)

    for i in range(n_paths):
        shuffled = rng.permutation(rets)
        equity = initial_capital * np.cumprod(1.0 + weight * shuffled)
        equity = np.concatenate([[initial_capital], equity])
        total_returns[i], drawdowns[i] = _curve_stats(equity)
        streaks[i] = _longest_losing_streak(shuffled)
        finals[i] = equity[-1]

    return SimulationResult(
        n_paths=n_paths,
        label="Trade reshuffling",
        final_equity=finals,
        total_returns=total_returns,
        max_drawdowns=drawdowns,
        longest_losing_streaks=streaks,
        ruin_threshold=ruin_threshold,
    )


def bootstrap_equity_paths(
    returns: pd.Series,
    initial_capital: float,
    *,
    block_size: int = 20,
    n_paths: int = 2000,
    seed: int = 42,
    ruin_threshold: float = 0.5,
) -> SimulationResult:
    """Resample daily returns in blocks to generate alternative paths.

    Blocks preserve the autocorrelation and volatility clustering that make real
    drawdowns deep. An iid resample would break exactly the structure that
    produces the losses worth worrying about.
    """
    values = returns.to_numpy(dtype="float64")
    n = values.size
    if n < block_size * 2:
        return SimulationResult(n_paths=0, label="Block bootstrap")

    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_size)

    total_returns = np.empty(n_paths)
    drawdowns = np.empty(n_paths)
    finals = np.empty(n_paths)

    for i in range(n_paths):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([values[s : s + block_size] for s in starts])[:n]
        equity = initial_capital * np.cumprod(1.0 + sample)
        equity = np.concatenate([[initial_capital], equity])
        total_returns[i], drawdowns[i] = _curve_stats(equity)
        finals[i] = equity[-1]

    return SimulationResult(
        n_paths=n_paths,
        label="Block bootstrap",
        final_equity=finals,
        total_returns=total_returns,
        max_drawdowns=drawdowns,
        longest_losing_streaks=np.array([]),
        ruin_threshold=ruin_threshold,
    )


def perturb_costs(
    trade_returns: list[float],
    initial_capital: float,
    *,
    extra_cost_bps: float,
    position_weight: float = 0.2,
    n_paths: int = 2000,
    seed: int = 42,
    ruin_threshold: float = 0.5,
) -> SimulationResult:
    """Re-run with worse fills than the backtest assumed.

    Charged in basis points of the position rather than dollars per trade, so
    the penalty scales with the trade as it actually would. Spread in this stack
    is an assumption, not measured data, and a strategy that only works at the
    assumed spread has not been shown to work.
    """
    if not trade_returns:
        return SimulationResult(n_paths=0, label="Cost perturbation")

    rets = np.clip(
        np.asarray(trade_returns, dtype="float64") - extra_cost_bps / 10_000.0,
        -1.0,
        None,
    )
    weight = max(0.0, min(1.0, position_weight))
    rng = np.random.default_rng(seed)

    total_returns = np.empty(n_paths)
    drawdowns = np.empty(n_paths)
    streaks = np.empty(n_paths)
    finals = np.empty(n_paths)

    for i in range(n_paths):
        shuffled = rng.permutation(rets)
        equity = initial_capital * np.cumprod(1.0 + weight * shuffled)
        equity = np.concatenate([[initial_capital], equity])
        total_returns[i], drawdowns[i] = _curve_stats(equity)
        streaks[i] = _longest_losing_streak(shuffled)
        finals[i] = equity[-1]

    return SimulationResult(
        n_paths=n_paths,
        label=f"Cost perturbation (+{extra_cost_bps:.0f}bps/trade)",
        final_equity=finals,
        total_returns=total_returns,
        max_drawdowns=drawdowns,
        longest_losing_streaks=streaks,
        ruin_threshold=ruin_threshold,
    )


def simulate_missed_fills(
    trade_returns: list[float],
    initial_capital: float,
    *,
    miss_rate: float = 0.1,
    position_weight: float = 0.2,
    n_paths: int = 2000,
    seed: int = 42,
    ruin_threshold: float = 0.5,
) -> SimulationResult:
    """Drop a fraction of trades at random.

    A backtest fills every signal. Reality does not: a limit goes unfilled, a
    gap opens past the entry, the scheduler was mid-restart. If the edge lives
    in a handful of trades, missing some of them removes it -- and that
    concentration is invisible in the headline return.
    """
    if not trade_returns:
        return SimulationResult(n_paths=0, label="Missed fills")

    rets = np.clip(np.asarray(trade_returns, dtype="float64"), -1.0, None)
    weight = max(0.0, min(1.0, position_weight))
    rng = np.random.default_rng(seed)

    total_returns = np.empty(n_paths)
    drawdowns = np.empty(n_paths)
    streaks = np.empty(n_paths)
    finals = np.empty(n_paths)

    for i in range(n_paths):
        kept = rets[rng.random(rets.size) >= miss_rate]
        if kept.size == 0:
            total_returns[i] = drawdowns[i] = 0.0
            streaks[i] = 0
            finals[i] = initial_capital
            continue
        shuffled = rng.permutation(kept)
        equity = initial_capital * np.cumprod(1.0 + weight * shuffled)
        equity = np.concatenate([[initial_capital], equity])
        total_returns[i], drawdowns[i] = _curve_stats(equity)
        streaks[i] = _longest_losing_streak(shuffled)
        finals[i] = equity[-1]

    return SimulationResult(
        n_paths=n_paths,
        label=f"Missed fills ({miss_rate:.0%} dropped)",
        final_equity=finals,
        total_returns=total_returns,
        max_drawdowns=drawdowns,
        longest_losing_streaks=streaks,
        ruin_threshold=ruin_threshold,
    )


@dataclass
class MonteCarloSuite:
    """Every perturbation, reported together."""

    results: list[SimulationResult] = field(default_factory=list)

    # Simulations whose drawdowns faithfully represent a portfolio holding
    # several positions at once.
    #
    # Trade-sequence methods do not. Calibrating the position weight so the
    # trades reproduce the realised return forces that weight very low when
    # trades ran concurrently -- 0.022 for a real momentum run -- and each
    # reshuffled trade then barely moves equity, understating drawdown by an
    # order of magnitude (-3.6% against the equity curve's true -53%).
    #
    # The block bootstrap resamples the actual daily returns, so it inherits the
    # real position sizing and concurrency. Its drawdowns are the ones to judge
    # on. The trade methods remain informative about ordering and losing
    # streaks, which is what they were added for.
    PATH_FAITHFUL_LABELS = ("Block bootstrap",)

    def _path_faithful(self) -> list[SimulationResult]:
        return [
            r
            for r in self.results
            if r.max_drawdowns.size
            and any(label in r.label for label in self.PATH_FAITHFUL_LABELS)
        ]

    @property
    def worst_p5_drawdown(self) -> float | None:
        candidates = self._path_faithful() or [
            r for r in self.results if r.max_drawdowns.size
        ]
        values = [r.percentile(r.max_drawdowns, 5) for r in candidates]
        return min(values) if values else None

    @property
    def worst_risk_of_ruin(self) -> float | None:
        candidates = self._path_faithful() or [
            r for r in self.results if r.risk_of_ruin is not None
        ]
        values = [r.risk_of_ruin for r in candidates if r.risk_of_ruin is not None]
        return max(values) if values else None

    def survives(self, *, max_ruin: float = 0.05, max_p5_drawdown: float = 0.35) -> bool:
        """Whether the strategy holds up across every perturbation.

        Judged on the worst case, not the average. A strategy is only as robust
        as its weakest simulation, because the operator experiences one path and
        has no way to choose which.
        """
        ruin = self.worst_risk_of_ruin
        drawdown = self.worst_p5_drawdown
        if ruin is None or drawdown is None:
            return False
        return ruin <= max_ruin and drawdown >= -max_p5_drawdown

    def render(self) -> str:
        parts = [r.render() for r in self.results if r.n_paths]
        summary = [
            "",
            f"worst p5 drawdown across simulations   "
            f"{'n/a' if self.worst_p5_drawdown is None else f'{self.worst_p5_drawdown:.1%}'}",
            f"worst risk of ruin across simulations  "
            f"{'n/a' if self.worst_risk_of_ruin is None else f'{self.worst_risk_of_ruin:.1%}'}",
            f"VERDICT  {'SURVIVES' if self.survives() else 'FAILS'}",
        ]
        return "\n\n".join(parts) + "\n" + "\n".join(summary)


def run_suite(
    trade_returns: list[float],
    returns: pd.Series,
    initial_capital: float,
    *,
    extra_cost_bps: float = 25.0,
    miss_rate: float = 0.1,
    position_weight: float | None = None,
    realised_total_return: float | None = None,
    n_paths: int = 2000,
    seed: int = 42,
) -> MonteCarloSuite:
    """Run every perturbation against one backtest.

    `trade_returns` are fractional returns per trade, not dollar P&Ls.

    When `realised_total_return` is supplied the position weight is calibrated
    so the trades, unshuffled, reproduce that result. Without it the simulation
    has no anchor and either over- or under-compounds depending on how many
    trades ran concurrently -- both failure modes have been observed here.
    """
    if position_weight is None:
        if realised_total_return is not None:
            position_weight = calibrate_position_weight(
                trade_returns, realised_total_return
            )
        else:
            position_weight = 0.2
    return MonteCarloSuite(
        results=[
            reshuffle_trades(
                trade_returns,
                initial_capital,
                position_weight=position_weight,
                n_paths=n_paths,
                seed=seed,
            ),
            bootstrap_equity_paths(
                returns, initial_capital, n_paths=n_paths, seed=seed
            ),
            perturb_costs(
                trade_returns,
                initial_capital,
                extra_cost_bps=extra_cost_bps,
                position_weight=position_weight,
                n_paths=n_paths,
                seed=seed,
            ),
            simulate_missed_fills(
                trade_returns,
                initial_capital,
                miss_rate=miss_rate,
                position_weight=position_weight,
                n_paths=n_paths,
                seed=seed,
            ),
        ]
    )
