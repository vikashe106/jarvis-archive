"""Performance metrics.

Pure functions over an equity curve and a trade list. Kept separate from the
engine so they can be checked against hand-computed answers rather than against
whatever the engine happens to produce.

Two conventions run through this module.

*Everything is net.* A gross number is not decision-relevant, and reporting one
next to a net one invites the reader to quote the flattering figure.

*A metric that cannot be computed returns None, never zero.* A Sharpe of 0.0
reads as "no edge measured"; None reads as "not enough data to say", and those
are different claims. Silently returning zero is how a two-trade backtest ends
up looking like a tested strategy.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Below this many observations, dispersion estimates are noise dressed as
# statistics.
MIN_OBSERVATIONS = 20


def daily_returns(equity: pd.Series) -> pd.Series:
    """Simple returns from an equity curve."""
    if len(equity) < 2:
        return pd.Series(dtype="float64")
    return equity.pct_change().dropna()


def total_return(equity: pd.Series) -> float | None:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return None
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def cagr(equity: pd.Series) -> float | None:
    if len(equity) < 2 or equity.iloc[0] <= 0 or equity.iloc[-1] <= 0:
        return None
    days = (equity.index[-1] - equity.index[0]).days
    if days <= 0:
        return None
    years = days / 365.25
    if years < 0.25:
        # Annualising a few weeks produces impressive nonsense.
        return None
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1.0)


def annualized_volatility(returns: pd.Series) -> float | None:
    if len(returns) < MIN_OBSERVATIONS:
        return None
    return float(returns.std(ddof=1) * math.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series, risk_free_rate: float = 0.0) -> float | None:
    """Annualised Sharpe against a risk-free rate.

    The rate is not optional in spirit: with cash paying something meaningful,
    a strategy must beat it before its excess return means anything.
    """
    if len(returns) < MIN_OBSERVATIONS:
        return None
    excess = returns - (risk_free_rate / TRADING_DAYS)
    sd = excess.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return None
    return float(excess.mean() / sd * math.sqrt(TRADING_DAYS))


def sortino(returns: pd.Series, risk_free_rate: float = 0.0) -> float | None:
    """Like Sharpe, but penalising only downside deviation."""
    if len(returns) < MIN_OBSERVATIONS:
        return None
    excess = returns - (risk_free_rate / TRADING_DAYS)
    downside = excess[excess < 0]
    if len(downside) < 2:
        return None
    dd = downside.std(ddof=1)
    if dd == 0 or np.isnan(dd):
        return None
    return float(excess.mean() / dd * math.sqrt(TRADING_DAYS))


def drawdown_series(equity: pd.Series) -> pd.Series:
    if equity.empty:
        return pd.Series(dtype="float64")
    peak = equity.cummax()
    return equity / peak - 1.0


def max_drawdown(equity: pd.Series) -> float | None:
    dd = drawdown_series(equity)
    return None if dd.empty else float(dd.min())


def drawdown_duration_days(equity: pd.Series) -> int | None:
    """Longest stretch spent below a prior peak.

    Often the number that actually decides whether a strategy is livable: a
    15% drawdown recovered in a month and one that lasts two years are the same
    figure and completely different experiences.
    """
    if equity.empty:
        return None
    peak = equity.cummax()
    underwater = equity < peak
    longest = current = 0
    start: dt.date | None = None
    for date, is_under in underwater.items():
        if is_under:
            if start is None:
                start = date
            current = (date - start).days
            longest = max(longest, current)
        else:
            start = None
    return int(longest)


def calmar(equity: pd.Series) -> float | None:
    growth = cagr(equity)
    dd = max_drawdown(equity)
    if growth is None or dd is None or dd == 0:
        return None
    return float(growth / abs(dd))


def expected_shortfall(returns: pd.Series, level: float = 0.05) -> float | None:
    """Mean loss in the worst `level` tail. What max drawdown does not show."""
    if len(returns) < MIN_OBSERVATIONS:
        return None
    cutoff = returns.quantile(level)
    tail = returns[returns <= cutoff]
    return None if tail.empty else float(tail.mean())


def beta_alpha(
    returns: pd.Series, benchmark: pd.Series, risk_free_rate: float = 0.0
) -> tuple[float | None, float | None]:
    """Beta and annualised alpha against a benchmark.

    Alpha is the number that matters for a system whose realistic alternative is
    simply holding the benchmark. A strategy with a Sharpe of 1.0 that is just
    beta in disguise has produced nothing.
    """
    joined = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
    if len(joined) < MIN_OBSERVATIONS:
        return None, None
    strat = joined.iloc[:, 0] - risk_free_rate / TRADING_DAYS
    bench = joined.iloc[:, 1] - risk_free_rate / TRADING_DAYS
    variance = bench.var(ddof=1)
    if variance == 0 or np.isnan(variance):
        return None, None
    b = float(bench.cov(strat) / variance)
    a = float((strat.mean() - b * bench.mean()) * TRADING_DAYS)
    return b, a


@dataclass
class TradeStats:
    trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float | None = None
    average_win: float | None = None
    average_loss: float | None = None
    expectancy: float | None = None
    profit_factor: float | None = None
    average_holding_days: float | None = None
    largest_win: float | None = None
    largest_loss: float | None = None


def trade_stats(pnls: list[float], holding_days: list[float] | None = None) -> TradeStats:
    """Per-trade statistics from realised P&L.

    `expectancy` is the average P&L per trade, which is the number that decides
    whether trading at all beats not trading. A high win rate with negative
    expectancy is a losing strategy that feels good.
    """
    stats = TradeStats(trades=len(pnls))
    if not pnls:
        return stats

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    stats.wins, stats.losses = len(wins), len(losses)
    stats.win_rate = len(wins) / len(pnls)
    stats.expectancy = float(np.mean(pnls))
    stats.average_win = float(np.mean(wins)) if wins else None
    stats.average_loss = float(np.mean(losses)) if losses else None
    stats.largest_win = max(wins) if wins else None
    stats.largest_loss = min(losses) if losses else None

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    if gross_loss > 0:
        stats.profit_factor = float(gross_profit / gross_loss)
    elif gross_profit > 0:
        stats.profit_factor = float("inf")

    if holding_days:
        stats.average_holding_days = float(np.mean(holding_days))
    return stats


@dataclass
class PerformanceSummary:
    """Everything needed to judge a strategy, net of costs."""

    start: dt.date | None = None
    end: dt.date | None = None
    initial_capital: float = 0.0
    final_equity: float = 0.0

    total_return: float | None = None
    cagr: float | None = None
    volatility: float | None = None
    sharpe: float | None = None
    sortino: float | None = None
    calmar: float | None = None
    max_drawdown: float | None = None
    max_drawdown_days: int | None = None
    expected_shortfall_5pct: float | None = None

    beta: float | None = None
    alpha: float | None = None
    benchmark: str = "SPY"
    benchmark_total_return: float | None = None
    benchmark_cagr: float | None = None
    excess_vs_benchmark: float | None = None

    total_costs: float = 0.0
    cost_drag_pct: float | None = None
    turnover: float | None = None
    average_exposure: float | None = None
    days: int = 0

    trades: TradeStats = field(default_factory=TradeStats)
    warnings: list[str] = field(default_factory=list)

    @property
    def beat_benchmark(self) -> bool | None:
        if self.total_return is None or self.benchmark_total_return is None:
            return None
        return self.total_return > self.benchmark_total_return

    @property
    def beat_cash(self) -> bool | None:
        return None if self.total_return is None else self.total_return > 0

    def render(self) -> str:
        def pct(value: float | None) -> str:
            return "n/a" if value is None else f"{value:>8.2%}"

        def num(value: float | None) -> str:
            return "n/a" if value is None else f"{value:>8.2f}"

        lines = [
            f"Period            {self.start} to {self.end}  ({self.days} sessions)",
            f"Capital           ${self.initial_capital:,.2f} -> ${self.final_equity:,.2f}",
            "",
            f"Total return     {pct(self.total_return)}   NET of costs",
            f"CAGR             {pct(self.cagr)}",
            f"Volatility       {pct(self.volatility)}",
            f"Sharpe           {num(self.sharpe)}",
            f"Sortino          {num(self.sortino)}",
            f"Calmar           {num(self.calmar)}",
            f"Max drawdown     {pct(self.max_drawdown)}"
            + (f"  ({self.max_drawdown_days}d underwater)" if self.max_drawdown_days else ""),
            f"ES (worst 5%)    {pct(self.expected_shortfall_5pct)}",
            "",
            f"Benchmark        {self.benchmark}",
            f"  bench return   {pct(self.benchmark_total_return)}",
            f"  excess         {pct(self.excess_vs_benchmark)}",
            f"  beta           {num(self.beta)}",
            f"  alpha (ann.)   {pct(self.alpha)}",
            "",
            f"Costs paid       ${self.total_costs:,.2f}"
            + (f"  ({self.cost_drag_pct:.2%} of starting capital)" if self.cost_drag_pct else ""),
            f"Turnover         {pct(self.turnover)}",
            f"Avg exposure     {pct(self.average_exposure)}",
            "",
            f"Trades           {self.trades.trades}",
            f"  win rate       {pct(self.trades.win_rate)}",
            f"  expectancy     ${self.trades.expectancy:,.2f}"
            if self.trades.expectancy is not None
            else "  expectancy     n/a",
            f"  profit factor  {num(self.trades.profit_factor)}",
            f"  avg hold       {num(self.trades.average_holding_days)} days",
        ]

        verdict = []
        if self.beat_benchmark is False:
            verdict.append(
                f"DID NOT BEAT {self.benchmark}: buying the benchmark was better."
            )
        if self.beat_cash is False:
            verdict.append("DID NOT BEAT CASH: holding cash was better.")
        if verdict:
            lines.extend(["", *verdict])
        for warning in self.warnings:
            lines.append(f"warn  {warning}")
        return "\n".join(lines)


def summarize(
    equity: pd.Series,
    *,
    benchmark_equity: pd.Series | None = None,
    benchmark_name: str = "SPY",
    risk_free_rate: float = 0.0,
    trade_pnls: list[float] | None = None,
    holding_days: list[float] | None = None,
    total_costs: float = 0.0,
    turnover: float | None = None,
    average_exposure: float | None = None,
    warnings: list[str] | None = None,
) -> PerformanceSummary:
    """Assemble a full summary from an equity curve."""
    summary = PerformanceSummary(warnings=list(warnings or []))
    if equity.empty:
        summary.warnings.append("empty equity curve; nothing to measure")
        return summary

    returns = daily_returns(equity)
    summary.start = equity.index[0]
    summary.end = equity.index[-1]
    summary.days = len(equity)
    summary.initial_capital = float(equity.iloc[0])
    summary.final_equity = float(equity.iloc[-1])

    summary.total_return = total_return(equity)
    summary.cagr = cagr(equity)
    summary.volatility = annualized_volatility(returns)
    summary.sharpe = sharpe(returns, risk_free_rate)
    summary.sortino = sortino(returns, risk_free_rate)
    summary.calmar = calmar(equity)
    summary.max_drawdown = max_drawdown(equity)
    summary.max_drawdown_days = drawdown_duration_days(equity)
    summary.expected_shortfall_5pct = expected_shortfall(returns)

    summary.total_costs = total_costs
    if summary.initial_capital > 0:
        summary.cost_drag_pct = total_costs / summary.initial_capital
    summary.turnover = turnover
    summary.average_exposure = average_exposure

    if benchmark_equity is not None and not benchmark_equity.empty:
        summary.benchmark = benchmark_name
        summary.benchmark_total_return = total_return(benchmark_equity)
        summary.benchmark_cagr = cagr(benchmark_equity)
        if summary.total_return is not None and summary.benchmark_total_return is not None:
            summary.excess_vs_benchmark = (
                summary.total_return - summary.benchmark_total_return
            )
        summary.beta, summary.alpha = beta_alpha(
            returns, daily_returns(benchmark_equity), risk_free_rate
        )

    if trade_pnls is not None:
        summary.trades = trade_stats(trade_pnls, holding_days)

    if summary.days < TRADING_DAYS:
        summary.warnings.append(
            f"only {summary.days} sessions; too short to judge a strategy"
        )
    if trade_pnls is not None and len(trade_pnls) < 30:
        summary.warnings.append(
            f"only {len(trade_pnls)} trades; expectancy is not yet distinguishable "
            "from noise"
        )
    return summary
