"""Evaluate a strategy against every benchmark at once, not against one.

Three studies and two of my own passes have been misled by the same thing: an
edge measured against the universe and an edge measured against SPY differ by
about six percentage points a year, because an equal-weight long-only book gives
that up to a cap-weighted index before any signal fires. Quoting either number
alone is a choice about the answer.

So this reports the ladder together and there is no way to ask it for one rung:

- **cash**, because doing nothing is always available;
- **the benchmark**, because buying the index is what the money would otherwise
  do;
- **any peer** worth naming, because "beats SPY" and "beats an equal-weight S&P"
  are different claims;
- **risk-adjusted**, because a strategy that matches the index with half the
  drawdown is a real result and a strategy that beats it with twice the drawdown
  is usually leverage wearing a costume.

Costs are charged on turnover rather than assumed away. That matters more here
than in a cross-sectional study: at a five-day holding period this account's
21.6bps round trip costs about 10.8% a year, and at twenty days about 2.7%, so
the same signal can be profitable or ruinous depending only on how often it
trades.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from jarvis.statistics.significance import mean_significance

TRADING_DAYS = 252.0

# One-way cost. The 21.6bps figure measured on this account is a round trip.
DEFAULT_ROUND_TRIP_BPS = 21.6


@dataclass(frozen=True)
class Comparison:
    """How the strategy did against one alternative."""

    name: str
    excess_annual: float
    t_statistic: float
    p_value: float
    win_rate: float

    @property
    def beats(self) -> bool:
        return self.excess_annual > 0


@dataclass(frozen=True)
class Evaluation:
    """Everything needed to judge a strategy, reported together."""

    label: str
    annual_return: float
    annual_volatility: float
    sharpe: float
    max_drawdown: float
    time_in_market: float
    turnover_per_year: float
    cost_drag_annual: float
    n_days: int
    n_years: float
    comparisons: tuple[Comparison, ...]

    def comparison(self, name: str) -> Comparison | None:
        for c in self.comparisons:
            if c.name == name:
                return c
        return None

    def render(self) -> str:
        lines = [
            f"{self.label}",
            f"  return {self.annual_return:>7.2%}/yr   vol {self.annual_volatility:>6.2%}"
            f"   Sharpe {self.sharpe:>5.2f}   maxDD {self.max_drawdown:>7.2%}",
            f"  in market {self.time_in_market:>5.1%}   turnover {self.turnover_per_year:>5.2f}x/yr"
            f"   cost drag {self.cost_drag_annual:>6.2%}/yr"
            f"   {self.n_years:.1f} years",
        ]
        for c in self.comparisons:
            mark = "+" if c.beats else "-"
            lines.append(
                f"    {mark} vs {c.name:<12} {c.excess_annual:>+7.2%}/yr"
                f"  t={c.t_statistic:>6.2f}  p={c.p_value:>6.4f}"
                f"  win {c.win_rate:>5.1%}"
            )
        return "\n".join(lines)


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough decline of the compounded series."""
    if returns.empty:
        return 0.0
    curve = (1.0 + returns.fillna(0.0)).cumprod()
    peak = curve.cummax()
    return float((curve / peak - 1.0).min())


def annualise(daily: pd.Series) -> tuple[float, float]:
    """Geometric annual return and annualised volatility."""
    clean = daily.dropna()
    if len(clean) < 2:
        return 0.0, 0.0
    total = float((1.0 + clean).prod())
    years = len(clean) / TRADING_DAYS
    if years <= 0 or total <= 0:
        return 0.0, 0.0
    return total ** (1.0 / years) - 1.0, float(clean.std(ddof=1)) * math.sqrt(TRADING_DAYS)


def apply_costs(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    round_trip_bps: float = DEFAULT_ROUND_TRIP_BPS,
    cash_column: str | None = "CASH",
) -> tuple[pd.Series, float, float]:
    """Net daily returns, annual turnover, and the annual cost drag.

    Weights are the allocation held *into* each day, so a change between
    consecutive rows is a trade that happens before that day's return is earned.
    Cash is excluded from turnover: moving out of a position costs a commission
    and a spread, and the cash leg of that same trade is not charged twice.
    """
    aligned = returns.reindex(columns=weights.columns).fillna(0.0)
    gross = (weights * aligned).sum(axis=1)

    traded = [c for c in weights.columns if c != cash_column]
    changes = weights[traded].diff().abs().sum(axis=1).fillna(0.0)
    one_way = round_trip_bps / 2.0 / 10000.0
    costs = changes * one_way

    net = gross - costs
    years = max(len(weights) / TRADING_DAYS, 1e-9)
    turnover_per_year = float(changes.sum()) / years / 2.0
    cost_drag = float(costs.sum()) / years
    return net, turnover_per_year, cost_drag


def evaluate(
    label: str,
    net_returns: pd.Series,
    benchmarks: dict[str, pd.Series],
    *,
    time_in_market: float = 1.0,
    turnover_per_year: float = 0.0,
    cost_drag_annual: float = 0.0,
    holding_periods: int = 1,
) -> Evaluation:
    """Score a net daily return series against the full ladder.

    `benchmarks` must include the alternatives the account actually has. A
    comparison against a portfolio that cannot be held -- a long-short spread, a
    universe average -- belongs in a research note, not here.
    """
    net = net_returns.dropna()
    annual, vol = annualise(net)
    sharpe = annual / vol if vol > 0 else 0.0

    comparisons: list[Comparison] = []
    for name, series in benchmarks.items():
        joined = pd.concat({"s": net, "b": series}, axis=1).dropna()
        if len(joined) < 60:
            continue
        diff = (joined["s"] - joined["b"]).to_numpy()
        result = mean_significance(diff, holding_periods=holding_periods)
        # Geometric, so a daily mean is not quietly annualised as if returns
        # compounded linearly.
        s_annual, _ = annualise(joined["s"])
        b_annual, _ = annualise(joined["b"])
        comparisons.append(
            Comparison(
                name=name,
                excess_annual=s_annual - b_annual,
                t_statistic=result.t_statistic,
                p_value=result.p_value,
                win_rate=float((diff > 0).mean()),
            )
        )

    return Evaluation(
        label=label,
        annual_return=annual,
        annual_volatility=vol,
        sharpe=sharpe,
        max_drawdown=max_drawdown(net),
        time_in_market=time_in_market,
        turnover_per_year=turnover_per_year,
        cost_drag_annual=cost_drag_annual,
        n_days=len(net),
        n_years=len(net) / TRADING_DAYS,
        comparisons=tuple(comparisons),
    )


def block_permutation_placebo(
    weights: pd.Series,
    asset_returns: pd.Series,
    *,
    n: int = 500,
    block: int = 21,
    seed: int = 20260906,
) -> tuple[float, float]:
    """What the same allocation pattern earns on shuffled history.

    The weight *path* is preserved in blocks and the returns are re-ordered, so
    the placebo keeps the strategy's turnover and time-in-market and destroys
    only the alignment between the two. If a timing rule does as well on
    shuffled history, it is not timing anything.

    Returns `(placebo_mean_annual, percentile_of_actual)`.
    """
    rng = np.random.default_rng(seed)
    joined = pd.concat({"w": weights, "r": asset_returns}, axis=1).dropna()
    w = joined["w"].to_numpy()
    r = joined["r"].to_numpy()
    actual = float(np.nanmean(w * r)) * TRADING_DAYS

    blocks = [r[i : i + block] for i in range(0, len(r), block)]
    draws = np.empty(n)
    for i in range(n):
        order = rng.permutation(len(blocks))
        shuffled = np.concatenate([blocks[j] for j in order])[: len(w)]
        draws[i] = float(np.nanmean(w * shuffled)) * TRADING_DAYS

    return float(draws.mean()), float((draws < actual).mean())


def block_permutation_drawdown(
    weights: pd.Series,
    asset_returns: pd.Series,
    cash_returns: pd.Series,
    *,
    n: int = 500,
    block: int = 21,
    seed: int = 20260906,
) -> tuple[float, float, float]:
    """Does this timing reduce drawdown more than random timing would?

    The right placebo for a risk-reduction claim, and not the same question as
    the return placebo. Sitting out of the market a quarter of the time reduces
    drawdown *mechanically*, whatever the rule is, so a drawdown improvement is
    only evidence if the rule beats an arbitrary schedule with the same
    time-in-market.

    The weight path is preserved in blocks and the return history is shuffled,
    so exposure and turnover are held fixed and only the alignment is destroyed.

    Returns `(actual_drawdown, placebo_median_drawdown, percentile)` where the
    percentile is the share of placebo draws with a *worse* drawdown -- so high
    is good, and 95 or above is the bar.

    **The weight series must vary for this to mean anything.** With a constant
    weight it degenerates into a comparison between the real return ordering and
    shuffled ones, which measures return clustering rather than skill.

    Which direction the shuffling biases the result depends on the data, and on
    real markets it makes the test harder. A genuine crash spans several blocks,
    so shuffling breaks it apart and the placebo paths draw down *less* than the
    true one; a rule that still beats them has cleared a higher bar than a naive
    reading suggests. On independent returns with no clustering to break, the
    reverse holds and shuffling can manufacture declines that were never there.
    """
    rng = np.random.default_rng(seed)
    joined = pd.concat(
        {"w": weights, "r": asset_returns, "c": cash_returns}, axis=1
    ).dropna()
    w = joined["w"].to_numpy()
    r = joined["r"].to_numpy()
    c = joined["c"].to_numpy()

    actual = max_drawdown(pd.Series(w * r + (1.0 - w) * c))

    blocks_r = [r[i : i + block] for i in range(0, len(r), block)]
    blocks_c = [c[i : i + block] for i in range(0, len(c), block)]
    draws = np.empty(n)
    for i in range(n):
        order = rng.permutation(len(blocks_r))
        sr = np.concatenate([blocks_r[j] for j in order])[: len(w)]
        sc = np.concatenate([blocks_c[j] for j in order])[: len(w)]
        draws[i] = max_drawdown(pd.Series(w * sr + (1.0 - w) * sc))

    # Drawdowns are negative; "worse" means more negative.
    percentile = float((draws < actual).mean())
    return actual, float(np.median(draws)), percentile
