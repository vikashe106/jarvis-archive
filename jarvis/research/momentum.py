"""Cross-sectional momentum, replicated the way the literature specifies it.

Jegadeesh and Titman rank stocks on trailing return and hold the extremes. The
finding is among the most replicated in asset pricing and among the most
frequently misapplied, usually in one of three ways this module is built to
avoid.

**The published premium is long-short.** Much of it comes from the loser leg,
and our account cannot short. So every specification produces three separate
return streams -- winners, losers, and the long-short spread -- and the
long-short number is labelled academic. It is reported because reproducing the
original finding is how we know the replication works at all, not because it is
tradeable here.

**The skip month is not optional.** Jegadeesh and Titman skip the most recent
month between formation and holding, because short-horizon reversal runs the
other way and contaminates the signal. A 12-month lookback with no skip is
partly a bet against the one-month reversal effect. Both are computed so the
difference is visible rather than assumed.

**Formation uses only what was knowable.** The signal at a formation date uses
returns strictly before it, positions are taken at the next session's open, and
the liquidity screen uses raw prices -- the price actually paid -- not
split-adjusted ones. A stock trading at half a cent in 2017 has a
split-adjusted price in the hundreds of thousands, and screening on the wrong
one lets it into a liquid universe.

Running the standard grid of lookbacks and holding periods is a multiple-testing
problem, not a robustness check. Each specification is a trial, and the caller
is expected to record them as such.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "CANONICAL_SPECS",
    "MomentumResult",
    "MomentumSpec",
    "PricePanel",
    "build_panel",
    "run_specification",
]


@dataclass(frozen=True)
class MomentumSpec:
    """One momentum specification, as the literature parameterises it."""

    lookback_months: int
    skip_months: int = 1
    hold_months: int = 1
    n_portfolios: int = 10

    @property
    def name(self) -> str:
        skip = f"-{self.skip_months}" if self.skip_months else ""
        return f"{self.lookback_months}{skip}m/hold{self.hold_months}m"

    @property
    def lookback_sessions(self) -> int:
        return int(self.lookback_months * 21)

    @property
    def skip_sessions(self) -> int:
        return int(self.skip_months * 21)

    @property
    def hold_sessions(self) -> int:
        return int(self.hold_months * 21)


# The grid the literature actually uses. Deliberately not exhaustive: every
# additional cell is another trial against the multiple-testing correction, and
# a wider search does not make a weak result stronger.
CANONICAL_SPECS: tuple[MomentumSpec, ...] = (
    MomentumSpec(3, skip_months=1, hold_months=1),
    MomentumSpec(6, skip_months=1, hold_months=1),
    MomentumSpec(9, skip_months=1, hold_months=1),
    MomentumSpec(12, skip_months=1, hold_months=1),
    MomentumSpec(12, skip_months=0, hold_months=1),   # no skip, for contrast
    MomentumSpec(6, skip_months=1, hold_months=3),
    MomentumSpec(12, skip_months=1, hold_months=3),
)


@dataclass
class PricePanel:
    """Wide matrices of adjusted and raw prices, aligned on one date index.

    Held as matrices rather than per-symbol frames because the ranking is
    cross-sectional: every formation date needs every symbol at once, and doing
    that symbol by symbol is what made an earlier version take hours.
    """

    dates: list[dt.date]
    symbols: list[str]
    adjusted: np.ndarray        # (n_dates, n_symbols), NaN where not trading
    raw_close: np.ndarray
    dollar_volume: np.ndarray

    def index_of(self, date: dt.date) -> int | None:
        try:
            return self.dates.index(date)
        except ValueError:
            return None

    def month_ends(self) -> list[int]:
        """Positions of the last session in each month."""
        out: list[int] = []
        for i, date in enumerate(self.dates):
            if i + 1 == len(self.dates) or self.dates[i + 1].month != date.month:
                out.append(i)
        return out


def build_panel(
    bars,
    start: dt.date,
    end: dt.date,
    *,
    min_price: float = 5.0,
    min_dollar_volume: float = 1_000_000.0,
    min_sessions: int = 300,
    max_symbols: int | None = None,
) -> PricePanel:
    """Assemble the wide price matrices from the bar repository.

    Symbols are kept if they ever meet the liquidity floor, and the floor is
    re-applied per date at formation. Dropping a symbol entirely because it is
    illiquid *today* would be survivorship filtering: a company that was liquid
    in 2016 and delisted in 2019 belongs in the 2016 cross-section.
    """
    spine = bars.read("SPY", adjustment="split")
    spine = spine[(spine["date"] >= start) & (spine["date"] <= end)]
    dates = spine["date"].tolist()
    position = {d: i for i, d in enumerate(dates)}

    symbols: list[str] = []
    adjusted_columns: list[np.ndarray] = []
    raw_columns: list[np.ndarray] = []
    volume_columns: list[np.ndarray] = []

    for symbol in bars.symbols():
        frame = bars.read(symbol, adjustment="split")
        frame = frame[(frame["date"] >= start) & (frame["date"] <= end)]
        if len(frame) < min_sessions:
            continue

        raw = frame["close"].astype("float64").to_numpy()
        volume = frame["volume"].astype("float64").to_numpy()
        traded = pd.Series(raw * volume).rolling(20).median().to_numpy()
        # Ever liquid, evaluated on RAW prices. A split-adjusted price says
        # nothing about what could be bought on the day.
        if not np.any((raw >= min_price) & (traded >= min_dollar_volume)):
            continue

        adjusted_column = np.full(len(dates), np.nan)
        raw_column = np.full(len(dates), np.nan)
        volume_column = np.full(len(dates), np.nan)
        adj = frame["adj_close"].astype("float64").to_numpy()
        for j, date in enumerate(frame["date"].tolist()):
            i = position.get(date)
            if i is not None:
                adjusted_column[i] = adj[j]
                raw_column[i] = raw[j]
                volume_column[i] = traded[j]

        symbols.append(symbol)
        adjusted_columns.append(adjusted_column)
        raw_columns.append(raw_column)
        volume_columns.append(volume_column)
        if max_symbols is not None and len(symbols) >= max_symbols:
            break

    if not symbols:
        return PricePanel(dates, [], np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0)))

    return PricePanel(
        dates=dates,
        symbols=symbols,
        adjusted=np.column_stack(adjusted_columns),
        raw_close=np.column_stack(raw_columns),
        dollar_volume=np.column_stack(volume_columns),
    )


@dataclass
class MomentumResult:
    """Three return streams from one specification, plus what built them."""

    spec: MomentumSpec
    dates: list[dt.date] = field(default_factory=list)
    winners: np.ndarray = field(default_factory=lambda: np.array([]))
    losers: np.ndarray = field(default_factory=lambda: np.array([]))
    long_short: np.ndarray = field(default_factory=lambda: np.array([]))
    mean_names_held: float = 0.0
    rebalances: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def has_data(self) -> bool:
        return self.winners.size > 30

    def summary(self, periods_per_year: float = 252.0) -> str:
        def line(label: str, values: np.ndarray) -> str:
            if values.size == 0:
                return f"    {label:<24} no data"
            mean = float(np.mean(values))
            volatility = float(np.std(values, ddof=1))
            sharpe = (
                mean / volatility * np.sqrt(periods_per_year)
                if volatility > 0
                else 0.0
            )
            return (
                f"    {label:<24} {mean * periods_per_year:+7.2%}/yr  "
                f"vol {volatility * np.sqrt(periods_per_year):6.2%}  "
                f"Sharpe {sharpe:+5.2f}"
            )

        return "\n".join(
            [
                f"  {self.spec.name}  ({self.rebalances} rebalances, "
                f"{self.mean_names_held:.0f} names per leg)",
                line("winners (long-only)", self.winners),
                line("losers", self.losers),
                line("long-short (academic)", self.long_short),
            ]
        )


def run_specification(
    panel: PricePanel,
    spec: MomentumSpec,
    *,
    min_price: float = 5.0,
    min_dollar_volume: float = 1_000_000.0,
    min_names: int = 50,
    cost_bps_one_way: float = 5.0,
) -> MomentumResult:
    """Form portfolios monthly and return their daily returns.

    Costs are charged on the rebalance day only, sized by the fraction of the
    book that actually turns over. Charging them daily would overstate them by
    the holding period; charging them not at all is how a reversal strategy
    survives a backtest it should not.
    """
    result = MomentumResult(spec=spec)
    if not panel.symbols:
        result.notes.append("empty panel")
        return result

    n_dates = len(panel.dates)
    formation_points = [
        i
        for i in panel.month_ends()
        if i >= spec.lookback_sessions + spec.skip_sessions and i + 1 < n_dates
    ]
    if not formation_points:
        result.notes.append("no formation dates with enough history")
        return result

    # Lists, not running totals. With a multi-month hold several formation
    # cohorts are live at once -- the standard overlapping-portfolio
    # construction holds 1/K of the book in each -- so their returns must be
    # AVERAGED. Summing them levers the book by the number of cohorts, which
    # showed up as a market beta of 2.85 on a long-only equity portfolio.
    daily_winner: dict[int, list[float]] = {}
    daily_loser: dict[int, list[float]] = {}
    names_held: list[int] = []
    previous_winners: set[int] = set()
    cost = cost_bps_one_way / 10_000.0

    for formation in formation_points:
        # Signal window ends BEFORE the skip, so nothing inside the skipped
        # month can influence the ranking.
        end_index = formation - spec.skip_sessions
        start_index = end_index - spec.lookback_sessions
        if start_index < 0:
            continue

        begin_price = panel.adjusted[start_index]
        end_price = panel.adjusted[end_index]
        formation_raw = panel.raw_close[formation]
        formation_volume = panel.dollar_volume[formation]

        with np.errstate(invalid="ignore", divide="ignore"):
            signal = end_price / begin_price - 1.0

        eligible = (
            np.isfinite(signal)
            & np.isfinite(formation_raw)
            & (formation_raw >= min_price)
            & (formation_volume >= min_dollar_volume)
            # Must be trading on the day we would buy.
            & np.isfinite(panel.adjusted[formation + 1])
        )
        candidates = np.flatnonzero(eligible)
        if candidates.size < min_names:
            continue

        ordered = candidates[np.argsort(signal[candidates])]
        bucket = ordered.size // spec.n_portfolios
        if bucket < 1:
            continue
        losers = ordered[:bucket]
        winners = ordered[-bucket:]
        names_held.append(bucket)
        result.rebalances += 1

        turnover = (
            1.0
            if not previous_winners
            else 1.0 - len(previous_winners & set(winners.tolist())) / bucket
        )
        previous_winners = set(winners.tolist())

        horizon = min(spec.hold_sessions, n_dates - formation - 1)
        for step in range(1, horizon + 1):
            today, yesterday = formation + step, formation + step - 1
            for leg, store in ((winners, daily_winner), (losers, daily_loser)):
                current = panel.adjusted[today, leg]
                prior = panel.adjusted[yesterday, leg]
                valid = np.isfinite(current) & np.isfinite(prior) & (prior > 0)
                if not valid.any():
                    continue
                move = float(np.mean(current[valid] / prior[valid] - 1.0))
                # Round-trip cost on the rebalance day, scaled by turnover.
                if step == 1 and leg is winners:
                    move -= 2 * cost * turnover
                store.setdefault(today, []).append(move)

    positions = sorted(set(daily_winner) | set(daily_loser))
    if not positions:
        result.notes.append("no holding days produced returns")
        return result

    result.dates = [panel.dates[i] for i in positions]
    result.winners = np.array(
        [float(np.mean(daily_winner[i])) if i in daily_winner else 0.0
         for i in positions]
    )
    result.losers = np.array(
        [float(np.mean(daily_loser[i])) if i in daily_loser else 0.0
         for i in positions]
    )
    result.long_short = result.winners - result.losers
    result.mean_names_held = float(np.mean(names_held)) if names_held else 0.0
    return result
