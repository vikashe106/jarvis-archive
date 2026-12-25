"""Backtesting engine.

Built to make self-deception hard rather than to make results look good.

**Signals see only the past.** A strategy is handed history strictly before the
decision date and its orders fill at the *next* session's open. Computing a
signal from a day's close and filling at that same close is the most common
look-ahead bug in retail backtesting, and it is worth several percent a year of
imaginary return.

**The universe is rebuilt every rebalance** from securities listed on that date,
including ones that later died, then screened on point-in-time liquidity. A
strategy never sees a name before it listed or after it delisted.

**Delisting is an event, not an absence.** A held position whose security stops
trading is liquidated at its last available price and recorded. Letting it
vanish from the panel silently converts every bankruptcy into a free exit.

**Costs are charged, not assumed away**, from the same `risk_policy.yaml` the
live system uses. Reported returns are net.

Money here is `float`, unlike the live path which is `Decimal`. That is
deliberate: a backtest is statistical estimation over thousands of paths where
vectorised float is the right tool, while live execution is money movement where
binary rounding is unacceptable. The boundary between the two is the strategy
registry -- nothing crosses it but parameters.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol

import pandas as pd

from jarvis.core.clock import is_trading_day
from jarvis.research.metrics import PerformanceSummary, summarize
from jarvis.research.screening import LiquidityScreen, ScreenCriteria
from jarvis.risk.policy import CostModel, RiskPolicy
from jarvis.storage.bars import BarRepository
from jarvis.storage.universe import UniverseRepository


@dataclass(frozen=True)
class BacktestConfig:
    start: dt.date
    end: dt.date
    initial_capital: float = 10_000.0
    benchmark: str = "SPY"
    risk_free_rate: float = 0.0
    rebalance: str = "weekly"  # daily | weekly | monthly
    max_positions: int = 8
    criteria: ScreenCriteria = field(default_factory=ScreenCriteria)

    # Historical bid/ask is not available from any provider in this stack, so
    # spread is an assumption rather than data. Deliberately pessimistic: for a
    # liquid ETF the real figure is nearer 1bp, and being wrong in the
    # optimistic direction is what makes a backtest lie.
    assumed_spread_bps: float = 10.0
    # Names below the liquid threshold get a wider assumed spread.
    illiquid_spread_bps: float = 40.0
    illiquid_dollar_volume: float = 20_000_000.0

    # What a delisted holding is assumed to be worth, as a fraction of its last
    # observed close. Liquidating at the last close treats every bankruptcy as
    # a clean exit at the last traded price, which is exactly wrong for the
    # cases that matter: cancelled common equity recovers nothing, and the last
    # print before a halt is not a price anyone could have sold at.
    #
    # 0.30 is a deliberate compromise, not an estimate of anything. Delistings
    # are a mix of bankruptcies (near zero) and mergers or take-privates (near
    # par), and this panel cannot distinguish them. Admission decisions should
    # use the pessimistic sensitivity, not this default.
    delisting_recovery: float = 0.30


@dataclass
class Fill:
    date: dt.date
    symbol: str
    side: str
    shares: float
    price: float
    cost: float
    reason: str = ""


@dataclass
class ClosedTrade:
    symbol: str
    entry_date: dt.date
    exit_date: dt.date
    shares: float
    entry_price: float
    exit_price: float
    costs: float
    exit_reason: str

    @property
    def pnl(self) -> float:
        return (self.exit_price - self.entry_price) * self.shares - self.costs

    @property
    def return_pct(self) -> float:
        """Return on the capital this trade actually used.

        Monte Carlo must resample returns, not dollars: a compounding strategy
        makes late trades many times larger than early ones, and replaying
        dollar P&Ls against a fixed starting base produces simulated drawdowns
        beyond -100%, which a long-only position cannot experience.
        """
        cost_basis = self.entry_price * self.shares
        return 0.0 if cost_basis <= 0 else self.pnl / cost_basis

    @property
    def holding_days(self) -> int:
        return (self.exit_date - self.entry_date).days


@dataclass
class Lot:
    symbol: str
    shares: float
    entry_price: float
    entry_date: dt.date
    costs: float = 0.0


class BacktestContext:
    """What a strategy may see on a decision date. Nothing later exists."""

    def __init__(
        self,
        as_of: dt.date,
        candidates: list[str],
        panel: dict[str, pd.DataFrame],
        holdings: dict[str, Lot],
        equity: float,
        cash: float,
    ) -> None:
        self.as_of = as_of
        self.candidates = candidates
        self._panel = panel
        self.holdings = holdings
        self.equity = equity
        self.cash = cash

    def history(self, symbol: str, lookback: int | None = None) -> pd.DataFrame:
        """Bars strictly before the decision date."""
        frame = self._panel.get(symbol)
        if frame is None or frame.empty:
            return pd.DataFrame()
        past = frame[frame["date"] < self.as_of]
        return past.tail(lookback) if lookback else past

    def last_close(self, symbol: str) -> float | None:
        past = self.history(symbol, 1)
        return None if past.empty else float(past.iloc[-1]["close"])

    def returns(self, symbol: str, days: int) -> float | None:
        """Trailing total return over `days` sessions, adjusted for splits."""
        past = self.history(symbol, days + 1)
        if len(past) < days + 1:
            return None
        closes = past["adj_close"] if "adj_close" in past else past["close"]
        first, last = float(closes.iloc[0]), float(closes.iloc[-1])
        return None if first <= 0 else last / first - 1.0

    def holds(self, symbol: str) -> bool:
        return symbol in self.holdings


class Strategy(Protocol):
    """Produces target portfolio weights for a decision date."""

    name: str

    def target_weights(self, ctx: BacktestContext) -> dict[str, float]: ...


@dataclass
class BacktestResult:
    strategy: str
    config: BacktestConfig
    equity: pd.Series
    benchmark_equity: pd.Series
    summary: PerformanceSummary
    fills: list[Fill] = field(default_factory=list)
    trades: list[ClosedTrade] = field(default_factory=list)
    delistings: list[str] = field(default_factory=list)
    universe_sizes: dict[dt.date, int] = field(default_factory=dict)

    def render(self) -> str:
        head = f"{self.strategy}  ({self.config.rebalance} rebalance)"
        lines = [head, "=" * len(head), self.summary.render()]
        if self.delistings:
            lines.append("")
            lines.append(f"delistings handled: {', '.join(self.delistings)}")
        return "\n".join(lines)


class BacktestEngine:
    """Runs a strategy over history with point-in-time discipline."""

    def __init__(
        self,
        bars: BarRepository,
        universe: UniverseRepository | None = None,
        policy: RiskPolicy | None = None,
    ) -> None:
        self.bars = bars
        self.universe = universe
        self.policy = policy or RiskPolicy.load()
        self.costs: CostModel = self.policy.costs
        # Rebound to the loaded panel at the start of each run.
        self.screen = LiquidityScreen(bars, universe)

    # -- data ---------------------------------------------------------------

    def _load_panel(self, symbols: list[str]) -> dict[str, pd.DataFrame]:
        """Load history with open, high and low adjusted alongside close.

        `BarRepository.read` adjusts the close and leaves the other columns raw,
        which is fine for a screen but catastrophic for a simulation: execution
        fills at the open, so a 10-for-1 split reads as a 90% loss on a position
        held through it. NVDA's June 2024 split alone produced a fictitious
        $4,309 loss before this was applied, and the trade ledger disagreed with
        the equity curve by $99,000 across the run.

        Scaling every price column by the same close-derived factor keeps share
        counts constant through a split, which is what actually happens to a
        holder.
        """
        panel: dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            frame = self.bars.read(symbol, adjustment="split")
            if frame.empty:
                continue
            frame = frame.reset_index(drop=True)
            close = frame["close"].astype("float64")
            factor = (frame["adj_close"].astype("float64") / close).where(close > 0, 1.0)
            for column in ("open", "high", "low"):
                frame[f"adj_{column}"] = frame[column].astype("float64") * factor
            panel[symbol] = frame
        return panel

    @staticmethod
    def _bar_on(frame: pd.DataFrame, date: dt.date) -> pd.Series | None:
        rows = frame[frame["date"] == date]
        return None if rows.empty else rows.iloc[0]

    def _rebalance_dates(self, sessions: list[dt.date], how: str) -> set[dt.date]:
        if how == "daily":
            return set(sessions)
        keyed: dict[tuple, dt.date] = {}
        for session in sessions:
            if how == "weekly":
                key = session.isocalendar()[:2]
            elif how == "monthly":
                key = (session.year, session.month)
            else:
                raise ValueError(f"unknown rebalance frequency {how!r}")
            # First session of each period.
            keyed.setdefault(key, session)
        return set(keyed.values())

    # -- costs --------------------------------------------------------------

    def _spread_bps(self, config: BacktestConfig, dollar_volume: float | None) -> float:
        if dollar_volume is not None and dollar_volume < config.illiquid_dollar_volume:
            return config.illiquid_spread_bps
        return config.assumed_spread_bps

    def _trade_cost(
        self,
        config: BacktestConfig,
        notional: float,
        dollar_volume: float | None,
        is_sell: bool,
    ) -> float:
        bps = self.costs.estimate_cost_bps(
            spread_bps=Decimal(str(self._spread_bps(config, dollar_volume))),
            notional=Decimal(str(abs(notional))),
            avg_dollar_volume=(
                Decimal(str(dollar_volume)) if dollar_volume else None
            ),
            is_sell=is_sell,
            extended_hours=False,
        )
        return abs(notional) * float(bps) / 10_000.0

    # -- the run ------------------------------------------------------------

    def run(self, strategy: Strategy, config: BacktestConfig) -> BacktestResult:
        warnings: list[str] = []
        if self.universe is not None:
            floor_warning = self.universe.research_floor_warning(config.start)
            if floor_warning:
                warnings.append(floor_warning)

        available = self.bars.symbols()
        panel = self._load_panel(available)
        # Screen from memory: re-reading Parquet per rebalance is a
        # thousand file opens per decision and dominates the runtime.
        self.screen = LiquidityScreen(self.bars, self.universe, panel=panel)
        if config.benchmark not in panel:
            raise ValueError(
                f"benchmark {config.benchmark} has no cached history; "
                "it is required to judge whether the strategy beat buying it"
            )

        sessions = [
            d
            for d in sorted(panel[config.benchmark]["date"].tolist())
            if config.start <= d <= config.end and is_trading_day(d)
        ]
        if len(sessions) < 2:
            raise ValueError("not enough sessions in the requested range")

        rebalance_dates = self._rebalance_dates(sessions, config.rebalance)

        cash = config.initial_capital
        holdings: dict[str, Lot] = {}
        equity_points: list[tuple[dt.date, float]] = []
        fills: list[Fill] = []
        trades: list[ClosedTrade] = []
        delistings: list[str] = []
        universe_sizes: dict[dt.date, int] = {}
        total_costs = 0.0
        turnover_notional = 0.0
        exposures: list[float] = []
        pending: dict[str, float] | None = None

        for index, today in enumerate(sessions):
            # 1. Execute yesterday's decisions at today's open.
            if pending is not None:
                cash, filled, cost = self._execute(
                    pending, today, panel, holdings, cash, config, trades
                )
                fills.extend(filled)
                total_costs += cost
                turnover_notional += sum(abs(f.shares * f.price) for f in filled)
                pending = None

            # 2. Force-exit anything that stopped trading.
            cash, forced = self._handle_delistings(
                today, panel, holdings, cash, config, trades
            )
            for fill in forced:
                fills.append(fill)
                total_costs += fill.cost
                if fill.symbol not in delistings:
                    delistings.append(fill.symbol)

            # 3. Mark to market on today's close.
            position_value = 0.0
            for symbol, lot in holdings.items():
                bar = self._bar_on(panel[symbol], today)
                price = (
                    float(bar.get("adj_close", bar["close"]))
                    if bar is not None
                    else lot.entry_price
                )
                position_value += lot.shares * price
            equity = cash + position_value
            equity_points.append((today, equity))
            exposures.append(position_value / equity if equity > 0 else 0.0)

            # 4. Decide, using only data before tomorrow, to fill at tomorrow's open.
            is_last = index == len(sessions) - 1
            if today in rebalance_dates and not is_last and equity > 0:
                decision_date = sessions[index + 1]
                candidates = self._candidates(decision_date, panel, config)
                universe_sizes[decision_date] = len(candidates)
                ctx = BacktestContext(
                    as_of=decision_date,
                    candidates=candidates,
                    panel=panel,
                    holdings=holdings,
                    equity=equity,
                    cash=cash,
                )
                pending = self._normalize(strategy.target_weights(ctx), config)

        equity_series = pd.Series(
            [v for _, v in equity_points],
            index=pd.Index([d for d, _ in equity_points], name="date"),
        )
        benchmark_series = self._benchmark_curve(
            panel[config.benchmark], sessions, config
        )

        if not delistings and self.universe is not None:
            warnings.append(
                "no delistings occurred in this run; confirm the universe was "
                "point-in-time and not built from currently-listed names"
            )

        summary = summarize(
            equity_series,
            benchmark_equity=benchmark_series,
            benchmark_name=config.benchmark,
            risk_free_rate=config.risk_free_rate,
            trade_pnls=[t.pnl for t in trades],
            holding_days=[float(t.holding_days) for t in trades],
            total_costs=total_costs,
            turnover=(
                turnover_notional / config.initial_capital
                if config.initial_capital
                else None
            ),
            average_exposure=(sum(exposures) / len(exposures) if exposures else None),
            warnings=warnings,
        )

        return BacktestResult(
            strategy=getattr(strategy, "name", type(strategy).__name__),
            config=config,
            equity=equity_series,
            benchmark_equity=benchmark_series,
            summary=summary,
            fills=fills,
            trades=trades,
            delistings=delistings,
            universe_sizes=universe_sizes,
        )

    # -- mechanics ----------------------------------------------------------

    def _candidates(
        self, date: dt.date, panel: dict[str, pd.DataFrame], config: BacktestConfig
    ) -> list[str]:
        cached = [s for s in panel if s != config.benchmark]
        if self.universe is not None:
            listed = set(self.universe.listed_on(date))
            cached = [s for s in cached if s in listed]
        result = self.screen.run(date, config.criteria, symbols=cached)
        return result.passed

    @staticmethod
    def _normalize(
        weights: dict[str, float], config: BacktestConfig
    ) -> dict[str, float]:
        """Clip to long-only, cap the count, and never exceed fully invested.

        Long-only is a broker constraint, not a modelling choice: agentic
        accounts cannot short, so a negative weight is unimplementable and is
        dropped rather than silently traded.
        """
        positive = {s: w for s, w in weights.items() if w > 0}
        if not positive:
            return {}
        ranked = sorted(positive.items(), key=lambda kv: -kv[1])[: config.max_positions]
        total = sum(w for _, w in ranked)
        if total > 1.0:
            return {s: w / total for s, w in ranked}
        return dict(ranked)

    def _avg_dollar_volume(
        self, frame: pd.DataFrame, date: dt.date, lookback: int = 20
    ) -> float | None:
        past = frame[frame["date"] < date].tail(lookback)
        if past.empty:
            return None
        typical = (past["high"] + past["low"] + past["close"]) / 3.0
        return float((typical * past["volume"]).median())

    def _execute(
        self,
        targets: dict[str, float],
        date: dt.date,
        panel: dict[str, pd.DataFrame],
        holdings: dict[str, Lot],
        cash: float,
        config: BacktestConfig,
        trades: list[ClosedTrade],
    ) -> tuple[float, list[Fill], float]:
        """Fill target weights at today's open."""
        fills: list[Fill] = []
        total_cost = 0.0

        equity = cash + sum(
            lot.shares * self._open_price(panel, s, date, lot.entry_price)
            for s, lot in holdings.items()
        )

        # Sell first, so proceeds fund the buys -- the same ordering the live
        # system faces with settled cash.
        for symbol in list(holdings):
            if symbol in targets:
                continue
            price = self._open_price(panel, symbol, date, None)
            if price is None:
                continue
            lot = holdings.pop(symbol)
            adv = self._avg_dollar_volume(panel[symbol], date)
            cost = self._trade_cost(config, lot.shares * price, adv, is_sell=True)
            cash += lot.shares * price - cost
            total_cost += cost
            fills.append(
                Fill(date, symbol, "sell", lot.shares, price, cost, "target exit")
            )
            trades.append(
                ClosedTrade(
                    symbol=symbol,
                    entry_date=lot.entry_date,
                    exit_date=date,
                    shares=lot.shares,
                    entry_price=lot.entry_price,
                    exit_price=price,
                    costs=lot.costs + cost,
                    exit_reason="target exit",
                )
            )

        for symbol, weight in targets.items():
            price = self._open_price(panel, symbol, date, None)
            if price is None or price <= 0:
                continue
            target_value = equity * weight
            held = holdings.get(symbol)
            current_value = held.shares * price if held else 0.0
            delta_value = target_value - current_value
            if abs(delta_value) < equity * 0.005:
                continue  # not worth the spread

            adv = self._avg_dollar_volume(panel[symbol], date)
            if delta_value > 0:
                spend = min(delta_value, cash)
                # The live RiskManager caps participation at a fraction of
                # average dollar volume. A backtest without the same cap can
                # take positions the live system would refuse, which makes its
                # results unachievable rather than merely optimistic -- and the
                # discrepancy grows precisely as the account compounds.
                if adv is not None and adv > 0:
                    max_participation = float(
                        self.policy.liquidity.max_pct_of_avg_dollar_volume
                    )
                    spend = min(spend, adv * max_participation)
                if spend <= 0:
                    continue
                cost = self._trade_cost(config, spend, adv, is_sell=False)
                shares = (spend - cost) / price
                if shares <= 0:
                    continue
                cash -= spend
                total_cost += cost
                if held:
                    blended = (
                        held.shares * held.entry_price + shares * price
                    ) / (held.shares + shares)
                    held.shares += shares
                    held.entry_price = blended
                    held.costs += cost
                else:
                    holdings[symbol] = Lot(symbol, shares, price, date, cost)
                fills.append(Fill(date, symbol, "buy", shares, price, cost, "target"))
            else:
                shares = min(abs(delta_value) / price, held.shares if held else 0.0)
                if shares <= 0 or held is None:
                    continue
                cost = self._trade_cost(config, shares * price, adv, is_sell=True)
                cash += shares * price - cost
                total_cost += cost
                held.shares -= shares
                fills.append(Fill(date, symbol, "sell", shares, price, cost, "trim"))
                # A partial sale realises P&L on the shares sold. Recording only
                # full exits left 178 trims and $389k of realised P&L out of the
                # trade ledger, so expectancy, win rate and every Monte Carlo
                # simulation ran on an incomplete picture.
                trades.append(
                    ClosedTrade(
                        symbol=symbol,
                        entry_date=held.entry_date,
                        exit_date=date,
                        shares=shares,
                        entry_price=held.entry_price,
                        exit_price=price,
                        costs=cost,
                        exit_reason="trim",
                    )
                )
                if held.shares <= 1e-9:
                    holdings.pop(symbol)

        return cash, fills, total_cost

    @staticmethod
    def _open_price(
        panel: dict[str, pd.DataFrame],
        symbol: str,
        date: dt.date,
        fallback: float | None,
    ) -> float | None:
        frame = panel.get(symbol)
        if frame is None:
            return fallback
        rows = frame[frame["date"] == date]
        if rows.empty:
            return fallback
        row = rows.iloc[0]
        # Adjusted, so a split does not read as a loss on a held position.
        price = float(row.get("adj_open", row["open"]))
        if price > 0:
            return price
        return float(row.get("adj_close", row["close"]))

    def _handle_delistings(
        self,
        date: dt.date,
        panel: dict[str, pd.DataFrame],
        holdings: dict[str, Lot],
        cash: float,
        config: BacktestConfig,
        trades: list[ClosedTrade],
    ) -> tuple[float, list[Fill]]:
        """Liquidate positions whose security has stopped trading.

        Without this a delisted holding simply stops being priced and keeps its
        last mark forever, which turns every bankruptcy into a position that
        never loses.

        The exit price is `delisting_recovery` times the last observed close.
        Liquidating at the last close itself -- which this did until it was
        challenged in review -- treats every delisting as a clean sale at the
        final print, and that is wrong in precisely the cases that matter.
        Cancelled common equity recovers nothing, and the last trade before a
        halt is not a price anyone could actually have exited at.
        """
        fills: list[Fill] = []
        for symbol in list(holdings):
            frame = panel.get(symbol)
            if frame is None or frame.empty:
                continue
            last_date = frame["date"].iloc[-1]
            if last_date >= date:
                continue
            lot = holdings.pop(symbol)
            last_row = frame.iloc[-1]
            last_close = float(last_row.get("adj_close", last_row["close"]))
            price = last_close * max(0.0, min(1.0, config.delisting_recovery))
            adv = self._avg_dollar_volume(frame, date)
            cost = self._trade_cost(config, lot.shares * price, adv, is_sell=True)
            cash += lot.shares * price - cost
            fills.append(
                Fill(
                    date, symbol, "sell", lot.shares, price, cost,
                    f"delisted (recovery {config.delisting_recovery:.0%} of "
                    f"{last_close:.2f})",
                )
            )
            trades.append(
                ClosedTrade(
                    symbol=symbol,
                    entry_date=lot.entry_date,
                    exit_date=date,
                    shares=lot.shares,
                    entry_price=lot.entry_price,
                    exit_price=price,
                    costs=lot.costs + cost,
                    exit_reason="delisted",
                )
            )
        return cash, fills

    def _benchmark_curve(
        self, frame: pd.DataFrame, sessions: list[dt.date], config: BacktestConfig
    ) -> pd.Series:
        """Buy and hold the benchmark, charged one entry cost.

        The honest comparison: the alternative to running a strategy is buying
        the index once, which is not free either.
        """
        rows = frame[frame["date"].isin(sessions)].sort_values("date")
        if rows.empty:
            return pd.Series(dtype="float64")
        column = "adj_close" if "adj_close" in rows else "close"
        closes = rows[column].astype("float64").tolist()
        dates = rows["date"].tolist()
        entry_cost = self._trade_cost(
            config, config.initial_capital, None, is_sell=False
        )
        shares = (config.initial_capital - entry_cost) / closes[0]
        return pd.Series(
            [shares * c for c in closes], index=pd.Index(dates, name="date")
        )
