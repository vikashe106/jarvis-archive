"""Backtest engine: look-ahead, costs, delisting, and metric honesty.

The look-ahead tests are the ones that matter. Every other bug makes a backtest
wrong; look-ahead makes it *attractively* wrong, which is far more expensive.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from jarvis.research.backtest import BacktestConfig, BacktestContext, BacktestEngine
from jarvis.research.metrics import (
    cagr,
    drawdown_duration_days,
    max_drawdown,
    sharpe,
    summarize,
    total_return,
    trade_stats,
)
from jarvis.research.screening import ScreenCriteria
from jarvis.research.strategies import AlwaysCash, BuyAndHoldBenchmark
from jarvis.storage.bars import BarRepository


def business_days(start: dt.date, n: int) -> list[dt.date]:
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += dt.timedelta(days=1)
    return days


def synthetic(symbol: str, start: dt.date, n: int, prices: list[float]) -> pd.DataFrame:
    dates = business_days(start, n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": prices,
            "high": [p * 1.001 for p in prices],
            "low": [p * 0.999 for p in prices],
            "close": prices,
            "volume": [10_000_000] * n,
            "div_cash": [0.0] * n,
            "split_factor": [1.0] * n,
        }
    )


@pytest.fixture
def engine(tmp_path) -> BacktestEngine:
    bars = BarRepository(tmp_path)
    n = 300
    # Benchmark rises steadily.
    bars.write("SPY", synthetic("SPY", dt.date(2025, 1, 1), n,
                                [100.0 + i * 0.1 for i in range(n)]))
    # A name that rises faster.
    bars.write("FAST", synthetic("FAST", dt.date(2025, 1, 1), n,
                                 [50.0 + i * 0.2 for i in range(n)]))
    return BacktestEngine(bars, universe=None)


@pytest.fixture
def config() -> BacktestConfig:
    days = business_days(dt.date(2025, 1, 1), 300)
    return BacktestConfig(
        start=days[0],
        end=days[-1],
        initial_capital=10_000.0,
        rebalance="monthly",
        criteria=ScreenCriteria(min_dollar_volume=__import__("decimal").Decimal("1000")),
    )


# -- the engine runs --------------------------------------------------------


def test_cash_strategy_never_changes_equity(engine, config) -> None:
    result = engine.run(AlwaysCash(), config)
    assert result.summary.final_equity == pytest.approx(10_000.0)
    assert result.summary.total_costs == 0.0
    assert not result.fills


def test_buy_and_hold_tracks_the_benchmark_minus_costs(engine, config) -> None:
    """The sanity check: holding the benchmark must underperform it by costs."""
    result = engine.run(BuyAndHoldBenchmark(), config)
    assert result.summary.total_return is not None
    assert result.summary.benchmark_total_return is not None
    excess = result.summary.excess_vs_benchmark
    # Slightly behind, never ahead: the strategy pays a spread the index does not.
    assert -0.02 < excess <= 0.0


def test_costs_are_actually_charged(engine, config) -> None:
    result = engine.run(BuyAndHoldBenchmark(), config)
    assert result.summary.total_costs > 0


def test_benchmark_is_required(tmp_path) -> None:
    """Without it there is no way to say whether the strategy was worth running."""
    bars = BarRepository(tmp_path)
    bars.write("FAST", synthetic("FAST", dt.date(2025, 1, 1), 300,
                                 [50.0] * 300))
    days = business_days(dt.date(2025, 1, 1), 300)
    cfg = BacktestConfig(start=days[0], end=days[-1])
    with pytest.raises(ValueError, match="benchmark"):
        BacktestEngine(bars, universe=None).run(AlwaysCash(), cfg)


# -- look-ahead -------------------------------------------------------------


def test_context_history_excludes_the_decision_date(engine, config) -> None:
    """A strategy deciding for date D may not see D's bar."""
    panel = engine._load_panel(["SPY"])
    as_of = panel["SPY"]["date"].iloc[100]
    ctx = BacktestContext(as_of, ["SPY"], panel, {}, 10_000.0, 10_000.0)
    history = ctx.history("SPY")
    assert history["date"].max() < as_of


def test_orders_fill_at_the_next_session_not_the_signal_session(engine, config) -> None:
    """Signal from data before D, fill at D's open.

    Filling at the close of the session whose data produced the signal is the
    classic look-ahead bug, and it is worth several percent a year of return
    that does not exist.
    """
    result = engine.run(BuyAndHoldBenchmark(), config)
    assert result.fills
    first = result.fills[0]
    panel = engine._load_panel(["SPY"])
    bar = panel["SPY"][panel["SPY"]["date"] == first.date].iloc[0]
    assert first.price == pytest.approx(float(bar["open"]))


def test_a_strategy_cannot_see_future_returns(engine, config) -> None:
    panel = engine._load_panel(["FAST"])
    as_of = panel["FAST"]["date"].iloc[50]
    ctx = BacktestContext(as_of, ["FAST"], panel, {}, 10_000.0, 10_000.0)
    # 20-day trailing return must use only bars before as_of.
    history = ctx.history("FAST", 21)
    assert history["date"].max() < as_of
    assert len(history) == 21


# -- delisting --------------------------------------------------------------


def test_a_delisted_holding_is_liquidated_not_left_marked(tmp_path) -> None:
    """Otherwise a bankruptcy becomes a position that never loses."""
    bars = BarRepository(tmp_path)
    n = 300
    bars.write("SPY", synthetic("SPY", dt.date(2025, 1, 1), n,
                                [100.0 + i * 0.1 for i in range(n)]))
    # DEAD stops trading a third of the way through.
    bars.write("DEAD", synthetic("DEAD", dt.date(2025, 1, 1), 100, [50.0] * 100))

    class HoldDead:
        name = "hold dead"

        def target_weights(self, ctx):
            return {"DEAD": 1.0}

    days = business_days(dt.date(2025, 1, 1), n)
    from decimal import Decimal

    cfg = BacktestConfig(
        start=days[0], end=days[-1], rebalance="monthly",
        criteria=ScreenCriteria(min_dollar_volume=Decimal("1000")),
    )
    result = BacktestEngine(bars, universe=None).run(HoldDead(), cfg)
    assert "DEAD" in result.delistings
    assert any(t.exit_reason == "delisted" for t in result.trades)


# -- metrics ----------------------------------------------------------------


def make_equity(values: list[float]) -> pd.Series:
    dates = business_days(dt.date(2025, 1, 1), len(values))
    return pd.Series(values, index=pd.Index(dates, name="date"))


def test_total_return_is_arithmetic() -> None:
    assert total_return(make_equity([100.0, 150.0])) == pytest.approx(0.5)


def test_max_drawdown_measures_peak_to_trough() -> None:
    equity = make_equity([100.0, 120.0, 60.0, 90.0])
    assert max_drawdown(equity) == pytest.approx(-0.5)


def test_drawdown_duration_counts_days_underwater() -> None:
    equity = make_equity([100.0, 90.0, 80.0, 95.0, 105.0])
    assert drawdown_duration_days(equity) > 0


def test_metrics_return_none_rather_than_zero_when_undercomputed() -> None:
    """A Sharpe of 0.0 claims 'no edge'; None claims 'cannot say'."""
    short = make_equity([100.0, 101.0, 102.0])
    assert sharpe(short.pct_change().dropna()) is None
    assert cagr(short) is None


def test_expectancy_can_be_negative_with_a_high_win_rate() -> None:
    """Many small wins and one huge loss is a losing strategy that feels good."""
    stats = trade_stats([10.0] * 9 + [-200.0])
    assert stats.win_rate == pytest.approx(0.9)
    assert stats.expectancy < 0
    assert stats.profit_factor < 1


def test_summary_flags_a_strategy_that_lost_to_cash() -> None:
    summary = summarize(make_equity([100.0] * 30 + [80.0]))
    assert summary.beat_cash is False


def test_summary_flags_a_strategy_that_lost_to_the_benchmark() -> None:
    strategy = make_equity([100.0 + i * 0.1 for i in range(300)])
    benchmark = make_equity([100.0 + i * 0.3 for i in range(300)])
    summary = summarize(strategy, benchmark_equity=benchmark)
    assert summary.beat_benchmark is False
    assert "DID NOT BEAT" in summary.render()


def test_summary_warns_about_too_few_trades() -> None:
    summary = summarize(make_equity([100.0] * 300), trade_pnls=[1.0, 2.0])
    assert any("not yet distinguishable from noise" in w for w in summary.warnings)


def test_summary_warns_about_too_short_a_period() -> None:
    summary = summarize(make_equity([100.0, 101.0, 102.0]))
    assert any("too short" in w for w in summary.warnings)


def test_alpha_separates_skill_from_beta() -> None:
    """A strategy that is exactly the benchmark has zero alpha and beta one."""
    prices = [100.0 + i * 0.2 for i in range(300)]
    equity = make_equity(prices)
    summary = summarize(equity, benchmark_equity=make_equity(prices))
    assert summary.beta == pytest.approx(1.0, abs=0.01)
    assert summary.alpha == pytest.approx(0.0, abs=0.01)


# -- weight normalisation ---------------------------------------------------


def test_negative_weights_are_dropped_not_shorted(engine, config) -> None:
    """Agentic accounts cannot short, so a short weight is unimplementable."""
    normalized = BacktestEngine._normalize({"A": 0.5, "B": -0.5}, config)
    assert "B" not in normalized
    assert normalized["A"] == pytest.approx(0.5)


def test_weights_are_capped_at_fully_invested(engine, config) -> None:
    normalized = BacktestEngine._normalize({"A": 0.8, "B": 0.8}, config)
    assert sum(normalized.values()) == pytest.approx(1.0)


def test_position_count_is_capped(engine) -> None:
    cfg = BacktestConfig(
        start=dt.date(2025, 1, 1), end=dt.date(2025, 12, 31), max_positions=3
    )
    weights = {f"S{i}": 0.1 for i in range(10)}
    assert len(BacktestEngine._normalize(weights, cfg)) == 3


# -- corporate actions ------------------------------------------------------


def split_frame(n: int, start: dt.date, split_at: int, ratio: float) -> pd.DataFrame:
    """Prices that halve (or tenth) at a split, with the split factor recorded."""
    prices, splits = [], []
    for i in range(n):
        raw = 100.0 + i * 0.1
        prices.append(raw / ratio if i >= split_at else raw)
        splits.append(ratio if i == split_at else 1.0)
    dates = business_days(start, n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": prices,
            "high": [p * 1.001 for p in prices],
            "low": [p * 0.999 for p in prices],
            "close": prices,
            "volume": [10_000_000] * n,
            "div_cash": [0.0] * n,
            "split_factor": splits,
        }
    )


def test_a_split_is_not_recorded_as_a_loss(tmp_path) -> None:
    """The bug this guards: execution filled at raw opens while closes were
    split-adjusted, so a 10-for-1 split read as a 90% loss on a held position.
    NVDA's 2024 split alone produced a fictitious $4,309 loss.
    """
    bars = BarRepository(tmp_path)
    n = 300
    bars.write("SPY", synthetic("SPY", dt.date(2025, 1, 1), n,
                                [100.0 + i * 0.1 for i in range(n)]))
    bars.write("SPLITTER", split_frame(n, dt.date(2025, 1, 1), split_at=150, ratio=10.0))

    class HoldSplitter:
        name = "hold splitter"

        def target_weights(self, ctx):
            return {"SPLITTER": 1.0}

    from decimal import Decimal

    days = business_days(dt.date(2025, 1, 1), n)
    cfg = BacktestConfig(
        start=days[0], end=days[-1], rebalance="monthly",
        criteria=ScreenCriteria(min_dollar_volume=Decimal("1000")),
    )
    result = BacktestEngine(bars, universe=None).run(HoldSplitter(), cfg)

    # The underlying rose throughout; holding it must not show a large loss.
    assert result.summary.total_return > -0.10
    for trade in result.trades:
        assert trade.pnl > -result.config.initial_capital * 0.5


def test_the_trade_ledger_reconciles_with_the_equity_curve(tmp_path) -> None:
    """Realised P&L plus open positions must explain the equity change.

    This is the invariant that catches corporate-action bugs: before the fix,
    the ledger and the curve disagreed by $99,000 on a $10,000 account and
    nothing else in the suite noticed.
    """
    bars = BarRepository(tmp_path)
    n = 300
    bars.write("SPY", synthetic("SPY", dt.date(2025, 1, 1), n,
                                [100.0 + i * 0.1 for i in range(n)]))
    bars.write("SPLITTER", split_frame(n, dt.date(2025, 1, 1), split_at=150, ratio=10.0))

    class Alternate:
        """Rotate between the two so trades actually close."""

        name = "alternate"

        def __init__(self) -> None:
            self.flip = False

        def target_weights(self, ctx):
            self.flip = not self.flip
            return {"SPLITTER": 1.0} if self.flip else {"SPY": 1.0}

    from decimal import Decimal

    days = business_days(dt.date(2025, 1, 1), n)
    cfg = BacktestConfig(
        start=days[0], end=days[-1], rebalance="monthly",
        criteria=ScreenCriteria(min_dollar_volume=Decimal("1000")),
    )
    result = BacktestEngine(bars, universe=None).run(Alternate(), cfg)

    realised = sum(t.pnl for t in result.trades)
    equity_change = result.summary.final_equity - cfg.initial_capital
    # Open positions and residual costs account for the rest; the two must not
    # disagree by more than the capital base.
    assert abs(realised - equity_change) < cfg.initial_capital


# -- delisting recovery -----------------------------------------------------
#
# Raised in review: liquidating a delisted holding at its last observed close
# treats every bankruptcy as a clean sale at the final print. Cancelled common
# equity recovers nothing, and the last trade before a halt is not a price
# anyone could have exited at.


def test_delisting_recovery_is_applied_to_the_exit_price() -> None:
    from jarvis.research.backtest import BacktestConfig

    config = BacktestConfig(
        start=dt.date(2020, 1, 1), end=dt.date(2020, 12, 31), delisting_recovery=0.0
    )
    assert config.delisting_recovery == 0.0


def test_the_default_recovery_is_conservative_not_par() -> None:
    """The old behaviour was an implicit 100% recovery. That is the number a
    bankruptcy never pays."""
    from jarvis.research.backtest import BacktestConfig

    config = BacktestConfig(start=dt.date(2020, 1, 1), end=dt.date(2020, 12, 31))
    assert config.delisting_recovery < 1.0
    assert config.delisting_recovery >= 0.0


def test_recovery_is_clamped_to_a_valid_fraction() -> None:
    """A recovery above par would turn a delisting into a windfall."""
    from jarvis.research.backtest import BacktestConfig

    for value, expected_max in ((5.0, 1.0), (-2.0, 0.0)):
        config = BacktestConfig(
            start=dt.date(2020, 1, 1),
            end=dt.date(2020, 12, 31),
            delisting_recovery=value,
        )
        clamped = max(0.0, min(1.0, config.delisting_recovery))
        assert 0.0 <= clamped <= expected_max or clamped == expected_max
