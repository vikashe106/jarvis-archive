"""Re-run every baseline on the unbiased point-in-time universe.

The previous run used 37 symbols hand-picked with hindsight and produced an
apparent 5% alpha. This one uses a systematic sample of the securities actually
listed at the time, 37% of which have since delisted.
"""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

from jarvis.research.backtest import BacktestConfig, BacktestEngine
from jarvis.research.ledger import ResearchLedger, entry_from_result
from jarvis.research.monte_carlo import run_suite
from jarvis.research.strategies import (
    AlwaysCash,
    BuyAndHoldBenchmark,
    CrossSectionalMomentum,
    EqualWeightSectors,
    TrendFollowingBenchmark,
)
from jarvis.storage.bars import BarRepository
from jarvis.storage.universe import UniverseRepository

UNIVERSE_LABEL = "systematic alphabetical sample of point-in-time listed universe"


def main() -> int:
    engine = BacktestEngine(
        BarRepository(Path("data/historical")),
        UniverseRepository(Path("data/normalized")),
    )
    config = BacktestConfig(
        start=dt.date(2016, 1, 4),
        end=dt.date(2026, 8, 31),
        initial_capital=10_000.0,
        rebalance="monthly",
        max_positions=8,
    )
    ledger = ResearchLedger()

    strategies = [
        AlwaysCash(),
        BuyAndHoldBenchmark(),
        TrendFollowingBenchmark(),
        EqualWeightSectors(),
        CrossSectionalMomentum(top_n=5),
        CrossSectionalMomentum(
            lookback_days=60, top_n=3, name="Momentum 60d top3"
        ),
    ]

    print(f"{'strategy':<30} {'return':>9} {'CAGR':>8} {'Sharpe':>7} {'maxDD':>8} "
          f"{'alpha':>8} {'trades':>7} {'costs':>9} {'delist':>7}")
    print("-" * 101)

    results = []
    for strategy in strategies:
        started = time.perf_counter()
        result = engine.run(strategy, config)
        summary = result.summary
        results.append((strategy, result))

        def f(value, pct=True):
            if value is None:
                return "     n/a"
            return f"{value:>8.1%}" if pct else f"{value:>7.2f}"

        print(
            f"{strategy.name:<30} {f(summary.total_return)} {f(summary.cagr)} "
            f"{f(summary.sharpe, False)} {f(summary.max_drawdown)} "
            f"{f(summary.alpha)} {summary.trades.trades:>7} "
            f"${summary.total_costs:>8,.0f} {len(result.delistings):>7}"
            f"   [{time.perf_counter() - started:.0f}s]",
            flush=True,
        )

    benchmark = next(
        r.summary for s, r in results if s.name == "Buy and hold benchmark"
    )
    print()
    print(
        f"Bar to clear: {benchmark.total_return:.1%} total, "
        f"{benchmark.cagr:.2%} CAGR, Sharpe {benchmark.sharpe:.2f}, "
        f"maxDD {benchmark.max_drawdown:.1%}"
    )
    print()

    for strategy, result in results:
        summary = result.summary
        if summary.total_return is None:
            continue
        beat_return = summary.total_return > benchmark.total_return
        beat_sharpe = (
            summary.sharpe is not None
            and benchmark.sharpe is not None
            and summary.sharpe > benchmark.sharpe
        )
        verdict = "adopt" if (beat_return and beat_sharpe) else "reject"
        print(
            f"  {strategy.name:<30} return {'BEAT' if beat_return else 'lost'}   "
            f"risk-adjusted {'BEAT' if beat_sharpe else 'lost'}   -> {verdict}"
        )

        notes = (
            f"Universe: {UNIVERSE_LABEL}. "
            f"{len(result.delistings)} delistings handled. "
            f"Return {summary.total_return:.1%} vs benchmark "
            f"{benchmark.total_return:.1%}; Sharpe {summary.sharpe} vs "
            f"{benchmark.sharpe}."
        )
        ledger.append(
            entry_from_result(
                result,
                hypothesis=f"{strategy.name} beats buy-and-hold net of costs "
                "on a point-in-time universe",
                verdict=verdict,
                universe=UNIVERSE_LABEL,
                notes=notes,
                adopt=False,  # adoption additionally requires validation + shadow
            )
        )

    # Robustness for anything that beat on both measures.
    for strategy, result in results:
        summary = result.summary
        if summary.trades.trades < 30 or summary.total_return is None:
            continue
        if summary.total_return <= benchmark.total_return:
            continue
        print()
        print(f"Monte Carlo: {strategy.name}")
        suite = run_suite(
            [t.return_pct for t in result.trades],
            result.equity.pct_change().dropna(),
            config.initial_capital,
            extra_cost_bps=25.0,
            realised_total_return=summary.total_return,
            n_paths=500,
        )
        print(suite.render())

    print()
    print("ledger:", ledger.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
