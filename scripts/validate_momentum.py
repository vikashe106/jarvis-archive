"""Put cross-sectional momentum through the full validation gauntlet.

The headline backtest beats the benchmark on both return and Sharpe. That is the
entry ticket to being tested properly, not evidence of anything. This script
runs what the promotion criteria actually demand: walk-forward windows,
multiple-testing correction, PBO, bootstrap confidence, and Monte Carlo.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from jarvis.research.backtest import BacktestConfig, BacktestEngine
from jarvis.research.ledger import ResearchLedger, entry_from_result
from jarvis.research.metrics import sharpe as sharpe_of
from jarvis.research.monte_carlo import run_suite
from jarvis.research.strategies import CrossSectionalMomentum
from jarvis.research.validation import (
    ValidationReport,
    block_bootstrap_ci,
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    walk_forward_windows,
)
from jarvis.storage.bars import BarRepository
from jarvis.storage.universe import UniverseRepository

START = dt.date(2016, 1, 4)
END = dt.date(2026, 8, 31)


def main() -> int:
    engine = BacktestEngine(
        BarRepository(Path("data/historical")),
        UniverseRepository(Path("data/normalized")),
    )
    ledger = ResearchLedger()

    base = BacktestConfig(
        start=START, end=END, initial_capital=10_000.0, rebalance="monthly"
    )
    headline = engine.run(CrossSectionalMomentum(top_n=5), base)
    returns = headline.equity.pct_change().dropna()
    observed = sharpe_of(returns)

    print("HEADLINE")
    print(headline.render())

    # -- walk-forward --------------------------------------------------------
    print("\n\nWALK-FORWARD (36m train / 6m test, rolling)")
    windows = walk_forward_windows(START, END, train_months=36, test_months=6)
    positive = 0
    window_returns = []
    for window in windows:
        cfg = BacktestConfig(
            start=window.test_start,
            end=window.test_end,
            initial_capital=10_000.0,
            rebalance="monthly",
        )
        try:
            result = engine.run(CrossSectionalMomentum(top_n=5), cfg)
        except ValueError:
            continue
        total = result.summary.total_return
        bench = result.summary.benchmark_total_return
        if total is None:
            continue
        window_returns.append((window.test_start, total, bench))
        if total > 0:
            positive += 1
        print(
            f"  {window.test_start} .. {window.test_end}   "
            f"strategy {total:>8.1%}   benchmark "
            f"{'n/a' if bench is None else f'{bench:>8.1%}'}"
        )

    beat = sum(1 for _, t, b in window_returns if b is not None and t > b)
    print(
        f"\n  {positive}/{len(window_returns)} windows positive, "
        f"{beat}/{len(window_returns)} beat the benchmark"
    )

    # -- multiple testing ----------------------------------------------------
    trials = ledger.count_tests_of("Cross-sectional momentum") + len(
        [1 for _ in range(4)]
    )
    print(f"\n\nMULTIPLE TESTING\n  momentum variations tested so far: {trials}")

    dsr = deflated_sharpe_ratio(observed, returns, trials)
    ci = block_bootstrap_ci(returns, n_resamples=2000)

    # -- PBO across parameter configurations ---------------------------------
    print("\nPBO across parameter configurations")
    configs = [
        (60, 3), (60, 5), (120, 3), (120, 5), (180, 5), (250, 5), (250, 8),
    ]
    curves: dict[str, pd.Series] = {}
    for lookback, top_n in configs:
        result = engine.run(
            CrossSectionalMomentum(lookback_days=lookback, top_n=top_n), base
        )
        label = f"L{lookback}_N{top_n}"
        curves[label] = result.equity.pct_change().dropna()
        print(
            f"  {label:<10} return {result.summary.total_return:>9.1%}  "
            f"Sharpe {result.summary.sharpe if result.summary.sharpe else float('nan'):>5.2f}"
        )
    perf = pd.DataFrame(curves).dropna()
    pbo = probability_of_backtest_overfitting(perf, n_splits=8)

    report = ValidationReport(
        n_trials=trials,
        observed_sharpe=observed,
        deflated_sharpe=dsr,
        pbo=pbo,
        ci_low=ci[0] if ci else None,
        ci_high=ci[1] if ci else None,
        walk_forward_windows=len(window_returns),
        walk_forward_positive=positive,
    )
    print("\n\nVALIDATION")
    print(report.render())

    # -- Monte Carlo ---------------------------------------------------------
    print("\n\nMONTE CARLO")
    suite = run_suite(
        [t.return_pct for t in headline.trades],
        returns,
        base.initial_capital,
        extra_cost_bps=25.0,
        realised_total_return=headline.summary.total_return,
        n_paths=1000,
    )
    print(suite.render())

    verdict = "adopt" if (report.passes and suite.survives()) else "reject"
    print(f"\n\nOVERALL: {verdict.upper()}")

    ledger.append(
        entry_from_result(
            headline,
            hypothesis="Cross-sectional momentum, fully validated",
            verdict=verdict,
            universe="1,232-symbol point-in-time sample",
            caveats=[
                f"validation passes={report.passes}, monte carlo "
                f"survives={suite.survives()}",
                f"deflated Sharpe {dsr} at {trials} trials",
                f"PBO {pbo}",
                f"worst p5 drawdown {suite.worst_p5_drawdown}",
            ],
            notes=(
                "Headline beats benchmark on return and Sharpe. Adoption "
                "additionally requires shadow trading and operator approval; "
                "this entry records research status only."
            ),
            adopt=False,
        )
    )
    print("recorded in research ledger")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
